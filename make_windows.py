"""任務 5：把逐幀特徵切成滑動窗口並標註前兆，存成快取給 baseline 和前兆模型用。

功能：
    每個試次：preprocess → features → 以每一幀當窗口結束點（每次滑 1 幀），窗口長度以秒計（--win）。
    窗口 = 時間落在 (t_end − win, t_end] 的幀。
    試次開頭的窗口：已有 --min-span 秒（預設 0.5）的資料就保留，統計量只用現有的幀，X_seq 中早於試次第一幀的
    取樣點是 NaN；不足 min-span 秒的丟掉。不要求滿 win 秒，是因為官方 fall_start 的中位數只在影片第 0.97 秒，
    要求滿 win 秒的話 win 1.0 會少 18% 的前兆窗口、1.5 會少 58%，而且第一次警報最早只能在第 win 秒。
    實際系統的鏡頭一直開著，沒有「開頭」，所以這只是資料集的限制，不該讓它影響 lead time 和窗口長度的比較。
    標註只看窗口結束時間 t_end：
        ADL 試次（6–11，含撿東西 9）           → 0
        跌倒試次 t_end <  t[fall_start]       → 0
        跌倒試次 t[fall_start] ≤ t_end < t[impact] → 1（前兆）
        跌倒試次 t_end ≥ t[impact]            → 丟掉
    窗口內 valid 幀比例 < --min-valid 的也丟掉。
    兩種輸出：
        X_stat  給 RF / XGBoost：每個特徵在窗口內的 mean、std、min、max、delta（最後 − 最初）、maxabs
        X_seq   給 1D-CNN / LSTM：窗口重新取樣到固定 20 Hz，每個取樣點取「該時間點之前最近的一幀」
                （zero-order hold；不用線性內插，因為內插會用到下一幀）

用法：
    uv run make_windows.py                       # --win 1.0
    uv run make_windows.py --win 0.5             # 之後比較 0.5 / 1.0 / 1.5
    uv run make_windows.py --subjects 1 2        # 開發用：只做部分受試者
    uv run make_windows.py --min-span 1.0        # min-span ≥ win：開頭不足 win 秒的窗口全部丟掉
    uv run make_windows.py --check-streaming     # 不重建，只驗證逐幀版 StreamingWindow 和快取完全相同

在程式裡：
    from make_windows import load_windows
    d = load_windows(1.0)
    d["X_stat"]      (N, F×6) float32，欄位名稱 d["stat_names"]，例如 'tilt__max'
    d["X_seq"]       (N, win×20, F) float32，特徵名稱 d["feat_names"]
    d["meta"]        DataFrame，每個窗口一列：subject, activity, trial, name, end_frame, t_end, label,
                     t_to_impact（撞地前幾秒，ADL 為 NaN）, valid_frac,
                     span_s（窗口實際涵蓋的秒數，試次開頭的窗口 < win）。LOSO 用 subject 分組
    d["trials"]      DataFrame，每個試次一列：時長、fall_start / impact 的時間、窗口數；算每小時誤報要用時長
    缺值仍是 NaN（整個窗口都沒值的特徵統計量也是 NaN），補值和標準化請在訓練 fold 內做。

    即時系統（一幀一幀）：
    sw = StreamingWindow(win=1.0)
    w = sw.step(feats, valid, t)      # feats: StreamingFeatures 的 (F,)；valid: 前處理的 valid
    w 是 None（窗口還不能用）或 {"X_stat": (F×6,), "X_seq": (win×20, F), "valid_frac", "span_s"}，
    和離線版同一個結束幀的窗口完全相同

輸出：
    cache/windows_{win}s.npz
"""
from __future__ import annotations

import argparse
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import ACTIVITY_NAMES, load_all
from features import FEATURE_NAMES, LAG_S, compute_features
from preprocess import preprocess

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
WIN_S = 1.0        # 窗口長度（秒）
SEQ_HZ = 20        # X_seq 的取樣率；UP-Fall 是 15.6–20.9 fps，取 20 Hz 不會丟太多資訊
MIN_VALID = 0.8    # 窗口內 valid 幀至少要佔這個比例
MIN_SPAN_S = 0.5   # 試次開頭的窗口至少要有幾秒的資料（超過 win 時以 win 為準）
STATS = ("mean", "std", "min", "max", "delta", "maxabs")
META_INT = ("subject", "activity", "trial", "end_frame", "label")
META_FLOAT = ("t_end", "t_to_impact", "valid_frac", "span_s")


def out_path(win: float) -> Path:
    return CACHE_DIR / f"windows_{win}s.npz"


def _window_stats(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """X: (N, L, F) 窗口內的特徵（L 為最多幀數，不足的補任意值），M: 同形狀，True = 這格有值。
    回傳 (N, F, len(STATS))。只用有值的格子；整個窗口都沒值的特徵統計量是 NaN。手動遮罩而不用 nanmean 等函式，
    才不會在 all-NaN 時發 RuntimeWarning。"""
    cnt = M.sum(1)
    has = cnt > 0
    nan = np.full(cnt.shape, np.nan)
    mean = np.divide(np.where(M, X, 0.0).sum(1), cnt, out=nan.copy(), where=has)
    var = np.divide(np.where(M, (X - mean[:, None]) ** 2, 0.0).sum(1), cnt, out=nan.copy(), where=has)
    mn = np.where(has, np.where(M, X, np.inf).min(1), np.nan)
    mx = np.where(has, np.where(M, X, -np.inf).max(1), np.nan)
    maxabs = np.where(has, np.where(M, np.abs(X), -np.inf).max(1), np.nan)
    # delta：最後一個有值的格子 − 第一個有值的格子（窗口兩端剛好缺值時往內找）
    L = M.shape[1]
    first = M.argmax(1)
    last = L - 1 - M[:, ::-1].argmax(1)
    delta = np.take_along_axis(X, last[:, None], 1)[:, 0] - np.take_along_axis(X, first[:, None], 1)[:, 0]
    delta = np.where(has, delta, np.nan)
    return np.stack([mean, np.sqrt(var), mn, mx, delta, maxabs], axis=-1)


def windows_for_trial(trial, win: float = WIN_S, hz: int = SEQ_HZ, min_valid: float = MIN_VALID,
                      min_span: float = MIN_SPAN_S) -> dict:
    """一個試次 → 窗口。回傳 dict（沒有窗口時各陣列長度為 0），另含 'counts' 記錄各種原因丟掉多少。"""
    t = trial.t
    prep = preprocess(trial.skel, t)
    feats, _ = compute_features(prep, t)
    valid = prep["valid"]
    T, F = feats.shape
    n_seq = int(round(win * hz))
    e = np.arange(T)

    # 1. 試次開頭：至少要有 min_span 秒的資料（窗口長度 = min(t_end − t[0], win)）
    span = np.minimum(t - t[0], win)
    keep = t - t[0] >= min(min_span, win)
    counts = {"warmup": int((~keep).sum())}

    # 2. 標註（只看 t_end）
    label = np.zeros(T, int)
    t_to_impact = np.full(T, np.nan)
    if trial.is_fall:
        t_fs, t_imp = t[trial.fall_start], t[trial.impact]
        label = (t >= t_fs).astype(int)
        t_to_impact = t_imp - t
        after = (t >= t_imp) | (e >= trial.impact)   # 時間戳重複時，以幀號再擋一次
        counts["after_impact"] = int((keep & after).sum())
        keep &= ~after

    # 3. 窗口範圍與 valid 比例：起點 = 第一個 t > t_end − win 的幀，終點 = 結束幀本身
    start = np.searchsorted(t, t - win, side="right")
    n_frames = e - start + 1
    cv = np.concatenate([[0], np.cumsum(valid)])
    valid_frac = (cv[e + 1] - cv[start]) / n_frames
    low = keep & (valid_frac < min_valid)
    counts["low_valid"] = int(low.sum())
    keep &= ~low

    e, start, n_frames = e[keep], start[keep], n_frames[keep]
    N = len(e)
    out = {"counts": counts,
           "subject": np.full(N, trial.subject), "activity": np.full(N, trial.activity),
           "trial": np.full(N, trial.trial), "name": np.full(N, trial.name),
           "end_frame": e, "t_end": t[e], "label": label[e], "t_to_impact": t_to_impact[e],
           "valid_frac": valid_frac[keep], "span_s": span[keep]}
    if N == 0:
        out["X_stat"] = np.empty((0, F * len(STATS)))
        out["X_seq"] = np.empty((0, n_seq, F))
        return out

    # 4. 統計量：把每個窗口的幀排成 (N, L)，L = 最多幀數，超出窗口的格子遮掉
    L = int(n_frames.max())
    idx = start[:, None] + np.arange(L)
    inside = idx <= e[:, None]
    idx = np.minimum(idx, e[:, None])                        # 被遮掉的格子也不會指到結束幀之後
    X = feats[idx]
    out["X_stat"] = _window_stats(X, inside[..., None] & np.isfinite(X)).reshape(N, -1)

    # 5. 20 Hz 序列：取樣點 t_end − (n−1−k)/hz，k = 0..n−1，最後一點就是 t_end；
    #    每點取 t ≤ 取樣時間的最後一幀（zero-order hold），再限制不超過結束幀（時間戳重複時 searchsorted 可能指到後面）。
    #    早於試次第一幀的取樣點（j = −1）沒有資料，填 NaN，不往前補第一幀，補值交給訓練時決定
    tau = t[e][:, None] - (n_seq - 1 - np.arange(n_seq)) / hz
    j = np.minimum(np.searchsorted(t, tau, side="right") - 1, e[:, None])
    before = j < 0
    assert (t[j[~before]] <= tau[~before]).all(), "ZOH 取到未來的幀"
    seq = feats[np.maximum(j, 0)]
    seq[before] = np.nan
    out["X_seq"] = seq
    return out


class StreamingWindow:
    """逐幀版的窗口：每來一幀，輸出以這一幀為結束點的窗口，和 windows_for_trial() 同一個結束幀的結果完全相同。

    和離線版一樣的規則：資料還不到 min_span 秒、或窗口內 valid 幀比例 < min_valid 時，回傳 None。
    緩衝區只留窗口內的幀，加上窗口開始前的最後一幀（時間戳有洞時，X_seq 的第一個取樣點要沿用它）。"""

    def __init__(self, win: float = WIN_S, hz: int = SEQ_HZ, min_valid: float = MIN_VALID,
                 min_span: float = MIN_SPAN_S):
        self.win, self.hz, self.min_valid = win, hz, min_valid
        self.min_span = min(min_span, win)
        self.n_seq = int(round(win * hz))
        self.buf: deque = deque()   # (t, feats, valid)
        self.t0: float | None = None

    def step(self, feats: np.ndarray, valid: bool, t: float) -> dict | None:
        if self.t0 is None:
            self.t0 = t
        buf = self.buf
        buf.append((t, np.asarray(feats, float), bool(valid)))
        while len(buf) >= 2 and buf[1][0] <= t - self.win:
            buf.popleft()
        if not t - self.t0 >= self.min_span:
            return None
        ts = np.array([b[0] for b in buf])
        F = np.array([b[1] for b in buf])
        inside = ts > t - self.win                       # 窗口 = (t − win, t]，和離線版的 searchsorted 一樣
        valid_frac = float(np.mean([b[2] for b, k in zip(buf, inside) if k]))
        if valid_frac < self.min_valid:
            return None
        X = F[inside][None]
        stat = _window_stats(X, np.isfinite(X)).reshape(-1)
        tau = t - (self.n_seq - 1 - np.arange(self.n_seq)) / self.hz
        j = np.searchsorted(ts, tau, side="right") - 1
        seq = F[np.maximum(j, 0)]
        seq[j < 0] = np.nan                              # 早於第一幀的取樣點沒有資料
        return {"X_stat": stat, "X_seq": seq, "valid_frac": valid_frac, "span_s": min(t - self.t0, self.win)}


def check_streaming(win: float = WIN_S, path: Path | None = None) -> tuple[int, int]:
    """對每個試次逐幀跑 StreamingWindow，和快取裡的窗口比對（X_stat、X_seq、valid_frac、span_s）。
    跌倒試次撞地之後的幀離線版不存，只比對撞地前。回傳 (相同的試次數, 試次總數)。"""
    d = load_windows(win, path)
    cfg, meta = d["cfg"], d["meta"]
    idx_by_name = meta.groupby("name").indices
    ok = 0
    trials = load_all()
    for x in trials:
        prep = preprocess(x.skel, x.t)
        feats, _ = compute_features(prep, x.t)
        sw = StreamingWindow(cfg["win"], cfg["hz"], cfg["min_valid"], cfg["min_span"])
        got = {}
        for i in range(len(x.t)):
            w = sw.step(feats[i], prep["valid"][i], x.t[i])
            if w is not None and not (x.is_fall and (x.t[i] >= x.t[x.impact] or i >= x.impact)):
                got[i] = w
        idx = idx_by_name.get(x.name, np.array([], int))
        ef = meta.end_frame.to_numpy()[idx]
        same = set(got) == set(ef.tolist())
        if same and len(idx):
            same = (np.array_equal(np.array([got[e]["X_stat"] for e in ef]).astype(np.float32), d["X_stat"][idx],
                                   equal_nan=True)
                    and np.array_equal(np.array([got[e]["X_seq"] for e in ef]).astype(np.float32), d["X_seq"][idx],
                                       equal_nan=True)
                    and np.array_equal([got[e]["valid_frac"] for e in ef], meta.valid_frac.to_numpy()[idx])
                    and np.array_equal([got[e]["span_s"] for e in ef], meta.span_s.to_numpy()[idx]))
        ok += bool(same)
        if not same:
            print(f"  不同：{x.name}")
    return ok, len(trials)


def build(win: float = WIN_S, hz: int = SEQ_HZ, min_valid: float = MIN_VALID, min_span: float = MIN_SPAN_S,
          subjects=None):
    """所有已萃取的試次 → (各窗口陣列 dict, 試次表 DataFrame)。"""
    trials = load_all(subjects=subjects)
    parts, rows = [], []
    for x in trials:
        row = {"name": x.name, "subject": x.subject, "activity": x.activity, "trial": x.trial,
               "duration_s": float(x.t[-1] - x.t[0]), "n_frames": len(x.t),
               "fall_start": -1, "impact": -1, "t_fall_start": np.nan, "t_impact": np.nan,
               "n_win": 0, "n_pos": 0, "skipped": ""}
        if x.is_fall and (x.fall_start is None or x.impact is None):
            row["skipped"] = "沒有 fall_start / impact"
            rows.append(row)
            continue
        if x.is_fall:
            row["fall_start"], row["impact"] = x.fall_start, x.impact
            row["t_fall_start"], row["t_impact"] = float(x.t[x.fall_start]), float(x.t[x.impact])
        w = windows_for_trial(x, win, hz, min_valid, min_span)
        row.update({"n_win": len(w["label"]), "n_pos": int(w["label"].sum()),
                    **{f"drop_{k}": v for k, v in w.pop("counts").items()}})
        rows.append(row)
        parts.append(w)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}
    return data, pd.DataFrame(rows)


def save(data: dict, trials: pd.DataFrame, win: float, hz: int, min_valid: float, min_span: float,
         path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 文字欄轉成 numpy 的 str 陣列，數字欄照原樣：npz 裡不能有 object 陣列，否則讀取時需要 pickle
    tcols = {f"trials_{c}": trials[c].to_numpy() if pd.api.types.is_numeric_dtype(trials[c])
             else np.array(trials[c].tolist(), dtype=str) for c in trials.columns}
    np.savez(
        path,
        X_stat=data["X_stat"].astype(np.float32),
        X_seq=data["X_seq"].astype(np.float32),
        feat_names=np.array(FEATURE_NAMES),
        stat_names=np.array([f"{f}__{s}" for f in FEATURE_NAMES for s in STATS]),
        meta_name=data["name"].astype(str),
        **{f"meta_{k}": data[k] for k in META_INT + META_FLOAT},
        **tcols,
        cfg_win=win, cfg_hz=hz, cfg_min_valid=min_valid, cfg_min_span=min(min_span, win), cfg_lag_s=LAG_S,
    )


def load_windows(win: float = WIN_S, path: Path | None = None) -> dict:
    """讀回 make_windows.py 存的快取。"""
    with np.load(path or out_path(win), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    meta = pd.DataFrame({k[5:]: d.pop(k) for k in list(d) if k.startswith("meta_")})
    trials = pd.DataFrame({k[7:]: d.pop(k) for k in list(d) if k.startswith("trials_")})
    cfg = {k[4:]: d.pop(k).item() for k in list(d) if k.startswith("cfg_")}
    return {"X_stat": d["X_stat"], "X_seq": d["X_seq"], "meta": meta, "trials": trials, "cfg": cfg,
            "feat_names": list(d["feat_names"]), "stat_names": list(d["stat_names"])}


def check_no_impact_crossing(meta: pd.DataFrame, trials: pd.DataFrame) -> int:
    """回傳跨過 impact 或標註不符的窗口數（應為 0）。窗口只含結束幀以前的幀，所以結束幀 < impact 就不會跨過。"""
    m = meta.merge(trials[["name", "impact", "t_fall_start", "t_impact"]], on="name")
    fall = m.activity.isin(range(1, 6))
    bad = fall & ((m.end_frame >= m.impact) | (m.t_end >= m.t_impact))
    bad |= (m.label == 1) & ~(m.t_end >= m.t_fall_start)
    bad |= fall & (m.label == 0) & (m.t_end >= m.t_fall_start)
    bad |= ~fall & (m.label != 0)
    bad |= fall & ~np.isclose(m.t_to_impact, m.t_impact - m.t_end)
    return int(bad.sum())


def _report(meta: pd.DataFrame, trials: pd.DataFrame, X_stat: np.ndarray, X_seq: np.ndarray, win: float) -> None:
    fall = meta.activity.isin(range(1, 6))
    by = pd.DataFrame({
        "前兆(1)": meta[meta.label == 1].groupby("subject").size(),
        "正常(0)": meta[meta.label == 0].groupby("subject").size(),
        "  其中跌倒前": meta[(meta.label == 0) & fall].groupby("subject").size(),
        "  其中ADL": meta[~fall].groupby("subject").size(),
        "跌倒試次": trials[trials.activity <= 5].groupby("subject").size(),
        "ADL試次": trials[trials.activity >= 6].groupby("subject").size(),
    }).fillna(0).astype(int)
    by.loc["合計"] = by.sum()
    print(by.to_string())

    n1, n0 = int((meta.label == 1).sum()), int((meta.label == 0).sum())
    print(f"\n窗口 {len(meta)} 個：前兆 {n1}、正常 {n0}（1 : {n0 / max(n1, 1):.0f}）")
    print(f"X_stat {X_stat.shape}，X_seq {X_seq.shape}；含 NaN 的比例 X_stat {np.isnan(X_stat).mean():.1%}、"
          f"X_seq {np.isnan(X_seq).mean():.1%}")
    part = meta.span_s < win
    print(f"試次開頭不滿窗口長度的窗口：{int(part.sum())} 個（其中前兆 {int((part & (meta.label == 1)).sum())}）")
    drop = trials.filter(like="drop_").sum()
    print("丟掉的窗口：" + "、".join(f"{k[5:]} {int(v)}" for k, v in drop.items()))
    pos = trials[trials.activity <= 5]
    print(f"每個跌倒試次的前兆窗口數：中位數 {pos.n_pos.median():.0f}，最少 {pos.n_pos.min()}")
    none = pos[(pos.n_pos == 0) | (pos.skipped != "")]
    if len(none):
        print(f"沒有任何前兆窗口的跌倒試次（{len(none)} 個，valid 不足或沒有標註）：{', '.join(none.name)}")
    adl_h = trials[trials.activity >= 6].duration_s.sum() / 3600
    print(f"ADL 總時長 {adl_h:.2f} 小時（{', '.join(ACTIVITY_NAMES[a] for a in sorted(trials[trials.activity >= 6].activity.unique()))}）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=float, default=WIN_S, help="窗口長度（秒）")
    ap.add_argument("--hz", type=int, default=SEQ_HZ, help="X_seq 的取樣率")
    ap.add_argument("--min-valid", type=float, default=MIN_VALID, help="窗口內 valid 幀的最低比例")
    ap.add_argument("--min-span", type=float, default=MIN_SPAN_S, help="試次開頭的窗口至少要有幾秒資料")
    ap.add_argument("--subjects", type=int, nargs="*", help="只做這些受試者（預設：所有已萃取的）")
    ap.add_argument("--out", type=Path, help="輸出路徑（預設 cache/windows_{win}s.npz）")
    ap.add_argument("--check-streaming", action="store_true", help="不重建，只驗證逐幀版和快取完全相同")
    args = ap.parse_args()

    warnings.simplefilter("error", RuntimeWarning)
    if args.check_streaming:
        ok, n = check_streaming(args.win, args.out)
        print(f"逐幀版 StreamingWindow vs 快取（win {args.win}s）：{ok}/{n} 個試次完全相同")
        raise SystemExit(0 if ok == n else 1)
    data, trials = build(args.win, args.hz, args.min_valid, args.min_span, args.subjects)
    path = args.out or out_path(args.win)
    save(data, trials, args.win, args.hz, args.min_valid, args.min_span, path)

    d = load_windows(path=path)   # 從檔案讀回來檢查，順便確認存讀一致
    _report(d["meta"], d["trials"], d["X_stat"], d["X_seq"], d["cfg"]["win"])
    n_bad = check_no_impact_crossing(d["meta"], d["trials"])
    print(f"\n跨過 impact 或標註不符的窗口：{n_bad} 個")
    print(f"→ {path}（{path.stat().st_size / 2**20:.0f} MB）")
    if n_bad:
        raise SystemExit(1)
