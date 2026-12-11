"""跨資料集測試：用 UP-Fall 訓練好的前兆模型，不重新訓練、不改門檻，直接在 UR Fall Detection Dataset（URFD）上跑。

功能：
    URFD（Kwolek & Kepski 2014，CC BY-NC-SA 4.0）：30 段跌倒、40 段日常活動，Kinect RGB 鏡頭 0（平行地面）。
    - 下載（--download）：每段「下載 RGB 壓縮檔 → 解壓 PNG → MediaPipe 抓骨架（和 UP-Fall 同一套設定）→ 刪掉影像」，
      硬碟同時只有一段的影像。時間用官方 *-data.csv 的逐幀時間戳。中斷後重跑會跳過已完成的。
    - 標註（官方 urfall-cam0-*.csv，逐幀）：-1 = 沒躺下、0 = 正在跌倒、1 = 躺在地上。
      跌倒開始 = 第一個 0（沒有 0 就用第一個 1），躺下 = 第一個 1。
    - 評估：門檻、連續窗口數都用模型資料夾 config.json 裡在 UP-Fall 上挑好的值，所以對 URFD 是完全獨立的測試。
        sensitivity  在「跌倒開始 ≤ t < 躺下」之間警報曾經開啟的跌倒段比例
        lead         躺下 − 上述區間內第一次警報（URFD 沒有撞地時間，「躺下」比撞地稍晚，lead 會略為高估）
        每小時誤報   日常活動中警報「從關到開」的次數 ÷ 有機率輸出的時間
        PR-AUC       窗口層次、和門檻無關：「正在跌倒」的幀 vs 其他幀（跌倒段躺下之後的幀不算）
      注意：URFD 的「正在跌倒」每一段都標成固定 30 幀（約 1.0 秒），是固定長度，不是真正的事件起點，
      所以 lead time 只能當參考。
    - 門檻敏感度表（threshold_sweep_*.csv）：同一份機率換不同門檻的結果。只用來說明「換資料集後機率分布
      變了」，**不能拿來在 URFD 上挑門檻**（那就是用測試資料挑超參數）。
    - --compare-norm：另外訓練一個「拿掉尺度正規化」的模型（同 ablation.py 的 no_scale_norm），門檻用同一套規則
      在它自己的 UP-Fall LOSO 機率上挑，再一起在 URFD 上比。UP-Fall 只有一支固定鏡頭，正規化的好處要在
      拍攝距離不同的資料上才看得出來。

用法：
    uv run urfd.py --download                          # 約 4.3 GB，逐段下載
    uv run urfd.py                                     # 用 models/fall_xgb_1.0s 評估
    uv run urfd.py --bundle models/fall_rf_1.0s
    uv run urfd.py --compare-norm

輸出：
    rawdata/urfd/labels/                    官方標註與各段時間戳（不進 git）
    cache/urfd/skeletons/{段名}.csv、.json   MediaPipe 骨架（格式同 skeletons/）與影像大小
    outputs/urfd/results.csv                每個模型一列
    outputs/urfd/trials_{模型}.csv           每一段的結果
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from detector import FallDetector
from evaluate import LEAD_TARGET_S

ROOT = Path(__file__).resolve().parent
BASE_URL = "http://fenix.ur.edu.pl/~mkepski/ds/data"
RAW = ROOT / "rawdata" / "urfd"
LABEL_DIR = RAW / "labels"
SKEL_DIR = ROOT / "cache" / "urfd" / "skeletons"
OUT_DIR = ROOT / "outputs" / "urfd"
SEQS = [f"fall-{i:02d}" for i in range(1, 31)] + [f"adl-{i:02d}" for i in range(1, 41)]
LABEL_FILES = ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv")
FRAME_RE = re.compile(r"-(\d+)\.png$")


# ---------------------------------------------------------------- 下載與萃取
def _fetch(url: str, out: Path, retries: int = 3) -> None:
    for k in range(1, retries + 1):
        try:
            tmp = out.with_suffix(out.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size == 0:
                raise RuntimeError("檔案是空的")
            tmp.rename(out)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  下載失敗（第 {k}/{retries} 次）：{url}：{e}")
            if k < retries:
                time.sleep(10 * k)
    raise RuntimeError(f"下載失敗：{url}，稍後重跑即可（已完成的會跳過）")


def ensure_labels() -> None:
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    for f in LABEL_FILES + tuple(f"{s}-data.csv" for s in SEQS):
        if not (LABEL_DIR / f).exists():
            _fetch(f"{BASE_URL}/{f}", LABEL_DIR / f)


def frame_times(seq: str) -> dict:
    """官方 {段名}-data.csv：第 1 欄是幀號（從 1 開始），第 2 欄是毫秒。回傳 {幀號: 秒}。"""
    df = pd.read_csv(LABEL_DIR / f"{seq}-data.csv", header=None)
    return dict(zip(df[0].astype(int), df[1].astype(float) / 1000))


def download_one(seq: str) -> None:
    from extract_skeletons import ensure_model, extract
    out_csv = SKEL_DIR / f"{seq}.csv"
    if out_csv.exists():
        return
    ensure_model()
    work = RAW / "tmp" / seq                       # 每段用全新的空資料夾
    shutil.rmtree(work, ignore_errors=True)
    (work / "img").mkdir(parents=True)
    zpath = work / f"{seq}-cam0-rgb.zip"
    t0 = time.time()
    _fetch(f"{BASE_URL}/{seq}-cam0-rgb.zip", zpath)
    size_mb = zpath.stat().st_size / 2**20
    # 只取 .png，而且只用檔名（丟掉壓縮檔裡的路徑），避免解壓到資料夾外面
    imgs = []
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            name = Path(m).name
            if name.startswith("._") or not FRAME_RE.search(name):
                continue
            p = work / "img" / name
            p.write_bytes(z.read(m))
            imgs.append(p)
    zpath.unlink()
    ft = frame_times(seq)
    imgs = sorted((p for p in imgs if int(FRAME_RE.search(p.name).group(1)) in ft),
                  key=lambda p: int(FRAME_RE.search(p.name).group(1)))
    times = [ft[int(FRAME_RE.search(p.name).group(1))] for p in imgs]
    h, w = cv2.imread(str(imgs[0])).shape[:2]
    SKEL_DIR.mkdir(parents=True, exist_ok=True)
    det, _ = extract(imgs, times, out_csv, None)
    (SKEL_DIR / f"{seq}.json").write_text(json.dumps({"width": w, "height": h, "n_frames": len(imgs),
                                                      "detected": det}))
    shutil.rmtree(work)
    print(f"  {seq}：{size_mb:.0f} MB、{len(imgs)} 幀、偵測率 {det / len(imgs):.0%}、{time.time() - t0:.0f} 秒", flush=True)


# ---------------------------------------------------------------- 讀取
def load_labels() -> dict:
    """回傳 {段名: {幀號: 標籤}}。"""
    out = {}
    for f in LABEL_FILES:
        df = pd.read_csv(LABEL_DIR / f, header=None)
        for seq, g in df.groupby(0):
            out[seq] = dict(zip(g[1].astype(int), g[2].astype(int)))
    return out


def load_seq(seq: str, labels: dict) -> dict:
    df = pd.read_csv(SKEL_DIR / f"{seq}.csv")
    info = json.loads((SKEL_DIR / f"{seq}.json").read_text())
    T = len(df)
    skel = np.full((T, 33, 4), np.nan)
    cols = [f"j{j}_{a}" for j in range(33) for a in ("x", "y", "z", "v")]
    ok = df["detected"].to_numpy() == 1
    skel[ok] = df.loc[ok, cols].to_numpy(float).reshape(-1, 33, 4)
    t = df["timestamp"].to_numpy(float)
    frame = df["image"].map(lambda s: int(FRAME_RE.search(s).group(1))).to_numpy()
    lab = np.array([labels.get(seq, {}).get(int(f), -9) for f in frame])   # -9 = 這一幀沒有標註
    return {"name": seq, "t": t - t[0], "skel": skel, "label": lab, "frame_size": (info["width"], info["height"]),
            "is_fall": seq.startswith("fall")}


# ---------------------------------------------------------------- 評估
def run_detector(seq: dict, step_factory) -> tuple[np.ndarray, np.ndarray]:
    """逐幀跑偵測器；step_factory(frame_size) 回傳一個 step(landmarks, t) -> (prob, alarm) 的函式。"""
    step = step_factory(seq["frame_size"])
    probs = np.full(len(seq["t"]), np.nan)
    alarms = np.zeros(len(seq["t"]), bool)
    for i in range(len(seq["t"])):
        probs[i], alarms[i] = step(seq["skel"][i], seq["t"][i])
    return probs, alarms


def score(seqs: list[dict], results: dict, name: str) -> tuple[dict, pd.DataFrame]:
    rows, y_win, p_win = [], [], []
    for s in seqs:
        probs, alarms = results[s["name"]]
        t, lab = s["t"], s["label"]
        rising = alarms & ~np.r_[False, alarms[:-1]]
        has = np.isfinite(probs)
        dt = np.diff(t)
        covered = float(dt[has[1:] & has[:-1]].sum())
        row = {"name": s["name"], "is_fall": s["is_fall"], "detection_rate": float(np.isfinite(s["skel"][:, 0, 0]).mean()),
               "detected": np.nan, "lead_s": np.nan, "early_alarm": False, "false_alarms": 0, "covered_s": covered}
        if s["is_fall"]:
            i_lie = np.flatnonzero(lab == 1)
            i_fall = np.flatnonzero(lab == 0)
            if len(i_lie):
                t_lie = t[i_lie[0]]
                t_on = t[i_fall[0]] if len(i_fall) and i_fall[0] < i_lie[0] else t_lie
                hit = np.flatnonzero(alarms & (t >= t_on) & (t < t_lie))
                row["detected"] = bool(hit.size)
                row["lead_s"] = float(t_lie - t[hit[0]]) if hit.size else np.nan
                row["early_alarm"] = bool((rising & (t < t_on)).any())   # 跌倒開始之前就響（不算進每小時誤報）
                row["t_onset"], row["t_lying"] = t_on, t_lie
                pre = (t < t_lie) & has
                y_win.append(((t >= t_on) & (t < t_lie))[pre])
                p_win.append(probs[pre])
        else:
            row["false_alarms"] = int(rising.sum())
            y_win.append(np.zeros(has.sum(), bool))
            p_win.append(probs[has])
        rows.append(row)
    per = pd.DataFrame(rows)
    fall, adl = per[per.is_fall], per[~per.is_fall]
    det = fall.detected.fillna(False).astype(bool)
    y, p = np.concatenate(y_win), np.concatenate(p_win)
    h = adl.covered_s.sum() / 3600
    summary = {
        "model": name, "n_fall": len(fall), "n_adl": len(adl),
        "sensitivity": det.mean(), "lead_median_s": fall.lead_s[det].median(),
        "lead_ge_200ms": (fall.lead_s >= LEAD_TARGET_S).mean(),
        "early_alarms": int(fall.early_alarm.sum()),
        "adl_minutes": h * 60, "adl_false_alarms": int(adl.false_alarms.sum()),
        "fa_per_hour": adl.false_alarms.sum() / h if h > 0 else np.nan,
        "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
        "adl_detection_rate": adl.detection_rate.mean(), "fall_detection_rate": fall.detection_rate.mean(),
    }
    return summary, per


SWEEP_THRS = (0.5, 0.7, 0.9, 0.95, 0.99, 0.995, 0.998)


def alarms_from_probs(probs: np.ndarray, thr: float, n_consec: int) -> np.ndarray:
    """和 FallDetector 相同的警報邏輯：連續 n_consec 個有輸出的窗口 ≥ thr；沒有輸出（NaN）時歸零。"""
    out = np.zeros(len(probs), bool)
    streak = 0
    for i, p in enumerate(probs):
        streak = streak + 1 if (np.isfinite(p) and p >= thr) else 0
        out[i] = streak >= n_consec
    return out


def threshold_sweep(seqs: list[dict], res: dict, name: str, n_consec: int) -> pd.DataFrame:
    """同一份機率、不同門檻的結果（連續窗口數不變）。只用來說明，不用來挑門檻。"""
    rows = []
    for thr in SWEEP_THRS:
        r = {k: (p, alarms_from_probs(p, thr, n_consec)) for k, (p, _) in res.items()}
        s, _ = score(seqs, r, name)
        rows.append({"thr": thr, "n_consec": n_consec, "sensitivity": s["sensitivity"],
                     "lead_median_s": s["lead_median_s"], "adl_false_alarms": s["adl_false_alarms"],
                     "adl_minutes": s["adl_minutes"]})
    return pd.DataFrame(rows)


def bundle_factory(bundle: Path):
    def make(frame_size):
        det = FallDetector(bundle, frame_size=frame_size, activity=None)
        return det.step
    return make


def no_norm_factory():
    """「拿掉尺度正規化」的模型：在 UP-Fall 上做 LOSO → 用 tune_threshold 的規則挑門檻 → 用全部受試者訓練。"""
    from ablation import _FixedScale, windows
    from baseline_ml import loso, make_model
    from evaluate import AlarmScanner
    from features import StreamingFeatures
    from make_windows import StreamingWindow
    from preprocess import Config
    from tune_threshold import choose

    d = windows("no_scale_norm")
    meta = d["meta"]
    y, g = meta.label.to_numpy(), meta.subject.to_numpy()
    prob, _ = loso(d["X_stat"], y, g, "xgb")
    thr, nc, _ = choose(AlarmScanner(meta, d["trials"]), prob, np.unique(g))
    m = make_model("xgb", y)
    m.fit(d["X_stat"], y)
    cfg = d["cfg"]
    print(f"  拿掉尺度正規化的模型：門檻 {thr}、連續 {nc}（UP-Fall LOSO 上用同一套規則挑）")

    def make(frame_size):
        sp = _FixedScale(Config(aspect=frame_size[0] / frame_size[1]))
        sf, sw = StreamingFeatures(lag_s=cfg["lag_s"]), StreamingWindow(cfg["win"], cfg["hz"], cfg["min_valid"],
                                                                          cfg["min_span"])
        state = {"streak": 0}

        def step(lm, t):
            fr = sp.step(np.asarray(lm, float), t)
            w = sw.step(sf.step(fr, t), fr["valid"], t)
            if w is None:
                state["streak"] = 0
                return float("nan"), False
            p = float(m.predict_proba(w["X_stat"][None].astype(np.float32))[0, 1])
            state["streak"] = state["streak"] + 1 if p >= thr else 0
            return p, state["streak"] >= nc
        return step
    return make, thr, nc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="下載並萃取骨架（約 4.3 GB，逐段處理）")
    ap.add_argument("--bundle", type=Path, nargs="+", default=[ROOT / "models" / "fall_xgb_1.0s"])
    ap.add_argument("--compare-norm", action="store_true", help="另外比較拿掉尺度正規化的模型")
    args = ap.parse_args()

    ensure_labels()
    if args.download:
        for k, s in enumerate(SEQS, 1):
            print(f"[{k}/{len(SEQS)}] {s}", flush=True)
            download_one(s)
        raise SystemExit

    labels = load_labels()
    missing = [s for s in SEQS if not (SKEL_DIR / f"{s}.csv").exists()]
    if missing:
        raise SystemExit(f"還有 {len(missing)} 段沒有骨架，先執行 uv run urfd.py --download")
    seqs = [load_seq(s, labels) for s in SEQS]
    models = [(b.name, bundle_factory(b), json.loads((b / "config.json").read_text())) for b in args.bundle]
    if args.compare_norm:
        f, thr, nc = no_norm_factory()
        models.append(("no_scale_norm_xgb", f, {"thr": thr, "n_consec": nc}))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, factory, conf in models:
        res = {s["name"]: run_detector(s, factory) for s in seqs}
        summary, per = score(seqs, res, name)
        summary.update({"thr": conf["thr"], "n_consec": conf["n_consec"]})
        per.to_csv(OUT_DIR / f"trials_{name}.csv", index=False)
        sw = threshold_sweep(seqs, res, name, conf["n_consec"])
        sw.to_csv(OUT_DIR / f"threshold_sweep_{name}.csv", index=False)
        print(f"  {name} 門檻敏感度（只用來說明，不用來挑門檻）：" + "、".join(
            f"{r.thr}→sens {r.sensitivity:.2f}/誤報 {r.adl_false_alarms}" for r in sw.itertuples()))
        rows.append(summary)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()}, flush=True)
    new = pd.DataFrame(rows)
    path = OUT_DIR / "results.csv"
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.model.isin(new.model)], new], ignore_index=True)
    new.to_csv(path, index=False)
    show = pd.DataFrame({
        "模型": new.model, "門檻": new.thr, "連續": new.n_consec, "跌倒sens": new.sensitivity.round(3),
        "lead中位(ms)": (new.lead_median_s * 1000).round(0), "lead≥200ms": new.lead_ge_200ms.round(3),
        "提早警報": new.early_alarms, "誤報/小時": new.fa_per_hour.round(1), "誤報次數": new.adl_false_alarms,
        "日常活動(分)": new.adl_minutes.round(1), "PR-AUC": new.pr_auc.round(3), "ROC-AUC": new.roc_auc.round(3),
    })
    print("\n" + show.to_string(index=False))
    print(f"\n結果 → {OUT_DIR}")
