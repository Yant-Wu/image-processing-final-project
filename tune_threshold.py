"""步驟 7b：用巢狀 LOSO 挑警報門檻 thr 和連續窗口數 n_consec，並決定交付模型用的設定。

功能：
    thr 和 n_consec 是超參數，不能用測試受試者的結果來挑，否則誤報率會被低估。這支用巢狀 LOSO：
    - 外層 17 輪：每輪留一位受試者 s 當測試，用其他 16 人訓練模型，得到 s 的機率。
    - 內層：只在那 16 人裡再做一次 LOSO（16 輪），得到他們的 out-of-fold 機率，在這上面挑 (thr, n_consec)。
    - 把挑到的設定套到 s 的機率上。17 位受試者的結果合起來，就是「連挑門檻都沒看過測試資料」的成績，可以寫進報告。
    挑選規則（事先固定，不看外層結果調整）：
        在 sensitivity ≥ SENS_MIN 且 lead ≥ 200 ms 的比例 ≥ LEAD_MIN 的組合中，選日常活動每小時誤報最少的；
        同分時選 sensitivity 高的，再同分選 lead time 中位數長的。沒有組合達標時，選 sensitivity 最高的。
    交付用的設定：同一套規則，套在全部 17 人的 LOSO 機率（= 外層機率）上挑一次。這組設定在 17 人上的成績
    是挑出來的，會偏樂觀；報告請用巢狀 LOSO 的成績。export_model.py 會讀 deploy_*.json。

用法：
    uv run tune_threshold.py --check                        # 先確認向量化的警報邏輯和 evaluate.alarm_metrics 完全一致
    uv run tune_threshold.py --model xgb                    # 17 × 17 次訓練；和 RF 同時跑時 XGBoost 約 18 分鐘
    uv run tune_threshold.py --model xgb rf                 # RF 約 25 分鐘（同上）
    uv run tune_threshold.py --model xgb --select-only      # 已有 cache/nested/ 的機率時，只重新挑門檻
    uv run tune_threshold.py --model cnn --subjects 1 2 3   # 開發用：只用部分受試者（結果存成 *_dev，不會被交付使用）

輸出：
    cache/nested/{model}_{win}s.npz                      外層機率 (N,) 與內層機率 (受試者數, N)
    outputs/tune_threshold/results.csv                   巢狀 LOSO 的成績，每個（模型, 窗口長度）一列
    outputs/tune_threshold/choices_{model}_{win}s.csv    每一輪挑到的 thr、n_consec，以及它在內層的成績
    outputs/tune_threshold/trials_{model}_{win}s.csv     每個試次的偵測結果（格式同 baseline 的 trials_*.csv）
    outputs/tune_threshold/deploy_{model}_{win}s.json    交付用的 thr、n_consec，以及巢狀 LOSO 的成績
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from baseline_ml import make_model
from evaluate import FALL_IDS, AlarmScanner, alarm_metrics
from make_windows import load_windows

ROOT = Path(__file__).resolve().parent
NESTED_DIR = ROOT / "cache" / "nested"
OUT_DIR = ROOT / "outputs" / "tune_threshold"
ML_MODELS = ("xgb", "rf")
DL_MODELS = ("cnn", "lstm", "vit")

SENS_MIN = 0.95   # 提案目標：跌倒 sensitivity ≥ 0.95
LEAD_MIN = 0.95   # 至少 95% 的跌倒要在撞地前 200 ms 以上警報
# 門檻上限 0.999：再往上，內層的選擇只取決於少數幾個窗口，換到 webcam 時也更容易因為機率分布不同而整個失靈
THR_GRID = (0.5, 0.7, 0.8, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.993, 0.995, 0.997, 0.998, 0.999)
NC_GRID = (1, 2, 3, 5, 8, 12)   # 20 fps 時 12 個窗口約 0.6 秒，已經接近前兆期的中位數 0.9 秒


def deploy_path(model: str, win: float) -> Path:
    return OUT_DIR / f"deploy_{model}_{win}s.json"


# ---------------------------------------------------------------- 訓練
def fit_predict(model: str, d: dict, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """用 tr 訓練、預測 te；做法和 baseline_ml.py / baseline_dl.py 的 LOSO 完全相同（含只用訓練資料標準化）。"""
    y = d["meta"].label.to_numpy()
    if model in ML_MODELS:
        X = d["X_stat"]
        m = make_model(model, y[tr])
        m.fit(X[tr], y[tr])
        return m.predict_proba(X[te])[:, 1]
    from baseline_dl import fit, predict, standardize_params, transform
    X = d["X_seq"]
    mean, std = standardize_params(X[tr])
    _, n_steps, n_feat = X.shape
    net = fit(model, transform(X[tr], mean, std), y[tr], n_steps, n_feat)
    return predict(net, transform(X[te], mean, std))


def nested_probs(model: str, d: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """回傳 (外層機率 (N,), 內層機率 (S, N), 受試者 (S,))。inner[k] 是外層測試受試者為 subs[k] 時，
    其他人在內層 LOSO 的機率；subs[k] 自己的位置是 NaN（它在這一輪完全沒被看過）。"""
    g = d["meta"].subject.to_numpy()
    subs = np.unique(g)
    outer = np.full(len(g), np.nan)
    inner = np.full((len(subs), len(g)), np.nan)
    t0 = time.time()
    for k, s in enumerate(subs):
        te = np.flatnonzero(g == s)
        outer[te] = fit_predict(model, d, np.flatnonzero(g != s), te)
        for s2 in subs[subs != s]:
            te2 = np.flatnonzero(g == s2)
            inner[k, te2] = fit_predict(model, d, np.flatnonzero((g != s) & (g != s2)), te2)
        print(f"\r  {model}: 外層 {k + 1}/{len(subs)}（受試者 {s}），已 {time.time() - t0:.0f} 秒", end="", flush=True)
    print()
    return outer, inner, subs


# ---------------------------------------------------------------- 挑門檻
def choose(sc: AlarmScanner, prob: np.ndarray, subjects, sens_min: float = SENS_MIN,
           lead_min: float = LEAD_MIN) -> tuple[float, int, dict]:
    """在 subjects 的機率上，依檔案開頭的規則挑 (thr, n_consec)。回傳 (thr, n_consec, 這組設定在 subjects 上的成績)。"""
    best = None
    for thr in THR_GRID:
        for nc in NC_GRID:
            s = sc.scan(prob, thr, nc, subjects)
            ok = s["sensitivity"] >= sens_min and s["lead_ge_200ms"] >= lead_min
            lead = s["lead_median_s"] if np.isfinite(s["lead_median_s"]) else -1.0
            key = (ok, -s["fa_per_hour"] if ok else s["sensitivity"], s["sensitivity"], lead)
            if best is None or key > best[0]:
                best = (key, thr, nc, s)
    return best[1], best[2], best[3]


def poisson_ci(k: int, hours: float, level: float = 0.95) -> tuple[float, float]:
    """每小時誤報的信賴區間（Poisson 精確區間）。日常活動只有約 1.2 小時，誤報次數很少，區間會很寬。"""
    a = (1 - level) / 2
    lo = chi2.ppf(a, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(1 - a, 2 * k + 2) / 2
    return lo / hours, hi / hours


def _round(d: dict) -> dict:
    return {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else
                round(float(v), 4) if isinstance(v, (float, np.floating)) else
                int(v) if isinstance(v, (np.integer,)) else v) for k, v in d.items()}


def select(model: str, win: float, d: dict, outer: np.ndarray, inner: np.ndarray, subs: np.ndarray,
           sens_min: float, lead_min: float, tag: str) -> dict:
    meta, trials = d["meta"], d["trials"]
    sc = AlarmScanner(meta, trials)

    # 1. 每一輪只看內層機率挑設定
    rows = []
    for k, s in enumerate(subs):
        thr, nc, s_in = choose(sc, inner[k], subs[subs != s], sens_min, lead_min)
        rows.append({"subject": int(s), "thr": thr, "n_consec": nc,
                     **{f"inner_{key}": v for key, v in s_in.items()}})
    ch = pd.DataFrame(rows)
    thr_by = dict(zip(ch.subject, ch.thr))
    nc_by = dict(zip(ch.subject, ch.n_consec))

    # 2. 套到外層機率；用 evaluate.alarm_metrics 逐受試者再算一次，產生每個試次的明細並交叉核對
    nested = sc.scan(outer, thr_by, nc_by, subs)
    pers = []
    for s in subs:
        m = (meta.subject == s).to_numpy()
        _, per = alarm_metrics(meta[m].reset_index(drop=True), trials[trials.subject == s], outer[m],
                               thr_by[s], nc_by[s])
        pers.append(per)
    per = pd.concat(pers, ignore_index=True)
    fall = per[per.activity.isin(FALL_IDS)]
    assert int(fall.detected.astype(bool).sum()) == round(nested["sensitivity"] * nested["n_fall"]), "偵測數不一致"
    assert int(per[~per.activity.isin(FALL_IDS)].false_alarms.sum()) == nested["adl_false_alarms"], "誤報數不一致"
    nested["fa_ci95"] = poisson_ci(nested["adl_false_alarms"], nested["adl_hours"])

    # 3. 交付用：同一套規則，用全部受試者的 LOSO 機率（外層）挑一次
    thr_dep, nc_dep, s_dep = choose(sc, outer, subs, sens_min, lead_min)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ch.to_csv(OUT_DIR / f"choices_{model}_{win}s{tag}.csv", index=False)
    per.to_csv(OUT_DIR / f"trials_{model}_{win}s{tag}.csv", index=False)
    from export_model import _git_info
    rule = {"sens_min": sens_min, "lead_min": lead_min, "objective": "min ADL false alarms per hour",
            "thr_grid": list(THR_GRID), "nc_grid": list(NC_GRID)}
    dep = {"model": model, "win": win, "thr": thr_dep, "n_consec": nc_dep, "rule": rule,
           "subjects": [int(s) for s in subs],
           "nested_loso": _round({**{k: v for k, v in nested.items() if k != "fa_ci95"},
                                  "fa_ci95_low": nested["fa_ci95"][0], "fa_ci95_high": nested["fa_ci95"][1]}),
           "nested_choices": {"thr": sorted(set(ch.thr)), "n_consec": sorted(set(int(x) for x in ch.n_consec))},
           "loso_at_deploy_setting_optimistic": _round(s_dep),
           "date": datetime.now().isoformat(timespec="seconds"), "git": _git_info()}
    (OUT_DIR / f"deploy_{model}_{win}s{tag}.json").write_text(json.dumps(dep, ensure_ascii=False, indent=2))
    return {"model": model, "win": win, "sens_min": sens_min, "lead_min": lead_min, **nested,
            "fa_ci95_low": nested["fa_ci95"][0], "fa_ci95_high": nested["fa_ci95"][1],
            "thr_range": f"{ch.thr.min()}–{ch.thr.max()}", "nc_range": f"{ch.n_consec.min()}–{ch.n_consec.max()}",
            "deploy_thr": thr_dep, "deploy_n_consec": nc_dep}


def save_results(rows: list[dict], path: Path) -> pd.DataFrame:
    """同一組（模型, 窗口長度）重跑會覆蓋舊的那一列。"""
    new = pd.DataFrame(rows).drop(columns=["fa_ci95"], errors="ignore")
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(["model", "win"]).index.isin(new.set_index(["model", "win"]).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values(["win", "model"]).reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


# ---------------------------------------------------------------- 檢查用
def check(win: float) -> bool:
    """AlarmScanner 和 evaluate.alarm_metrics 在幾組設定、部分受試者、逐受試者設定下是否完全一致。"""
    d = load_windows(win)
    meta, trials = d["meta"], d["trials"]
    oof = ROOT / "cache" / "oof" / f"xgb_{win}s.npz"
    prob = np.load(oof)["prob"].astype(float)
    sc = AlarmScanner(meta, trials)
    keys = ("n_fall", "sensitivity", "lead_median_s", "lead_ge_200ms", "adl_hours", "adl_false_alarms",
            "fa_per_hour", "prefall_false_alarms")
    ok_all = True
    for thr, nc, subs in [(0.5, 3, None), (0.9, 3, None), (0.99, 5, None), (0.998, 1, None), (0.9, 2, [1, 5, 15])]:
        m = np.ones(len(meta), bool) if subs is None else meta.subject.isin(subs).to_numpy()
        tr = trials if subs is None else trials[trials.subject.isin(subs)]
        ref, _ = alarm_metrics(meta[m].reset_index(drop=True), tr, prob[m], thr, nc)
        mine = sc.scan(prob, thr, nc, subs)
        ok = all(np.isclose(ref[k], mine[k], equal_nan=True) for k in keys)
        ok_all &= ok
        print(f"thr {thr}、連續 {nc}、受試者 {subs or '全部'}：{'一致' if ok else f'不一致 {ref} {mine}'}")
    # 逐受試者不同設定：和「每位受試者各自跑 alarm_metrics 再合起來」比
    subs = np.unique(meta.subject)
    thr_by = {s: THR_GRID[i % len(THR_GRID)] for i, s in enumerate(subs)}
    nc_by = {s: NC_GRID[i % len(NC_GRID)] for i, s in enumerate(subs)}
    mine = sc.scan(prob, thr_by, nc_by)
    det = fa = 0
    for s in subs:
        m = (meta.subject == s).to_numpy()
        _, per = alarm_metrics(meta[m].reset_index(drop=True), trials[trials.subject == s], prob[m], thr_by[s], nc_by[s])
        det += int(per[per.activity.isin(FALL_IDS)].detected.astype(bool).sum())
        fa += int(per[~per.activity.isin(FALL_IDS)].false_alarms.sum())
    ok = det == round(mine["sensitivity"] * mine["n_fall"]) and fa == mine["adl_false_alarms"]
    ok_all &= ok
    print(f"逐受試者不同設定：{'一致' if ok else f'不一致（偵測 {det} vs {mine}，誤報 {fa}）'}")
    return ok_all


def print_table(df: pd.DataFrame) -> None:
    show = pd.DataFrame({
        "模型": df.model, "窗口(s)": df.win,
        "跌倒sens": df.sensitivity.round(3),
        "lead中位(ms)": (df.lead_median_s * 1000).round(0),
        "lead≥200ms": df.lead_ge_200ms.round(3),
        "誤報/小時": df.fa_per_hour.round(2),
        "95%區間": [f"{a:.1f}–{b:.1f}" for a, b in zip(df.fa_ci95_low, df.fa_ci95_high)],
        "誤報次數": df.adl_false_alarms, "其中撿東西": df.pickup_false_alarms,
        "跌倒前警報": df.prefall_false_alarms,
        "各輪thr": df.thr_range, "各輪連續": df.nc_range,
        "交付thr": df.deploy_thr, "交付連續": df.deploy_n_consec,
    })
    print(show.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["xgb"], choices=ML_MODELS + DL_MODELS)
    ap.add_argument("--win", type=float, default=1.0)
    ap.add_argument("--select-only", action="store_true", help="不重新訓練，用 cache/nested/ 裡的機率重新挑")
    ap.add_argument("--subjects", type=int, nargs="+", help="開發用：只用這些受試者（輸出加上 _dev）")
    ap.add_argument("--sens-min", type=float, default=SENS_MIN, help="敏感度分析用；正式結果請用預設值")
    ap.add_argument("--lead-min", type=float, default=LEAD_MIN, help="敏感度分析用；正式結果請用預設值")
    ap.add_argument("--check", action="store_true", help="只驗證 AlarmScanner 和 alarm_metrics 一致")
    args = ap.parse_args()

    if args.check:
        raise SystemExit(0 if check(args.win) else 1)

    d = load_windows(args.win)
    tag = ""
    if args.subjects:
        tag = "_dev"
        m = d["meta"].subject.isin(args.subjects).to_numpy()
        d = {**d, "X_stat": d["X_stat"][m], "X_seq": d["X_seq"][m], "meta": d["meta"][m].reset_index(drop=True),
             "trials": d["trials"][d["trials"].subject.isin(args.subjects)].reset_index(drop=True)}
    if (args.sens_min, args.lead_min) != (SENS_MIN, LEAD_MIN):
        tag += f"_s{args.sens_min}_l{args.lead_min}"   # 敏感度分析不覆蓋正式結果

    NESTED_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.model:
        cache = NESTED_DIR / f"{name}_{args.win}s{'_dev' if args.subjects else ''}.npz"
        if args.select_only:
            z = np.load(cache)
            outer, inner, subs = z["outer"], z["inner"], z["subs"]
        else:
            print(f"[win {args.win}s] {name}：巢狀 LOSO")
            outer, inner, subs = nested_probs(name, d)
            np.savez(cache, outer=outer.astype(np.float32), inner=inner.astype(np.float32), subs=subs)
            outer, inner = outer.astype(np.float32), inner.astype(np.float32)   # 和 --select-only 讀回來的一樣
        rows.append(select(name, args.win, d, outer.astype(float), inner.astype(float), subs,
                           args.sens_min, args.lead_min, tag))

    df = pd.DataFrame(rows) if tag else save_results(rows, OUT_DIR / "results.csv")
    print(f"\n挑選規則：內層 sensitivity ≥ {args.sens_min}、lead≥200ms 比例 ≥ {args.lead_min}，誤報最少")
    print_table(df[df.set_index(["model", "win"]).index.isin([(r["model"], r["win"]) for r in rows])])
    print(f"\n交付設定 → {OUT_DIR}/deploy_{{model}}_{{win}}s{tag}.json（export_model.py 會讀）")
