"""階段 2：傳統機器學習 baseline（Random Forest、XGBoost），以 LOSO 評估跌倒前兆偵測。

功能：
    讀 make_windows.py 的 X_stat（12 個特徵 × 窗口內 6 個統計量 = 72 欄），用 Leave-One-Subject-Out 評估：
    每輪留一位受試者當測試、其餘 16 位訓練，共 17 輪；禁止隨機切分，因為同一人的相鄰窗口幾乎一樣，隨機切會嚴重高估。
    - 補值（訓練資料的中位數）包在 Pipeline 裡，只用訓練 fold 計算。樹模型不受特徵尺度影響，所以不做標準化。
    - 類別不平衡（前兆 : 正常 ≈ 1 : 20）：RF 用 class_weight="balanced"，XGBoost 用 scale_pos_weight = 負樣本數 ÷ 正樣本數。
    - 超參數用常見的預設值，不調參：baseline 的目的是當比較基準，調參要另外用巢狀交叉驗證，否則會偷看測試資料。
    每個窗口都得到「它所屬受試者被留出來時」的預測機率（out-of-fold），再用 evaluate.py 算：
        窗口層次  macro-F1（每輪算一次，取平均 ± 標準差）、前兆 recall / precision、PR-AUC
        試次層次  跌倒 sensitivity、lead time、日常活動每小時誤報（警報 = 連續 --n-consec 個窗口 ≥ --thr）
    門檻和連續窗口數是事先固定的，沒有用測試資料挑；階段 3 再在訓練 fold 內調。

用法：
    uv run baseline_ml.py                       # win 1.0，RF + XGBoost
    uv run baseline_ml.py --win 0.5 1.0 1.5     # 比較窗口長度
    uv run baseline_ml.py --models xgb --thr 0.5 --n-consec 3

輸出：
    outputs/baseline_ml/results.csv                  每個（模型, 窗口長度）一列，所有指標；重跑同一組會覆蓋那一列
    outputs/baseline_ml/trials_{model}_{win}s.csv    每個試次的偵測結果、lead time、誤報次數
    outputs/baseline_ml/importance_{model}_{win}s.csv  特徵重要度（17 輪平均）
    cache/oof/{model}_{win}s.npz                     每個窗口的 out-of-fold 機率（順序同 load_windows），給階段 3 調門檻用
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline

from evaluate import N_CONSEC, THR, alarm_metrics, window_metrics
from make_windows import load_windows

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "baseline_ml"
OOF_DIR = ROOT / "cache" / "oof"
SEED = 0
MODELS = ("rf", "xgb")


def make_model(name: str, y_train: np.ndarray):
    if name == "rf":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                   n_jobs=-1, random_state=SEED),
        )
    if name == "xgb":
        from xgboost import XGBClassifier   # Mac 需要 OpenMP：brew install libomp
        spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        # XGBoost 原生支援缺值（每個分裂點會學缺值該往哪邊走），所以不補值
        return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
                             n_jobs=-1, random_state=SEED)
    raise ValueError(name)


def _importance(model) -> np.ndarray:
    est = model[-1] if hasattr(model, "steps") else model
    return np.asarray(est.feature_importances_, float)


def loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray, name: str):
    """回傳 (out-of-fold 機率, 每個窗口被當測試時的 fold 編號 = 受試者, 每輪的特徵重要度)。"""
    prob = np.full(len(y), np.nan)
    imps = []
    for k, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, groups), 1):
        model = make_model(name, y[tr])
        model.fit(X[tr], y[tr])
        prob[te] = model.predict_proba(X[te])[:, 1]
        imps.append(_importance(model))
        print(f"\r  {name}: fold {k}/17（受試者 {groups[te][0]}）", end="", flush=True)
    print()
    assert np.isfinite(prob).all()
    return prob, np.array(imps)


def per_fold_window_metrics(meta: pd.DataFrame, prob: np.ndarray, thr: float) -> pd.DataFrame:
    rows = [{"subject": s, **window_metrics(meta.label.to_numpy()[i], prob[i], thr)}
            for s, i in meta.groupby("subject").indices.items()]
    return pd.DataFrame(rows)


def run(win: float, name: str, thr: float, n_consec: int) -> dict:
    d = load_windows(win)
    X, meta, trials = d["X_stat"], d["meta"], d["trials"]
    y, groups = meta.label.to_numpy(), meta.subject.to_numpy()
    t0 = time.time()
    prob, imps = loso(X, y, groups, name)
    elapsed = time.time() - t0

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OOF_DIR / f"{name}_{win}s.npz", prob=prob.astype(np.float32), fold=groups)

    pooled = window_metrics(y, prob, thr)
    folds = per_fold_window_metrics(meta, prob, thr)
    alarm, per_trial = alarm_metrics(meta, trials, prob, thr, n_consec)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_trial.to_csv(OUT_DIR / f"trials_{name}_{win}s.csv", index=False)
    pd.DataFrame({"feature": d["stat_names"], "importance": imps.mean(0), "std": imps.std(0)}) \
        .sort_values("importance", ascending=False) \
        .to_csv(OUT_DIR / f"importance_{name}_{win}s.csv", index=False)

    return {
        "model": name, "win": win, "thr": thr, "n_consec": n_consec,
        "n_windows": len(y), "n_pos": int(y.sum()),
        "macro_f1_mean": folds.macro_f1.mean(), "macro_f1_std": folds.macro_f1.std(),
        "pre_recall_mean": folds.pre_recall.mean(), "pre_recall_std": folds.pre_recall.std(),
        "pre_precision_pooled": pooled["pre_precision"], "pr_auc_pooled": pooled["pr_auc"],
        "roc_auc_pooled": pooled["roc_auc"],
        **alarm, "train_s": elapsed,
    }


def save_results(rows: list[dict], path: Path | None = None) -> pd.DataFrame:
    """寫進結果表；同一組（模型, 窗口長度）重跑會覆蓋舊的那一列。baseline_dl.py 也用這個函式寫自己的表。"""
    path = path or OUT_DIR / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(["model", "win"]).index.isin(new.set_index(["model", "win"]).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    new = new.sort_values(["win", "model"]).reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def print_table(df: pd.DataFrame) -> None:
    show = pd.DataFrame({
        "模型": df.model, "窗口(s)": df.win,
        "macro-F1": [f"{m:.3f}±{s:.3f}" for m, s in zip(df.macro_f1_mean, df.macro_f1_std)],
        "前兆recall": [f"{m:.3f}±{s:.3f}" for m, s in zip(df.pre_recall_mean, df.pre_recall_std)],
        "前兆precision": df.pre_precision_pooled.round(3),
        "PR-AUC": df.pr_auc_pooled.round(3),
        "跌倒sens": df.sensitivity.round(3),
        "lead中位(ms)": (df.lead_median_s * 1000).round(0),
        "lead≥200ms": df.lead_ge_200ms.round(3),
        "誤報/小時": df.fa_per_hour.round(1),
        "跌倒前誤報": df.prefall_false_alarms,
    })
    print(show.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=float, nargs="+", default=[1.0], help="窗口長度（秒），需先跑過 make_windows.py")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--thr", type=float, default=THR, help="窗口判為前兆的機率門檻")
    ap.add_argument("--n-consec", type=int, default=N_CONSEC, help="連續幾個窗口超過門檻才發警報")
    args = ap.parse_args()

    rows = []
    for win in args.win:
        for name in args.models:
            print(f"[win {win}s] {name}")
            rows.append(run(win, name, args.thr, args.n_consec))
    df = save_results(rows)
    print(f"\n門檻 {args.thr}、連續 {args.n_consec} 個窗口才警報；macro-F1 和 recall 是 17 位受試者的平均 ± 標準差\n")
    print_table(df[df.set_index(["model", "win"]).index.isin([(r["model"], r["win"]) for r in rows])])
    print(f"\n完整結果 → {OUT_DIR / 'results.csv'}")
