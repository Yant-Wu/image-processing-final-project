"""雙輸出的第二個輸出：用長窗口辨識目前的活動（UP-Fall 的 11 類），以 LOSO 評估，並匯出給 detector.py。

功能：
    前兆模型（1 秒窗口）只回答「是不是正在跌倒」；這支用 WIN_S 秒的長窗口回答「現在在做什麼」。
    - 特徵：和前兆模型同一套 12 個逐幀特徵、同一套窗口統計量（X_stat），窗口由 make_windows.windows_for_trial 產生，
      所以和即時版 StreamingWindow 的結果相同。
    - 標籤：窗口結束那一幀的官方 tag（逐幀標籤），**不是試次的活動編號**。跌倒試次開始跌倒之前是站著（7），
      撞地之後是躺著（11），用試次編號會把這些都標成「跌倒」。tag 20（UP-Fall 沒有定義，只出現在向前跌倒的
      試次裡）不納入。
    - 窗口：所有「資料滿 MIN_SPAN_S 秒、窗口內 valid ≥ 80%」的幀都當結束點，跌倒試次撞地之後的也保留。
    - 模型：XGBoost 多類別，參數和前兆模型相同；類別不平衡用「只看訓練 fold」算的類別權重處理。
    - 評估：LOSO 共 17 輪。主要指標是 11 類的 macro-F1（提案目標 ≥ 0.85），另外報告把 5 種跌倒合併成一類的
      7 類 macro-F1；窗口長度事先固定為 WIN_S，其他長度只當敏感度分析。

用法：
    uv run activity.py                       # 建窗口（有快取就讀快取）、LOSO 評估
    uv run activity.py --win 1.0 3.0         # 敏感度分析：其他窗口長度
    uv run activity.py --export              # 用全部受試者訓練 → models/activity_xgb_{win}s/
    uv run activity.py --subjects 1 2 3      # 開發用：只用部分受試者（不存結果）

在程式裡：
    from activity import load_activity_windows, CLASSES, CLASS_NAMES
    d = load_activity_windows(2.0)   # X_stat (N, 72)、meta（name, subject, activity, end_frame, t_end, label）

輸出：
    cache/activity_windows_{win}s.npz              窗口與標籤
    cache/oof/activity_xgb_{win}s.npz              每個窗口的 LOSO 機率 (N, 11)
    outputs/activity/results.csv                   每個窗口長度一列：11 類與 7 類的 macro-F1、accuracy
    outputs/activity/per_class_{win}s.csv          每一類的 precision、recall、F1、窗口數
    outputs/activity/confusion_{win}s.csv / .png   混淆矩陣（列 = 真實，欄 = 預測，每列加總 = 1）
    models/activity_xgb_{win}s/                    config.json + model.ubj（--export）
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneGroupOut

from data_loader import ACTIVITY_NAMES, FALL_IDS, load_all
from make_windows import MIN_SPAN_S, MIN_VALID, SEQ_HZ, STATS, windows_for_trial
from features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
OUT_DIR = ROOT / "outputs" / "activity"
MODEL_DIR = ROOT / "models"
SEED = 0
WIN_S = 2.0                  # 事先固定：提案 P14 寫 1–2 秒；比前兆窗口長，才看得出走路、跳這類週期性動作
CLASSES = list(range(1, 12))  # 官方 tag 1–11
CLASS_NAMES = [ACTIVITY_NAMES[c] for c in CLASSES]
FALL_GROUP = 0               # 7 類版本裡「跌倒」的編號：1–5 合併


def cache_path(win: float) -> Path:
    return CACHE_DIR / f"activity_windows_{win}s.npz"


# ---------------------------------------------------------------- 窗口
def windows_one_trial(trial, win: float) -> dict:
    """一個試次的活動辨識窗口。把試次當成日常活動交給 windows_for_trial，跌倒試次撞地之後的窗口就不會被丟掉，
    窗口內容（X_stat）和前兆模型、StreamingWindow 用的是同一份程式。"""
    as_adl = dataclasses.replace(trial, activity=-1, fall_start=None, impact=None)
    w = windows_for_trial(as_adl, win, SEQ_HZ, MIN_VALID, MIN_SPAN_S)
    label = trial.tag[w["end_frame"]].astype(int)
    keep = np.isin(label, CLASSES)          # 丟掉 tag 20 和對不到標籤的幀
    return {"X_stat": w["X_stat"][keep].astype(np.float32),
            "name": np.full(keep.sum(), trial.name), "subject": np.full(keep.sum(), trial.subject),
            "activity": np.full(keep.sum(), trial.activity), "end_frame": w["end_frame"][keep],
            "t_end": w["t_end"][keep], "label": label[keep]}


def build(win: float, subjects=None) -> dict:
    parts = []
    for x in load_all(subjects=subjects):
        if x.is_fall and (x.fall_start is None or x.impact is None):
            continue
        parts.append(windows_one_trial(x, win))
        print(f"\r  建窗口：{x.name}", end="", flush=True)
    print()
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def load_activity_windows(win: float = WIN_S, rebuild: bool = False) -> dict:
    p = cache_path(win)
    if rebuild or not p.exists():
        d = build(win)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, **{k: (v.astype(str) if k == "name" else v) for k, v in d.items()})
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    meta = pd.DataFrame({k: d[k] for k in ("name", "subject", "activity", "end_frame", "t_end", "label")})
    return {"X_stat": d["X_stat"], "meta": meta}


# ---------------------------------------------------------------- 模型
def make_model():
    from xgboost import XGBClassifier   # Mac 需要 OpenMP：brew install libomp
    # 參數和前兆模型（baseline_ml.make_model）相同，不另外調，避免用測試結果挑超參數
    return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         objective="multi:softprob", tree_method="hist", n_jobs=-1, random_state=SEED)


def class_weights(y: np.ndarray) -> np.ndarray:
    """每個窗口的權重 = N ÷ (類別數 × 該類窗口數)，只用傳進來的（訓練）標籤計算。"""
    cnt = np.bincount(y, minlength=len(CLASSES)).astype(float)
    w = len(y) / (len(CLASSES) * np.maximum(cnt, 1))
    return w[y]


def to_index(label: np.ndarray) -> np.ndarray:
    return np.searchsorted(CLASSES, label)


def loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """回傳 (N, 11) 的 out-of-fold 機率。y 是 0..10 的類別索引。"""
    prob = np.full((len(y), len(CLASSES)), np.nan, np.float32)
    t0 = time.time()
    subs = np.unique(groups)
    for k, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, groups), 1):
        assert len(np.unique(y[tr])) == len(CLASSES), "訓練 fold 缺了某一類"
        m = make_model()
        m.fit(X[tr], y[tr], sample_weight=class_weights(y[tr]))
        prob[te] = m.predict_proba(X[te])
        print(f"\r  fold {k}/{len(subs)}（受試者 {groups[te][0]}），已 {time.time() - t0:.0f} 秒", end="", flush=True)
    print()
    return prob


# ---------------------------------------------------------------- 評估
def group7(idx: np.ndarray) -> np.ndarray:
    """11 類索引 → 7 類：5 種跌倒合併成 FALL_GROUP，其餘 6 種日常活動依序是 1..6。"""
    lab = np.asarray(CLASSES)[idx]
    return np.where(np.isin(lab, list(FALL_IDS)), FALL_GROUP, lab - 5)


GROUP7_NAMES = ["falling"] + [ACTIVITY_NAMES[c] for c in range(6, 12)]


def evaluate(meta: pd.DataFrame, y: np.ndarray, prob: np.ndarray, win: float) -> dict:
    pred = prob.argmax(1)
    per_subj = [f1_score(y[i], pred[i], average="macro", labels=np.unique(y[i]), zero_division=0)
                for _, i in meta.groupby("subject").indices.items()]
    y7, p7 = group7(y), group7(pred)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0)
    per_class = pd.DataFrame({"tag": CLASSES, "name": CLASS_NAMES, "precision": p, "recall": r, "f1": f, "n": n})
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)), normalize="true")
    return {
        "summary": {
            "win": win, "n_windows": len(y),
            "macro_f1_11": f1_score(y, pred, average="macro"),
            "macro_f1_11_subject_mean": float(np.mean(per_subj)), "macro_f1_11_subject_std": float(np.std(per_subj)),
            "accuracy_11": accuracy_score(y, pred),
            "macro_f1_7": f1_score(y7, p7, average="macro"),
            "accuracy_7": accuracy_score(y7, p7),
        },
        "per_class": per_class,
        "confusion": pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES),
    }


def plot_confusion(cm: pd.DataFrame, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cm)), cm.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(cm)), cm.index, fontsize=8)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = cm.iat[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (per-frame tag)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_results(row: dict, path: Path) -> pd.DataFrame:
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old.win != row["win"]], new], ignore_index=True)
    new = new.sort_values("win").reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


# ---------------------------------------------------------------- 匯出
def export(win: float, out: Path | None = None) -> Path:
    """用全部受試者訓練，打包成 detector.py 讀得懂的資料夾。"""
    from export_model import _git_info, _sha256
    d = load_activity_windows(win)
    y = to_index(d["meta"].label.to_numpy())
    m = make_model()
    m.fit(d["X_stat"], y, sample_weight=class_weights(y))
    out = out or MODEL_DIR / f"activity_xgb_{win}s"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.ubj"
    m.save_model(path)
    res = OUT_DIR / "results.csv"
    loso = pd.read_csv(res).set_index("win").loc[win].to_dict() if res.exists() else {}
    conf = {
        "task": "activity", "model": "xgb", "input": "stat",
        "win": win, "hz": SEQ_HZ, "min_valid": MIN_VALID, "min_span": min(MIN_SPAN_S, win),
        "feature_names": FEATURE_NAMES, "stat_names": [f"{f}__{s}" for f in FEATURE_NAMES for s in STATS],
        "classes": CLASSES, "class_names": CLASS_NAMES,
        "trained_on": {"subjects": sorted(int(s) for s in d["meta"].subject.unique()), "n_windows": int(len(y)),
                       "date": datetime.now().isoformat(timespec="seconds"), "git": _git_info()},
        "loso": {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in loso.items()},
        "files": {path.name: _sha256(path)},
    }
    (out / "config.json").write_text(json.dumps(conf, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=float, nargs="+", default=[WIN_S], help="窗口長度（秒）；正式結果用預設值")
    ap.add_argument("--export", action="store_true", help="用全部受試者訓練並匯出到 models/")
    ap.add_argument("--rebuild", action="store_true", help="重建窗口快取（改了前處理或特徵之後）")
    ap.add_argument("--subjects", type=int, nargs="+", help="開發用：只用這些受試者，不存結果")
    args = ap.parse_args()

    if args.export:
        for win in args.win:
            o = export(win)
            print(f"→ {o}")
        raise SystemExit

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for win in args.win:
        print(f"[win {win}s]")
        if args.subjects:
            raw = build(win, subjects=args.subjects)
            d = {"X_stat": raw["X_stat"], "meta": pd.DataFrame({k: raw[k] for k in
                 ("name", "subject", "activity", "end_frame", "t_end", "label")})}
        else:
            d = load_activity_windows(win, args.rebuild)
        meta = d["meta"]
        y = to_index(meta.label.to_numpy())
        prob = loso(d["X_stat"], y, meta.subject.to_numpy())
        ev = evaluate(meta, y, prob, win)
        s = ev["summary"]
        print(f"  11 類 macro-F1 {s['macro_f1_11']:.3f}（受試者平均 {s['macro_f1_11_subject_mean']:.3f} ± "
              f"{s['macro_f1_11_subject_std']:.3f}），accuracy {s['accuracy_11']:.3f}；"
              f"7 類 macro-F1 {s['macro_f1_7']:.3f}，accuracy {s['accuracy_7']:.3f}")
        print(ev["per_class"].round(3).to_string(index=False))
        if args.subjects:
            continue
        (CACHE_DIR / "oof").mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_DIR / "oof" / f"activity_xgb_{win}s.npz", prob=prob, fold=meta.subject.to_numpy())
        save_results(s, OUT_DIR / "results.csv")
        ev["per_class"].to_csv(OUT_DIR / f"per_class_{win}s.csv", index=False)
        ev["confusion"].to_csv(OUT_DIR / f"confusion_{win}s.csv")
        plot_confusion(ev["confusion"], OUT_DIR / f"confusion_{win}s.png",
                       f"Activity recognition, LOSO, win {win}s (rows sum to 1)")
        print(f"  結果 → {OUT_DIR}")
