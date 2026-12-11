"""消融實驗：拿掉前處理的某一步、或只用部分特徵，看前兆偵測（XGBoost、win 1.0、LOSO）變差多少。

功能：
    變體事先固定（VARIANTS），不看結果增減：
    - 前處理（要重建窗口，monkeypatch make_windows 裡的 preprocess，不改原本的程式）：
        no_smoothing   拿掉 EMA 平滑（時間常數設成幾乎 0）
        no_cleaning    拿掉清洗：不依信心度丟點、不判斷跳點、缺值不沿用前一個值
        no_scale_norm  拿掉尺度正規化：長度改用畫面高度當單位，不除以軀幹長（髖中心當原點不變）
    - 特徵（直接挑 X_stat 的欄位，不用重建）：
        no_hip_vx      拿掉 hip_vx_abs（XGBoost 最重要的特徵，檢驗模型對鏡頭角度的依賴）
        posture_only   只用姿勢特徵：tilt、torso_ratio、head_h、bbox_aspect、knee_min、knee_max、hip_ankle_dy
        motion_only    只用速度特徵：tilt_rate、hip_vy、hip_ay、hip_vx_abs、head_vy
    每個變體都用和 baseline 相同的 XGBoost 參數做 LOSO，報告：
    - PR-AUC、前兆 / 正常 macro-F1（門檻 0.5），和門檻無關或固定門檻，可以直接比。
    - 固定門檻 0.5、連續 3 個窗口的 sensitivity、lead、每小時誤報（同步驟 7）。
    - 交付規則：用 tune_threshold.py 的規則在「這個變體自己的」17 人 LOSO 機率上挑門檻後的成績。
      門檻是在測試機率上挑的，數字偏樂觀；只用來比較變體之間的差異，不能當成正式成績。

用法：
    uv run ablation.py                         # 全部變體（前處理變體第一次要重建窗口，各約 2 分鐘）
    uv run ablation.py --variants full no_hip_vx

輸出：
    cache/ablation/{variant}_1.0s.npz          前處理變體的窗口
    outputs/ablation/results.csv               每個變體一列
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import make_windows as mw
from baseline_ml import loso
from data_loader import load_all
from evaluate import AlarmScanner, alarm_metrics, window_metrics
from preprocess import Config, StreamingPreprocessor, preprocess
from tune_threshold import choose

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache" / "ablation"
OUT_DIR = ROOT / "outputs" / "ablation"
WIN = 1.0
POSTURE = ("tilt", "torso_ratio", "head_h", "bbox_aspect", "knee_min", "knee_max", "hip_ankle_dy")
MOTION = ("tilt_rate", "hip_vy", "hip_ay", "hip_vx_abs", "head_vy")
VARIANTS = ("full", "no_smoothing", "no_cleaning", "no_scale_norm", "no_hip_vx", "posture_only", "motion_only")
PREP_VARIANTS = {
    "no_smoothing": Config(ema_tau_s=1e-9),                                   # a = 1 − exp(−dt/τ) = 1：不平滑
    "no_cleaning": Config(vis_thr=0.0, jump_speed=np.inf, max_hold_s=0.0),    # 不丟點、不擋跳點、不沿用
    "no_scale_norm": None,                                                     # 用下面的 _FixedScale
}
FIXED_SCALE = 1.0   # 長度直接用「畫面高度」當單位；樹模型對常數倍率不敏感，取 1 就好


class _FixedScale(StreamingPreprocessor):
    """照常清洗、平滑、以髖中心為原點，但輸出改成畫面高度單位：等於拿掉「除以軀幹長」這一步。"""

    def step(self, lm: np.ndarray, t: float) -> dict:
        out = super().step(lm, t)
        s = out["scale"]
        if np.isfinite(s):
            out = {**out, "pose": out["pose"] * s / FIXED_SCALE, "com": out["com"] * s / FIXED_SCALE,
                   "torso_ratio": out["torso_ratio"] * s / FIXED_SCALE, "scale": FIXED_SCALE}
        return out


def _prep_fn(variant: str):
    if variant == "no_scale_norm":
        def f(skel, t):
            sp = _FixedScale()
            outs = [sp.step(skel[i], t[i]) for i in range(len(t))]
            return {k: np.array([o[k] for o in outs]) for k in outs[0]}
        return f
    cfg = PREP_VARIANTS[variant]
    return lambda skel, t: preprocess(skel, t, cfg)


def windows(variant: str) -> dict:
    """回傳 load_windows 格式的 dict。前處理變體重建（有快取就讀），其他沿用 cache/windows_1.0s.npz。"""
    if variant not in PREP_VARIANTS:
        return mw.load_windows(WIN)
    path = CACHE_DIR / f"{variant}_{WIN}s.npz"
    if not path.exists():
        orig = mw.preprocess
        mw.preprocess = _prep_fn(variant)   # windows_for_trial 用的是 make_windows 模組裡的 preprocess
        try:
            data, trials = mw.build(WIN)
        finally:
            mw.preprocess = orig
        mw.save(data, trials, WIN, mw.SEQ_HZ, mw.MIN_VALID, mw.MIN_SPAN_S, path)
    return mw.load_windows(WIN, path)


def columns(variant: str, stat_names: list[str]) -> np.ndarray:
    feat = np.array([n.split("__")[0] for n in stat_names])
    if variant == "no_hip_vx":
        return np.flatnonzero(feat != "hip_vx_abs")
    if variant == "posture_only":
        return np.flatnonzero(np.isin(feat, POSTURE))
    if variant == "motion_only":
        return np.flatnonzero(np.isin(feat, MOTION))
    return np.arange(len(stat_names))


def run(variant: str) -> dict:
    t0 = time.time()
    d = windows(variant)
    meta, trials = d["meta"], d["trials"]
    cols = columns(variant, d["stat_names"])
    y, g = meta.label.to_numpy(), meta.subject.to_numpy()
    prob, _ = loso(d["X_stat"][:, cols], y, g, "xgb")
    wm = window_metrics(y, prob, 0.5)
    am, _ = alarm_metrics(meta, trials, prob, 0.5, 3)
    sc = AlarmScanner(meta, trials)
    thr, nc, dep = choose(sc, prob, np.unique(g))
    return {"variant": variant, "n_feat": len(cols), "n_windows": len(y), "n_pos": int(y.sum()),
            "pr_auc": wm["pr_auc"], "macro_f1": wm["macro_f1"],
            "sens_05": am["sensitivity"], "lead_med_ms_05": am["lead_median_s"] * 1000,
            "fa_h_05": am["fa_per_hour"],
            "deploy_thr": thr, "deploy_nc": nc, "sens_dep": dep["sensitivity"],
            "lead_med_ms_dep": dep["lead_median_s"] * 1000, "lead200_dep": dep["lead_ge_200ms"],
            "fa_h_dep": dep["fa_per_hour"], "sec": time.time() - t0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in args.variants:
        print(f"[{v}]")
        rows.append(run(v))
        print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in rows[-1].items()}, flush=True)
    new = pd.DataFrame(rows)
    path = OUT_DIR / "results.csv"
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old.variant.isin(new.variant)], new], ignore_index=True)
    new["order"] = new.variant.map({v: i for i, v in enumerate(VARIANTS)})
    new = new.sort_values("order").drop(columns="order").reset_index(drop=True)
    new.to_csv(path, index=False)
    show = pd.DataFrame({
        "變體": new.variant, "特徵數": new.n_feat, "PR-AUC": new.pr_auc.round(3), "macro-F1": new.macro_f1.round(3),
        "sens(0.5/3)": new.sens_05.round(3), "誤報/h(0.5/3)": new.fa_h_05.round(1),
        "sens(交付規則)": new.sens_dep.round(3), "lead中位(交付)": new.lead_med_ms_dep.round(0),
        "誤報/h(交付,偏樂觀)": new.fa_h_dep.round(1),
    })
    print("\n" + show.to_string(index=False))
    print(f"\n結果 → {path}")
