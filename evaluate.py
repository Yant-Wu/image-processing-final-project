"""共用評估：窗口層次與試次層次的指標。baseline_ml.py、baseline_dl.py 和之後的前兆模型都用這支，數字才能互相比較。

功能：
    window_metrics(y, prob, thr)                     窗口層次：macro-F1、前兆的 precision / recall / F1、PR-AUC、ROC-AUC
    alarm_metrics(meta, trials, prob, thr, n_consec)  試次層次：把每個試次的窗口依時間排好，當成串流跑一次警報邏輯
        警報        連續 n_consec 個窗口的機率 ≥ thr 才「開啟」；中間有窗口被丟掉（valid 不足）就重新計數，
                    和即時系統一致：沒有預測的幀不能算進「連續」
        sensitivity 在「開始跌倒 ≤ t_end < 撞地」之間警報曾經開啟的跌倒試次比例。分母是全部跌倒試次，
                    一個窗口都沒有的試次（例如撞地太早）也算漏報
        lead time   撞地時間 − 上述區間內第一個警報開啟窗口的 t_end（秒）
        誤報        警報「從關到開」的次數：日常活動試次的全部，加上跌倒試次在開始跌倒之前的
        每小時誤報  日常活動的誤報次數 ÷ 日常活動中「有窗口的時間」。沒偵測到人、valid 不足而沒有窗口的時段
                    系統本來就不會判斷，不算進分母，否則誤報率會被低估

用法：
    from evaluate import window_metrics, alarm_metrics
    wm = window_metrics(meta.label, prob)
    am, per_trial = alarm_metrics(meta, trials, prob, thr=0.5, n_consec=3)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

FALL_IDS = {1, 2, 3, 4, 5}
THR = 0.5         # 窗口判為前兆的機率門檻
N_CONSEC = 3      # 連續幾個窗口超過門檻才發警報；20 fps 時 3 個窗口約 0.1 秒
LEAD_TARGET_S = 0.2


def window_metrics(y, prob, thr: float = THR) -> dict:
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, float)
    pred = (prob >= thr).astype(int)
    both = len(np.unique(y)) == 2
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "pre_precision": precision_score(y, pred, zero_division=0),
        "pre_recall": recall_score(y, pred, zero_division=0),
        "pre_f1": f1_score(y, pred, zero_division=0),
        "pr_auc": average_precision_score(y, prob) if both else np.nan,
        "roc_auc": roc_auc_score(y, prob) if both else np.nan,
    }


def _alarm_states(end_frame: np.ndarray, prob: np.ndarray, thr: float, n_consec: int):
    """一個試次（窗口已依 end_frame 排序）→ (警報是否開啟, 是否為「從關到開」, 與前一個窗口是否相鄰)。"""
    n = len(prob)
    on = np.zeros(n, bool)
    rising = np.zeros(n, bool)
    contig = np.zeros(n, bool)
    contig[1:] = np.diff(end_frame) == 1
    streak = 0
    for i in range(n):
        if prob[i] >= thr:
            streak = streak + 1 if contig[i] else 1   # 前一個窗口被丟掉 → 從 1 重新數
        else:
            streak = 0
        on[i] = streak >= n_consec
        rising[i] = on[i] and not (contig[i] and on[i - 1])
    return on, rising, contig


def _covered_seconds(t_end: np.ndarray, contig: np.ndarray) -> float:
    """有窗口的時間：相鄰窗口之間的時間差加總，每段連續區間再補一個典型幀間隔（該段第一個窗口本身佔的時間）。"""
    if len(t_end) == 0:
        return 0.0
    dt = np.diff(t_end)[contig[1:]]
    typical = float(np.median(dt)) if len(dt) else 0.05
    return float(dt.sum() + typical * (~contig).sum())


def alarm_metrics(meta: pd.DataFrame, trials: pd.DataFrame, prob, thr: float = THR,
                  n_consec: int = N_CONSEC) -> tuple[dict, pd.DataFrame]:
    """meta、trials 來自 make_windows.load_windows()；prob 與 meta 同順序。回傳 (彙總指標, 每個試次一列的明細)。"""
    prob = np.asarray(prob, float)
    idx_by_trial = meta.groupby("name", sort=False).indices
    rows = []
    for tr in trials.itertuples(index=False):
        idx = idx_by_trial.get(tr.name, np.array([], int))
        idx = idx[np.argsort(meta.end_frame.to_numpy()[idx], kind="stable")]
        ef = meta.end_frame.to_numpy()[idx]
        te = meta.t_end.to_numpy()[idx]
        on, rising, contig = _alarm_states(ef, prob[idx], thr, n_consec)
        row = {"name": tr.name, "subject": tr.subject, "activity": tr.activity, "n_win": len(idx),
               "detected": np.nan, "lead_s": np.nan, "false_alarms": 0, "covered_s": 0.0}
        if tr.activity in FALL_IDS:
            pre = te < tr.t_fall_start
            prec = (te >= tr.t_fall_start) & (te < tr.t_impact)
            hit = np.flatnonzero(prec & on)
            row["detected"] = bool(hit.size)
            if hit.size:
                row["lead_s"] = float(tr.t_impact - te[hit[0]])
            row["false_alarms"] = int(rising[pre].sum())
        else:
            row["false_alarms"] = int(rising.sum())
            row["covered_s"] = _covered_seconds(te, contig)
        rows.append(row)
    per = pd.DataFrame(rows)

    fall = per[per.activity.isin(FALL_IDS)]
    adl = per[~per.activity.isin(FALL_IDS)]
    det = fall.detected.astype(bool)
    lead = fall.lead_s[det]
    adl_h = adl.covered_s.sum() / 3600
    summary = {
        "n_fall": len(fall),
        "sensitivity": det.mean() if len(fall) else np.nan,
        "lead_median_s": lead.median() if len(lead) else np.nan,
        "lead_ge_200ms": (fall.lead_s >= LEAD_TARGET_S).mean() if len(fall) else np.nan,   # 佔全部跌倒試次的比例
        "adl_hours": adl_h,
        "adl_false_alarms": int(adl.false_alarms.sum()),
        "fa_per_hour": adl.false_alarms.sum() / adl_h if adl_h > 0 else np.nan,
        "prefall_false_alarms": int(fall.false_alarms.sum()),
    }
    return summary, per
