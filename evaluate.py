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
    AlarmScanner(meta, trials).scan(prob, thr, n_consec, subjects)
                    和 alarm_metrics 相同的彙總，但向量化，給 tune_threshold.py 掃大量 (thr, n_consec) 組合用。
                    thr、n_consec 可以是 {受試者: 值}，巢狀 LOSO 中每位受試者套用自己那一輪挑到的設定

用法：
    from evaluate import window_metrics, alarm_metrics
    wm = window_metrics(meta.label, prob)
    am, per_trial = alarm_metrics(meta, trials, prob, thr=0.5, n_consec=3)
    sc = AlarmScanner(meta, trials); am = sc.scan(prob, 0.9, 3)          # 和 am 相同（另含撿東西的誤報數）
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

FALL_IDS = {1, 2, 3, 4, 5}
PICKUP_ID = 9     # 撿東西：誤報的主要來源，另外計數
THR = 0.5        # 窗口判為前兆的機率門檻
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


class AlarmScanner:
    """和 alarm_metrics() 相同的警報邏輯，但向量化：巢狀 LOSO 要對每一輪掃上百組 (thr, n_consec)，逐試次跑太慢。

    建構時把窗口依（試次, end_frame）排好，先算好和門檻無關的量（相鄰關係、日常活動有窗口的時間）。
    scan() 回傳和 alarm_metrics() 彙總相同的 dict，另加 pickup_false_alarms（撿東西的誤報數）。
    兩者是否完全一致，由 tune_threshold.py --check 核對。
    """

    def __init__(self, meta: pd.DataFrame, trials: pd.DataFrame):
        name = meta.name.to_numpy().astype(str)
        ef = meta.end_frame.to_numpy()
        self.order = np.lexsort((ef, name))          # 和 alarm_metrics 一樣：每個試次內依 end_frame 排序
        name, ef = name[self.order], ef[self.order]
        self.t_end = meta.t_end.to_numpy()[self.order]
        self.subject = meta.subject.to_numpy()[self.order]
        same_trial = np.r_[False, name[1:] == name[:-1]]
        self.contig = same_trial & np.r_[False, np.diff(ef) == 1]
        self.tid, names = pd.factorize(name)
        tr = trials.set_index("name").loc[names]
        self.t_act = tr.activity.to_numpy()
        self.t_subj = tr.subject.to_numpy()
        self.t_fs = tr.t_fall_start.to_numpy(float)
        self.t_imp = tr.t_impact.to_numpy(float)
        self.t_fall = np.isin(self.t_act, list(FALL_IDS))
        # 分母用試次表：一個窗口都沒有的跌倒試次也算漏報（同 alarm_metrics）
        self.fall_subjects = trials.subject[trials.activity.isin(FALL_IDS)].to_numpy()
        bounds = np.flatnonzero(np.r_[True, ~same_trial[1:], True])
        self.covered = np.zeros(len(names))
        for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if not self.t_fall[k]:
                self.covered[k] = _covered_seconds(self.t_end[a:b], self.contig[a:b])

    def _per_window(self, v) -> np.ndarray | float:
        """單一值照用；{受試者: 值} 展開成每個窗口一個值（沒列到的受試者是 NaN，比較結果一律 False）。"""
        if isinstance(v, dict):
            return pd.Series(self.subject).map(v).to_numpy(float)
        return v

    def scan(self, prob, thr, n_consec, subjects=None) -> dict:
        p = np.asarray(prob, float)[self.order]
        subs = np.unique(self.subject) if subjects is None else np.asarray(list(subjects))
        thr_w, nc_w = self._per_window(thr), self._per_window(n_consec)

        # 連續計數：一段「相鄰且都超過門檻」的窗口，從這段的起點開始數；中間斷掉（不相鄰或低於門檻）就重來
        above = np.isin(self.subject, subs) & (p >= thr_w)
        start = above & ~(self.contig & np.r_[False, above[:-1]])
        idx = np.arange(len(p))
        streak = np.where(above, idx - np.maximum.accumulate(np.where(start, idx, -1)) + 1, 0)
        on = streak >= nc_w
        rising = on & ~(self.contig & np.r_[False, on[:-1]])

        is_fall = self.t_fall[self.tid]
        fs, imp = self.t_fs[self.tid], self.t_imp[self.tid]
        hit = on & is_fall & (self.t_end >= fs) & (self.t_end < imp)
        first = np.full(len(self.t_act), np.inf)
        np.minimum.at(first, self.tid[hit], self.t_end[hit])
        n_fa = np.bincount(self.tid[rising & (~is_fall | (self.t_end < fs))], minlength=len(self.t_act))

        sel = np.isin(self.t_subj, subs)
        fall_k, adl_k = sel & self.t_fall, sel & ~self.t_fall
        n_fall = int(np.isin(self.fall_subjects, subs).sum())
        lead = (self.t_imp - first)[fall_k]
        det = np.isfinite(lead)
        adl_h = self.covered[adl_k].sum() / 3600
        adl_fa = int(n_fa[adl_k].sum())
        return {
            "n_fall": n_fall,
            "sensitivity": det.sum() / n_fall if n_fall else np.nan,
            "lead_median_s": float(np.median(lead[det])) if det.any() else np.nan,
            "lead_ge_200ms": (lead[det] >= LEAD_TARGET_S).sum() / n_fall if n_fall else np.nan,
            "adl_hours": adl_h,
            "adl_false_alarms": adl_fa,
            "fa_per_hour": adl_fa / adl_h if adl_h > 0 else np.nan,
            "prefall_false_alarms": int(n_fa[fall_k].sum()),
            "pickup_false_alarms": int(n_fa[adl_k & (self.t_act == PICKUP_ID)].sum()),
        }
