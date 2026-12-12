"""檢查官方「開始跌倒」標註的時間點：和骨架、腰帶 IMU 估出來的「動作開始」比，是偏早、偏晚，還是不一致。

功能：
    官方的 fall_start（第一個 tag == 活動編號的幀）是人工標的。LOSO 中有些警報比它還早，可能是標註偏晚，
    也可能是真的誤報。這支用兩個和模型無關的訊號，各估一個「動作開始」時間，再拿來對照：
    - 骨架：從撞地往回找，最後一段「靜止」（連續 STILL_S 秒）結束的時間。「靜止」= tilt_rate、hip_vy
      的絕對值都低於站立試次（活動 7）的第 STILL_PCT 百分位數。門檻來自站立資料，不看跌倒試次。
      找不到靜止段（例如影片一開始就在動）的試次不估。
    - 腰帶 IMU：從撞地往回找，最後一段「加速度大小在 1 ± IMU_TOL g 以內」（連續 STILL_S 秒）結束的時間，
      也就是失重或晃動開始的時間。IMU 只對身體加速有反應，通常比骨架晚。
    兩者都是「從撞地往回找」，所以不受官方標註影響。最後把巢狀 LOSO（tune_threshold.py）中比官方起點還早的
    警報，放到骨架動作開始的時間軸上：警報在動作開始之後 → 人已經在動，算標註偏晚；在之前 → 真的提早誤報。

用法：
    uv run check_labels.py                     # 需要先跑過 tune_threshold.py --model xgb
    uv run check_labels.py --sheets 6          # 另外輸出 6 個試次的預覽截圖（previews/*.mp4），人工確認

輸出：
    outputs/check_labels/onsets.csv            每個跌倒試次：官方起點、撞地、骨架 / IMU 動作開始、巢狀 LOSO 的警報時間
    outputs/check_labels/onset_hist.png        「動作開始 − 官方起點」的分布
    outputs/check_labels/sheet_{name}.jpg      預覽截圖（--sheets）：橘框 = 官方起點、綠框 = 骨架動作開始、紅框 = 警報
    終端機                                     摘要：中位數、偏早 / 偏晚的比例、各受試者的差異
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import FALL_IDS, load_all
from evaluate import AlarmScanner, _alarm_states
from features import FEATURE_NAMES, compute_features
from make_windows import load_windows
from preprocess import preprocess

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "check_labels"
STILL_S = 0.2       # 「靜止」至少要持續多久才算一段靜止
STILL_PCT = 99      # 靜止門檻：站立試次中該特徵絕對值的百分位數（95 太嚴，站著的小晃動也會算成在動）
IMU_TOL = 0.15      # 腰帶加速度大小在 1 ± 0.15 g 以內算靜止（站立時晃動約 ±0.05 g）
MOTION_FEATS = ("tilt_rate", "hip_vy")   # 跌倒的直接訊號：軀幹在倒、髖部在往下掉；頭部轉動不算


def still_thresholds(trials) -> dict:
    """站立試次（活動 7）中，每個動作特徵絕對值的第 STILL_PCT 百分位數。"""
    vals = {f: [] for f in MOTION_FEATS}
    for x in trials:
        if x.activity != 7:
            continue
        f, _ = compute_features(preprocess(x.skel, x.t), x.t)
        for name in MOTION_FEATS:
            v = np.abs(f[:, FEATURE_NAMES.index(name)])
            vals[name].append(v[np.isfinite(v)])
    return {k: float(np.percentile(np.concatenate(v), STILL_PCT)) for k, v in vals.items()}


def onset_before(t: np.ndarray, still: np.ndarray, end: int) -> float:
    """從 end 往回找：最後一段連續 STILL_S 秒都 still 的區間，回傳它結束後第一幀的時間；找不到回傳 NaN。"""
    i = end - 1
    while i >= 0:
        if still[i]:
            j = i
            while j - 1 >= 0 and still[j - 1]:
                j -= 1
            if t[i] - t[j] >= STILL_S:
                return float(t[min(i + 1, end)])
            i = j - 1
        else:
            i -= 1
    return float("nan")


def nested_alarms(meta: pd.DataFrame) -> dict:
    """巢狀 LOSO 的警報：每個跌倒試次第一次「從關到開」的時間（含官方起點之前的）。
    meta 必須是 load_windows 的完整 meta（不能先篩選），位置才和巢狀 LOSO 存的機率對得上。"""
    z = np.load(ROOT / "cache" / "nested" / "xgb_1.0s.npz")
    ch = pd.read_csv(ROOT / "outputs" / "tune_threshold" / "choices_xgb_1.0s.csv").set_index("subject")
    out = {}
    for name, idx in meta.groupby("name").indices.items():
        if int(meta.activity.iat[idx[0]]) not in FALL_IDS:
            continue
        idx = idx[np.argsort(meta.end_frame.to_numpy()[idx], kind="stable")]
        s = int(meta.subject.iat[idx[0]])
        _, rising, _ = _alarm_states(meta.end_frame.to_numpy()[idx], z["outer"][idx].astype(float),
                                     ch.loc[s, "thr"], int(ch.loc[s, "n_consec"]))
        te = meta.t_end.to_numpy()[idx]
        out[name] = float(te[rising][0]) if rising.any() else float("nan")
    return out


def contact_sheet(trial, marks: dict, path: Path, n: int = 8) -> None:
    """從預覽影片截 n 張圖，時間從最早的標記前 0.3 秒到撞地；接近某個標記的那張加上對應顏色的框。"""
    import cv2
    colors = {"fall_start": (0, 165, 255), "motion": (0, 200, 0), "alarm": (0, 0, 255), "impact": (128, 0, 128)}
    t = trial.t
    lo = min(v for v in marks.values() if np.isfinite(v)) - 0.3
    times = np.linspace(lo, marks["impact"], n)
    cap = cv2.VideoCapture(str(ROOT / "previews" / f"{trial.name}.mp4"))
    tiles = []
    for ts in times:
        k = int(np.clip(np.searchsorted(t, ts), 0, len(t) - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, im = cap.read()
        if not ok:
            continue
        for key, v in marks.items():
            if np.isfinite(v) and abs(t[k] - v) <= (times[1] - times[0]) / 2:
                cv2.rectangle(im, (1, 1), (im.shape[1] - 2, im.shape[0] - 2), colors[key], 4)
        cv2.putText(im, f"{t[k]:.2f}s", (5, im.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        tiles.append(im)
    if tiles:
        cv2.imwrite(str(path), np.hstack(tiles))


def main(n_sheets: int) -> None:
    trials = load_all()
    thr = still_thresholds(trials)
    print("靜止門檻（站立試次的第 {} 百分位數）：".format(STILL_PCT) + "、".join(f"{k} {v:.2f}" for k, v in thr.items()))
    meta = load_windows(1.0)["meta"]
    alarm = nested_alarms(meta)

    rows = []
    for x in trials:
        if not x.is_fall or x.fall_start is None or x.impact is None:
            continue
        f, _ = compute_features(preprocess(x.skel, x.t), x.t)
        still = np.ones(len(x.t), bool)
        for name in MOTION_FEATS:
            v = np.abs(f[:, FEATURE_NAMES.index(name)])
            still &= np.isfinite(v) & (v < thr[name])      # 缺值不算靜止：看不到人時不能說他沒在動
        imu_still = np.abs(x.belt_acc - 1.0) < IMU_TOL
        fs, imp = float(x.t[x.fall_start]), float(x.t[x.impact])
        rows.append({"name": x.name, "subject": x.subject, "activity": x.activity,
                     "t_fall_start": fs, "t_impact": imp,
                     "t_motion": onset_before(x.t, still, x.impact),
                     "t_imu": onset_before(x.t, imu_still, x.impact),
                     "t_alarm": alarm.get(x.name, np.nan)})
    df = pd.DataFrame(rows)
    df["motion_minus_official"] = df.t_motion - df.t_fall_start
    df["imu_minus_official"] = df.t_imu - df.t_fall_start
    df["alarm_minus_official"] = df.t_alarm - df.t_fall_start
    df["alarm_minus_motion"] = df.t_alarm - df.t_motion
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "onsets.csv", index=False)

    d = df.motion_minus_official.dropna()
    print(f"\n跌倒試次 {len(df)} 個；骨架找得到動作開始的 {len(d)} 個")
    print(f"骨架動作開始 − 官方起點：中位數 {d.median():+.2f} 秒（四分位 {d.quantile(.25):+.2f} ~ {d.quantile(.75):+.2f}）；"
          f"動作比官方晚（官方偏早）{(d > 0).mean():.0%}，比官方早超過 0.1 秒（官方偏晚）{(d < -0.1).mean():.0%}")
    di = df.imu_minus_official.dropna()
    print(f"IMU 動作開始 − 官方起點：中位數 {di.median():+.2f} 秒；IMU 動作開始 → 撞地中位數 "
          f"{(df.t_impact - df.t_imu).median():.2f} 秒")
    print(f"官方起點 → 撞地中位數 {(df.t_impact - df.t_fall_start).median():.2f} 秒；骨架動作開始 → 撞地中位數 "
          f"{(df.t_impact - df.t_motion).median():.2f} 秒")
    print("\n各受試者「骨架動作開始 − 官方起點」的中位數（秒）：")
    print(df.groupby("subject").motion_minus_official.median().round(2).to_frame().T.to_string(index=False))

    early = df[df.t_alarm < df.t_fall_start]
    print(f"\n巢狀 LOSO 中，第一次警報比官方起點早的跌倒試次：{len(early)} 個")
    if len(early):
        after = (early.alarm_minus_motion >= 0).sum()
        print(f"  其中警報在骨架動作開始之後（人已經在動，屬於標註問題）{after} 個，之前（真的提早）{len(early) - after} 個")
        print(early[["name", "t_fall_start", "t_motion", "t_alarm", "t_impact", "alarm_minus_motion"]]
              .round(2).to_string(index=False))

    # 標註的影響：把跌倒起點換成「官方起點和骨架動作開始取早的」，用同一組巢狀 LOSO 的機率和門檻重算。
    # 只用來說明標註問題有多大，正式成績仍然用官方標註
    z = np.load(ROOT / "cache" / "nested" / "xgb_1.0s.npz")
    ch = pd.read_csv(ROOT / "outputs" / "tune_threshold" / "choices_xgb_1.0s.csv")
    thr_by, nc_by = dict(zip(ch.subject, ch.thr)), dict(zip(ch.subject, ch.n_consec))
    tr_tab = load_windows(1.0)["trials"]
    fixed = tr_tab.copy()
    earliest = df.set_index("name")[["t_fall_start", "t_motion"]].min(axis=1)
    m = fixed.name.isin(earliest.index)
    fixed.loc[m, "t_fall_start"] = fixed.loc[m, "name"].map(earliest).to_numpy()
    for label, tab in [("官方標註", tr_tab), ("起點取早的", fixed)]:
        s = AlarmScanner(meta, tab).scan(z["outer"].astype(float), thr_by, nc_by)
        print(f"  {label}：sensitivity {s['sensitivity']:.3f}、lead 中位數 {s['lead_median_s'] * 1000:.0f} ms、"
              f"lead≥200ms {s['lead_ge_200ms']:.3f}、跌倒前警報 {s['prefall_false_alarms']} 次")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bins = np.arange(-1.5, 2.01, 0.1)
    ax.hist(d, bins=bins, alpha=0.7, label="skeleton motion onset")
    ax.hist(di, bins=bins, alpha=0.5, label="belt IMU onset")
    ax.axvline(0, color="orange", ls="--", label="official fall_start")
    ax.set_xlabel("onset − official fall_start (s)   (> 0: official label is earlier)")
    ax.set_ylabel("fall trials")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "onset_hist.png", dpi=110)
    plt.close(fig)

    if n_sheets:
        for old in OUT_DIR.glob("sheet_*.jpg"):    # 上一次跑的截圖，試次可能不一樣，先清掉
            old.unlink()
        by_name = {x.name: x for x in trials}
        pick = list(early.name[:n_sheets])
        rest = df[~df.name.isin(pick)].sample(n=max(0, n_sheets - len(pick)), random_state=0).name.tolist()
        for name in pick + rest:
            r = df.set_index("name").loc[name]
            contact_sheet(by_name[name], {"fall_start": r.t_fall_start, "motion": r.t_motion, "alarm": r.t_alarm,
                                          "impact": r.t_impact}, OUT_DIR / f"sheet_{name}.jpg")
        print(f"\n預覽截圖 → {OUT_DIR}/sheet_*.jpg（橘 = 官方起點、綠 = 骨架動作開始、紅 = 警報、紫 = 撞地）")
    print(f"結果 → {OUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", type=int, default=0, help="輸出幾個試次的預覽截圖（優先挑警報比官方起點早的）")
    args = ap.parse_args()
    main(args.sheets)
