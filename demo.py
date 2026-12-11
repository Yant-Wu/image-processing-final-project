"""離線 demo 影片：在 UP-Fall 預覽影片上疊加骨架、前兆機率曲線、警報和目前的活動，給報告和簡報用。

功能：
    - 用 FallDetector 逐幀跑（和即時系統同一條路徑），輸入是 skeletons/ 裡的原始骨架，時間是真實時間戳。
    - 預設「排除這位受試者」重新訓練前兆模型和活動辨識模型（參數同匯出的模型，門檻沿用模型資料夾的
      config.json），所以畫面上的結果是模型沒看過這個人時的表現，不是在訓練資料上表演。
      加 --no-holdout 則直接用 models/ 裡交付的模型（受試者在訓練資料裡，只適合看介面）。
    - 畫面：上方是放大兩倍的預覽影片和骨架；警報時加紅框和「FALL ALERT」；左上角是目前活動；
      下方是最近 3 秒的前兆機率曲線和門檻線。

用法：
    uv run demo.py                                   # 預設 S2A1T1C1（向前跌倒）、S2A9T1C1（撿東西）
    uv run demo.py --name S9A2T2C1 S13A9T1C1
    uv run demo.py --name S2A1T1C1 --no-holdout

輸出：
    outputs/demo/{name}.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from data_loader import ACTIVITY_NAMES, load_all
from detector import DEFAULT_ACTIVITY, FallDetector

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "demo"
BUNDLE = ROOT / "models" / "fall_xgb_1.0s"
SCALE = 2                 # 預覽影片 320×240 放大成 640×480
PLOT_H, PLOT_S = 130, 3.0  # 下方曲線區的高度（像素）與時間長度（秒）
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
# BGR；警報用紅、曲線用藍，文字白色
RED, BLUE, WHITE, GRAY = (61, 60, 220), (224, 125, 37), (255, 255, 255), (150, 150, 150)


def holdout_models(subject: int):
    """排除 subject，用和匯出時相同的設定重新訓練前兆模型與活動辨識模型。"""
    from activity import class_weights, load_activity_windows, make_model as make_act, to_index
    from baseline_ml import make_model
    from make_windows import load_windows
    d = load_windows(1.0)
    keep = (d["meta"].subject != subject).to_numpy()
    y = d["meta"].label.to_numpy()[keep]
    fall = make_model("xgb", y)
    fall.fit(d["X_stat"][keep], y)
    da = load_activity_windows()
    keep = (da["meta"].subject != subject).to_numpy()
    ya = to_index(da["meta"].label.to_numpy()[keep])
    act = make_act()
    act.fit(da["X_stat"][keep], ya, sample_weight=class_weights(ya))
    return fall, act


def draw_plot(hist_t: list, hist_p: list, t_now: float, thr: float, w: int) -> np.ndarray:
    img = np.full((PLOT_H, w, 3), 25, np.uint8)
    def xy(t, p):
        return int((t - (t_now - PLOT_S)) / PLOT_S * (w - 1)), int((1 - p) * (PLOT_H - 20)) + 10
    y_thr = xy(t_now, thr)[1]
    cv2.line(img, (0, y_thr), (w, y_thr), RED, 1)
    cv2.putText(img, f"threshold {thr}", (5, y_thr + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, RED, 1)   # 門檻接近 1，字放線下面
    pts = [xy(t, p) for t, p in zip(hist_t, hist_p) if t >= t_now - PLOT_S and np.isfinite(p)]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, BLUE, 2)
    cv2.putText(img, "pre-impact probability (last 3 s)", (5, PLOT_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GRAY, 1)
    return img


def render(trial, det: FallDetector, out: Path) -> None:
    cap = cv2.VideoCapture(str(ROOT / "previews" / f"{trial.name}.mp4"))
    fps = 1.0 / float(np.median(np.diff(trial.t)))
    w, h = 320 * SCALE, 240 * SCALE
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h + PLOT_H))
    hist_t, hist_p = [], []
    first_alarm = None
    for i in range(len(trial.t)):
        ok, frame = cap.read()
        if not ok:
            break
        prob, alarm = det.step(trial.skel[i], trial.t[i])
        hist_t.append(trial.t[i])
        hist_p.append(prob)
        if alarm and first_alarm is None:
            first_alarm = i
        img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        lm = trial.skel[i]
        if np.isfinite(lm[0, 0]):
            pts = {j: (int(lm[j, 0] * w), int(lm[j, 1] * h)) for j in range(33)}
            for a, b in BONES:
                cv2.line(img, pts[a], pts[b], (0, 255, 255), 2)
        if alarm:
            cv2.rectangle(img, (2, 2), (w - 3, h - 3), RED, 6)
            cv2.putText(img, "FALL ALERT", (w // 2 - 95, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, RED, 3)
        act = det.activity or "..."
        p_txt = "--" if not np.isfinite(prob) else f"{prob:.3f}"
        box = img[h - 62:h - 4, 4:330]
        img[h - 62:h - 4, 4:330] = (box * 0.35).astype(np.uint8)   # 半透明黑底，字在亮背景上也看得清楚
        cv2.putText(img, f"activity: {act}", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        cv2.putText(img, f"t={trial.t[i]:.2f}s  p={p_txt}", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        if trial.is_fall and i >= trial.impact:
            cv2.putText(img, "impact", (w - 110, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 2)
        vw.write(np.vstack([img, draw_plot(hist_t, hist_p, trial.t[i], det.thr, w)]))
    vw.release()
    msg = "沒有警報" if first_alarm is None else f"第一次警報第 {first_alarm} 幀（{trial.t[first_alarm]:.2f} 秒）"
    if trial.is_fall and first_alarm is not None:
        msg += f"，lead {trial.t[trial.impact] - trial.t[first_alarm]:.2f} 秒"
    print(f"  {trial.name}（{ACTIVITY_NAMES[trial.activity]}）：{msg} → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", nargs="+", default=["S2A1T1C1", "S2A9T1C1"])
    ap.add_argument("--no-holdout", action="store_true", help="直接用 models/ 裡交付的模型")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subjects = sorted({int(n[1:n.index("A")]) for n in args.name})
    trials = {x.name: x for x in load_all(subjects=subjects)}
    cache = {}
    for name in args.name:
        x = trials[name]
        det = FallDetector(BUNDLE, frame_size=(640, 480), activity=ROOT / "models" / DEFAULT_ACTIVITY)
        if not args.no_holdout:
            if x.subject not in cache:
                print(f"排除受試者 {x.subject} 重新訓練前兆和活動辨識模型…")
                cache[x.subject] = holdout_models(x.subject)
            det.model.m, det.act.m = cache[x.subject]
        render(x, det, OUT_DIR / f"{name}.mp4")
