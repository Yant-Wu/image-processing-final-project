"""任務 4：從前處理結果算出逐幀特徵（離線訓練和即時系統共用同一份程式）。

功能：
    輸入 preprocess() 的輸出，每一幀算出 F 個特徵（見下方 FEATURES）。
    所有特徵都是因果的：第 i 幀只用到第 0..i 幀。微分一律是「目前幀 − 約 LAG_S 秒前的幀」再除以實際時間差，
    不用中央差分或 np.gradient（它們會用到下一幀，lead time 會被高估）。
    缺值不補：valid 為 False、關節是 NaN、微分的參考幀還不存在時，該特徵輸出 NaN，補值交給後面的步驟。

用法：
    uv run features.py                         # 畫 S1A1T1C1、S1A6T1C1 的特徵圖，並對所有已萃取的試次驗證逐幀版 = 離線版
    uv run features.py --name S1A3T1C1 --subjects 1

在程式裡：
    from features import compute_features, StreamingFeatures, FEATURE_NAMES
    feats, names = compute_features(prep_out, t)       # 離線：(T, F) float64、list[str]
    sf = StreamingFeatures(); f = sf.step(prep_frame, t)  # 即時：prep_frame 是 StreamingPreprocessor.step() 的輸出，f 是 (F,)

輸出：
    outputs/{name}_features.png   每個特徵的時間序列，標出 fall_start（橘）與 impact（紅），灰底是 valid = False 的幀
    終端機                         逐幀版與離線版是否完全相同、跌倒前後各特徵的變化
"""
from __future__ import annotations

import argparse
import math
import warnings
from collections import deque
from pathlib import Path

import numpy as np

NOSE, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 23, 24, 25, 26, 27, 28
LAG_S = 0.1      # 微分的參考幀：最近一個「至少 LAG_S 秒前」的幀。20 fps 時約 2 幀，比相鄰幀相減穩定
MAX_DT_S = 0.3   # 參考幀若超過這麼久（時間戳有洞，資料裡最長 0.8 秒）就輸出 NaN，不把長時間的平均當成瞬時速度

# (名稱, 單位, 意義)。座標都是 preprocess 的單位：x、y 同尺度，y 向下，長度以「軀幹長」為單位
FEATURES = [
    ("tilt",         "deg",       "軀幹與垂直方向的夾角；0 = 直立、90 = 水平。往任何方向倒都會變大"),
    ("tilt_rate",    "deg/s",     "傾角變化率；正值 = 正在倒下。跌倒開始後最早出現的訊號之一"),
    ("hip_vy",       "torso/s",   "髖中心垂直速度（畫面位移 ÷ 目前軀幹長，見 step()）；y 向下，所以正值 = 往下掉"),
    ("hip_ay",       "torso/s^2", "髖中心垂直加速度（hip_vy 再微分一次）；正值 = 往下加速，失去支撐時會出現"),
    ("hip_vx_abs",   "torso/s",   "髖中心水平速度的絕對值（算法同 hip_vy）。取絕對值是因為往畫面左或右倒取決於人面向哪邊，符號沒有意義"),
    ("torso_ratio",  "ratio",     "當下軀幹長 ÷ 直立時的軀幹長；往鏡頭方向倒時軀幹在畫面上變短，這個值會變小"),
    ("head_h",       "torso",     "鼻子相對髖中心的高度（-pose[鼻].y）；站立約 1.3，倒地後接近 0 或負值"),
    ("head_vy",      "torso/s",   "鼻子在畫面上的垂直速度（算法同 hip_vy）；正值 = 往下。向前倒時頭比髖掉得快"),
    ("bbox_aspect",  "ratio",     "所有有值關節的外框寬 ÷ 高；站立是瘦高（< 1），倒地後變矮寬（> 1）"),
    ("knee_min",     "deg",       "兩膝中比較彎的那一膝的角度（髖-膝-踝夾角，180 = 打直）；跪姿、跌坐時會變小"),
    ("knee_max",     "deg",       "兩膝中比較直的那一膝的角度。不分左右是因為左右哪隻靠近鏡頭取決於人的朝向；只看到一膝時兩者相同"),
    ("hip_ankle_dy", "torso",     "腳踝在髖中心下方多遠（有值的腳踝取平均）；站立約 1.2，坐、躺時接近 0"),
]
FEATURE_NAMES = [n for n, _, _ in FEATURES]


class _LagDiff:
    """因果微分：(目前值 − 最近一個至少 lag 秒前的值) ÷ 兩者的實際時間差。

    只保留還可能被用到的歷史：時間戳只會往後走，所以比參考幀更舊的值之後永遠用不到，直接丟掉。"""

    def __init__(self, lag_s: float, max_dt_s: float):
        self.lag_s, self.max_dt_s = lag_s, max_dt_s
        self.hist: deque = deque()   # (t, 值)

    def step(self, t: float, x: np.ndarray) -> np.ndarray:
        h = self.hist
        while len(h) >= 2 and h[1][0] <= t - self.lag_s:
            h.popleft()
        out = np.full(x.shape, np.nan)
        if h and h[0][0] <= t - self.lag_s and t - h[0][0] <= self.max_dt_s:
            t_ref, x_ref = h[0]
            out = (x - x_ref) / (t - t_ref)   # 時間差 ≥ lag_s > 0，不會除以 0；任一邊是 NaN 就得到 NaN
        h.append((t, x.copy()))
        return out


def _knee_angle(pose: np.ndarray, hip: int, knee: int, ankle: int) -> float:
    """髖-膝-踝在影像平面上的夾角（度）。只用 x、y，因為 MediaPipe 的 z 不可靠。"""
    a = pose[hip, :2] - pose[knee, :2]
    b = pose[ankle, :2] - pose[knee, :2]
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return math.nan
    if math.hypot(*a) == 0.0 or math.hypot(*b) == 0.0:   # 兩點重合時角度沒有定義
        return math.nan
    cross = float(a[0] * b[1] - a[1] * b[0])
    dot = float(a @ b)
    return math.degrees(math.atan2(abs(cross), dot))


def _bbox_aspect(pose: np.ndarray) -> float:
    xy = pose[:, :2]
    ok = np.isfinite(xy).all(1)
    if ok.sum() < 2:
        return math.nan
    w = float(xy[ok, 0].max() - xy[ok, 0].min())
    h = float(xy[ok, 1].max() - xy[ok, 1].min())
    return w / h if h > 0 else math.nan


def _mean_finite(v: np.ndarray) -> float:
    """有值的元素取平均；全部是 NaN 時回傳 NaN（np.nanmean 在這種情況會發 RuntimeWarning）。"""
    ok = np.isfinite(v)
    return float(v[ok].mean()) if ok.any() else math.nan


class StreamingFeatures:
    """逐幀計算特徵。即時系統：for 每一幀: f = sf.step(sp.step(landmarks, t), t)"""

    def __init__(self, lag_s: float = LAG_S, max_dt_s: float = MAX_DT_S):
        self.d1 = _LagDiff(lag_s, max_dt_s)   # 對 tilt、髖 y、髖 x、頭 y 微分
        self.d2 = _LagDiff(lag_s, max_dt_s)   # 對 hip_vy 再微分一次得到加速度

    def step(self, fr: dict, t: float) -> np.ndarray:
        pose = np.asarray(fr["pose"], float)
        com = np.asarray(fr["com"], float)
        s = float(fr["scale"])
        tilt = float(fr["tilt"])
        t = float(t)

        # 速度：先對「畫面上的位置」（畫面高度為單位，= com × scale）微分，再除以目前的 scale。
        # 不直接微分 com，因為 com = 位置 ÷ scale，scale 變化也會被當成移動：走路靠近鏡頭時 scale 在 0.3 秒內
        # 變成 2.4 倍，直接微分 com 會出現 −24 軀幹長/秒的假速度（S1A6T1C1 約 15 秒處）
        hip_scr = com * s
        head_scr_y = (com[1] + pose[NOSE, 1]) * s   # pose 和 com 除的是同一個 scale，可以直接相加
        tilt_rate, *v_scr = self.d1.step(t, np.array([tilt, hip_scr[1], hip_scr[0], head_scr_y]))
        hip_vy, hip_vx, head_vy = np.array(v_scr) / s
        (hip_ay,) = self.d2.step(t, np.array([hip_vy]))

        knee_l = _knee_angle(pose, L_HIP, L_KNEE, L_ANK)
        knee_r = _knee_angle(pose, R_HIP, R_KNEE, R_ANK)
        return np.array([
            tilt,
            tilt_rate,
            hip_vy,
            hip_ay,
            abs(hip_vx),
            float(fr["torso_ratio"]),
            -pose[NOSE, 1],
            head_vy,
            _bbox_aspect(pose),
            float(np.fmin(knee_l, knee_r)),   # fmin / fmax：一邊是 NaN 時取另一邊，兩邊都 NaN 才是 NaN
            float(np.fmax(knee_l, knee_r)),
            _mean_finite(pose[[L_ANK, R_ANK], 1]),
        ], dtype=float)


PREP_KEYS = ("pose", "com", "scale", "torso_ratio", "tilt", "valid")


def compute_features(prep: dict, t: np.ndarray, lag_s: float = LAG_S,
                     max_dt_s: float = MAX_DT_S) -> tuple[np.ndarray, list[str]]:
    """離線版：逐幀呼叫 StreamingFeatures，所以結果和即時版必定相同（和 preprocess() 同一個做法）。"""
    sf = StreamingFeatures(lag_s, max_dt_s)
    rows = [sf.step({k: prep[k][i] for k in PREP_KEYS}, t[i]) for i in range(len(t))]
    feats = np.array(rows) if rows else np.empty((0, len(FEATURE_NAMES)))
    return feats, list(FEATURE_NAMES)


# ---------------------------------------------------------------- 檢查用
def _lag_diff_reference(x: np.ndarray, t: np.ndarray, lag_s=LAG_S, max_dt_s=MAX_DT_S) -> np.ndarray:
    """用 searchsorted 另外實作一次因果微分，拿來核對 _LagDiff 的 deque 邏輯（只在檢查時用）。"""
    j = np.searchsorted(t, t - lag_s, side="right") - 1      # 最近一個 t[j] <= t[i] - lag 的幀
    out = np.full(x.shape, np.nan)
    ok = j >= 0
    ok[ok] = (t[ok] - t[j[ok]]) <= max_dt_s
    out[ok] = (x[ok] - x[j[ok]]) / (t[ok] - t[j[ok]])
    return out


def check_streaming(trial) -> bool:
    """即時鏈（StreamingPreprocessor → StreamingFeatures，一幀一幀從原始骨架算）和離線版（preprocess → compute_features）
    是否完全相同；順便核對微分的參考幀選法。"""
    from preprocess import StreamingPreprocessor, preprocess

    prep = preprocess(trial.skel, trial.t)
    off, _ = compute_features(prep, trial.t)
    sp, sf = StreamingPreprocessor(), StreamingFeatures()
    live = np.array([sf.step(sp.step(trial.skel[i], trial.t[i]), trial.t[i]) for i in range(len(trial.t))])
    same = np.array_equal(off, live, equal_nan=True)
    i_vy = FEATURE_NAMES.index("hip_vy")
    ref = _lag_diff_reference(prep["com"][:, 1] * prep["scale"], trial.t) / prep["scale"]
    return same and np.array_equal(off[:, i_vy], ref, equal_nan=True)


def _plot(trial, feats: np.ndarray, valid: np.ndarray, out_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = trial.t
    n = len(FEATURES)
    fig, axes = plt.subplots((n + 1) // 2, 2, figsize=(14, 2.0 * ((n + 1) // 2)), sharex=True)
    for k, (ax, (name, unit, _)) in enumerate(zip(axes.T.ravel(), FEATURES)):
        ax.fill_between(t, 0, 1, where=~valid, transform=ax.get_xaxis_transform(), color="0.88", lw=0)
        ax.plot(t, feats[:, k], lw=1)
        if trial.fall_start is not None:
            ax.axvline(t[trial.fall_start], color="orange", ls="--", lw=1)
        if trial.impact is not None:
            ax.axvline(t[trial.impact], color="red", ls="--", lw=1)
        ax.set_ylabel(f"{name}\n[{unit}]", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    title = f"{trial.name}  (orange = fall_start, red = impact, gray = invalid frame)"
    fig.suptitle(title, fontsize=10)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{trial.name}_features.png"
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def _fall_summary(trials, feats_by_name: dict) -> None:
    """跌倒試次中，各特徵在「跌倒前 1 秒」、「跌倒開始到撞地」、「撞地前最後一幀」的中位數（跨試次）。"""
    rows = {k: ([], [], []) for k in FEATURE_NAMES}
    for x in trials:
        if x.fall_start is None or x.impact is None or x.impact <= x.fall_start:
            continue
        f = feats_by_name[x.name]
        pre = (x.t >= x.t[x.fall_start] - 1.0) & (np.arange(len(x.t)) < x.fall_start)
        for k, name in enumerate(FEATURE_NAMES):
            for lst, seg in zip(rows[name], (f[pre, k], f[x.fall_start:x.impact, k], f[x.impact - 1:x.impact, k])):
                lst.append(_mean_finite(seg))
    n = len(rows[FEATURE_NAMES[0]][0])
    print(f"\n跌倒試次 {n} 個，各特徵跨試次的中位數（每個試次先在該時段內取平均）：")
    print(f"{'feature':>13} {'跌倒前 1 秒':>12} {'跌倒中':>10} {'撞地前一幀':>10}")
    for name in FEATURE_NAMES:
        vals = [np.median([v for v in lst if np.isfinite(v)]) if np.isfinite(lst).any() else np.nan
                for lst in rows[name]]
        print(f"{name:>13} {vals[0]:12.2f} {vals[1]:12.2f} {vals[2]:12.2f}")


if __name__ == "__main__":
    from data_loader import load_all
    from preprocess import preprocess

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", nargs="*", default=["S1A1T1C1", "S1A6T1C1"], help="要畫圖的試次")
    ap.add_argument("--subjects", type=int, nargs="*", help="驗證用的受試者（預設：所有已萃取的）")
    args = ap.parse_args()

    # RuntimeWarning（all-NaN slice、除以 0）一律當成錯誤，確定整份資料都不會出現
    warnings.simplefilter("error", RuntimeWarning)
    trials = load_all(subjects=args.subjects)
    by_name = {x.name: x for x in trials}
    missing = [n for n in args.name if n not in by_name]
    if missing:
        by_name.update({x.name: x for x in load_all(subjects={int(n[1:n.index("A")]) for n in missing})})

    out_dir = Path(__file__).parent / "outputs"
    for n in args.name:
        x = by_name[n]
        prep = preprocess(x.skel, x.t)
        feats, _ = compute_features(prep, x.t)
        print(f"{n}: {feats.shape}，圖 → {_plot(x, feats, prep['valid'], out_dir)}")

    feats_by_name, bad = {}, []
    for x in trials:
        feats_by_name[x.name] = compute_features(preprocess(x.skel, x.t), x.t)[0]
        if not check_streaming(x):
            bad.append(x.name)
    n_frames = sum(len(x.t) for x in trials)
    print(f"\n逐幀版 vs 離線版：{len(trials) - len(bad)}/{len(trials)} 個試次完全相同（共 {n_frames} 幀）"
          + (f"；不同：{', '.join(bad)}" if bad else ""))
    _fall_summary(trials, feats_by_name)
