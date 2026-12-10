"""任務 2、3：骨架清洗與正規化。

所有步驟都是「因果」的：第 i 幀的結果只用到第 0..i 幀，離線訓練和即時系統可以共用同一份程式，
算出來的 lead time 也不會因為偷看未來幀而被高估。
即時系統請改用 StreamingPreprocessor（逐幀餵入），結果與 preprocess() 完全相同。
所有時間相關的參數都以「秒」為單位，所以 UP-Fall（約 18–21 fps）和即時鏡頭（例如 30 fps）的處理效果一致。
畫面寬高比也是參數（Config.aspect）：MediaPipe 的 x 以寬、y 以高正規化，換成 16:9 的鏡頭時要傳入正確的比例，
x、y 才會是同一個單位，傾角等特徵才不會偏。

用法：
    uv run preprocess.py                 # 對幾個代表性試次畫清洗前後比對圖到 outputs/
    uv run preprocess.py --name S1A3T1C1

在程式裡：
    from preprocess import preprocess
    out = preprocess(trial.skel, trial.t)
    out["pose"]         (T,33,3) 以髖中心為原點、除以軀幹長度後的姿態
    out["com"]          (T,2)    髖中心在畫面上的位置（x 向右、y 向下），除以軀幹長度
    out["scale"]        (T,)     軀幹長度（畫面高度的比例），會慢慢跟著人與鏡頭的距離變
    out["torso_ratio"]  (T,)     當下軀幹長度 / scale；往鏡頭方向倒時軀幹會「變短」，這是那類跌倒的主要訊號
    out["tilt"]         (T,)     軀幹與垂直方向的夾角（度），0 = 直立，90 = 水平
    out["valid"]        (T,)     該幀是否可用（髖、肩都有值）

    即時系統（鏡頭不是 640×480 時要給寬高比）：
    sp = StreamingPreprocessor(Config(aspect=1280 / 720))
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASPECT = 640 / 480          # UP-Fall 影像寬 / 高（訓練資料的預設值）；MediaPipe 的 x 以寬、y 以高正規化，要先換成同一單位
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
CORE = np.zeros(33, bool)
CORE[[L_SH, R_SH, L_HIP, R_HIP]] = True


@dataclass
class Config:
    aspect: float = ASPECT         # 畫面寬 / 高；即時鏡頭請傳實際值，例如 1280 / 720
    vis_thr: float = 0.5           # 四肢、頭部：visibility 低於此值視為缺值
    core_vis_thr: float = 0.0      # 肩、髖：被遮住時 visibility 常 < 0.1 但位置仍合理，正規化又少不了它們，所以不因信心度丟掉
    jump_speed: float = 20.0       # 關節移動速度上限（軀幹長度 / 秒，約 10 m/s）；超過視為跳點。缺值越久允許的位移越大
    min_jump_ref: float = 0.15     # 跳點門檻用的軀幹長度下限，避免尺度估太小時把正常動作當跳點
    max_hold_s: float = 0.25       # 缺值最多沿用前一個值幾秒
    ema_tau_s: float = 0.07        # EMA 時間常數（秒）；20 fps 時等於 alpha ≈ 0.5，越小越跟手
    scale_window_s: float = 3.0    # 軀幹長度取過去幾秒的中位數
    upright_deg: float = 30.0      # 只用軀幹傾角小於此值的幀來更新軀幹長度
    min_scale_ratio: float = 0.6   # 新的軀幹長度低於目前尺度 × 此值時不採用（擋住跌倒、彎腰時的瞬間縮短）
    max_shrink_per_s: float = 0.2  # 尺度每秒最多縮小 20%（變大不受限）：跟得上走遠（約 10%/s），跟不上跌倒（< 1 秒內縮短一半）


def _to_square(xyz: np.ndarray, aspect: float = ASPECT) -> np.ndarray:
    """把 x 乘上寬高比，讓 x、y 的單位一致（都是「畫面高度」）。z 與 x 同尺度，一起乘。"""
    out = xyz.copy()
    out[..., 0] *= aspect
    out[..., 2] *= aspect
    return out


def _trunk(p: np.ndarray):
    """p: (33,3) → 髖中心、肩中心、軀幹長度、傾角（度）"""
    hip = (p[L_HIP] + p[R_HIP]) / 2
    sh = (p[L_SH] + p[R_SH]) / 2
    v = sh[:2] - hip[:2]
    length = float(np.hypot(*v))
    tilt = float(np.degrees(np.arctan2(abs(v[0]), -v[1]))) if length > 0 else np.nan  # y 向下，直立時 v[1] < 0
    return hip, sh, length, tilt


class StreamingPreprocessor:
    """逐幀處理。即時系統：for 每一幀: out = sp.step(landmarks(33,4), t)"""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.last = np.full((33, 3), np.nan)   # 每個關節上一個可信的原始位置（跳點判斷用）
        self.last_t = np.full(33, np.nan)      # 以及它的時間
        self.ema = np.full((33, 3), np.nan)
        self.scale_hist: deque = deque()       # (t, 軀幹長度)
        self.scale = np.nan
        self.prev_t: float | None = None

    def step(self, lm: np.ndarray, t: float) -> dict:
        c = self.cfg
        dt = 0.0 if self.prev_t is None else max(t - self.prev_t, 0.0)
        self.prev_t = t
        xyz = _to_square(lm[:, :3].astype(float), c.aspect)

        # 1. 低信心 / 沒偵測到 → 缺值（visibility 是 NaN 時比較結果為 False，一樣算缺值）
        seen = np.isfinite(xyz).all(1) & (lm[:, 3] >= np.where(CORE, c.core_vis_thr, c.vis_thr))

        # 2. 跳點：離上一個可信位置太遠 → 缺值。允許的位移和經過的時間成正比，
        #    所以快速跌倒時短暫掉幾幀不會被誤判；缺得夠久以後門檻自然放寬，不會永遠卡住
        ref = max(self.scale, c.min_jump_ref) if np.isfinite(self.scale) else 0.25
        dist = np.linalg.norm(xyz[:, :2] - self.last[:, :2], axis=1)
        elapsed = np.maximum(t - self.last_t, 0.02)            # 0.02 秒下限：時間戳重複時門檻不會變成 0
        jump = dist > c.jump_speed * ref * elapsed             # 第一次看到的關節是 NaN 比較，結果為 False
        good = seen & ~jump
        self.last[good] = xyz[good]
        self.last_t[good] = t

        # 3. 缺值處理：沿用上一個平滑值最多 max_hold_s 秒（因果版的插補），超過就是 NaN
        held = ~good & (t - self.last_t <= c.max_hold_s)
        cur = np.where(good[:, None], xyz, np.where(held[:, None], self.ema, np.nan))

        # 4. EMA 平滑（因果，係數依實際幀間隔換算）；關節剛恢復時直接重新起算
        a = 1.0 - np.exp(-dt / c.ema_tau_s) if dt > 0 else 1.0
        restart = ~np.isfinite(self.ema).all(1)
        self.ema = np.where(restart[:, None], cur, a * cur + (1 - a) * self.ema)
        p = self.ema

        # 5. 正規化：原點 = 髖中心，尺度 = 過去幾秒直立幀的軀幹長度中位數（縮小有速度上限）
        hip, sh, length, tilt = _trunk(p)
        if np.isfinite(length) and length > 0 and (
                not np.isfinite(self.scale)
                or (tilt < c.upright_deg and length >= c.min_scale_ratio * self.scale)):
            self.scale_hist.append((t, length))
        while self.scale_hist and self.scale_hist[0][0] < t - c.scale_window_s:
            self.scale_hist.popleft()
        if self.scale_hist:
            target = float(np.median([v for _, v in self.scale_hist]))
            if not np.isfinite(self.scale) or target >= self.scale:
                self.scale = target
            else:
                self.scale = max(target, self.scale * (1 - c.max_shrink_per_s * dt))

        valid = bool(np.isfinite(hip).all() and np.isfinite(sh).all() and np.isfinite(self.scale))
        s = self.scale if valid else np.nan
        return {
            "pose": (p - hip) / s,
            "com": hip[:2] / s,
            "scale": s,
            "torso_ratio": length / s,
            "tilt": tilt if valid else np.nan,
            "valid": valid,
        }


def preprocess(skel: np.ndarray, t: np.ndarray, cfg: Config | None = None) -> dict:
    """離線版：skel (T,33,4)、t (T,) → 見檔案開頭說明。"""
    sp = StreamingPreprocessor(cfg)
    outs = [sp.step(skel[i], t[i]) for i in range(len(t))]
    return {k: np.array([o[k] for o in outs]) for k in outs[0]}


# ---------------------------------------------------------------- 檢查用
def _plot(trial, out_dir: Path, cfg: Config | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = preprocess(trial.skel, trial.t, cfg)
    raw = _to_square(trial.skel[..., :3])
    raw_hip_y = raw[:, [L_HIP, R_HIP], 1].mean(1)
    raw_len = np.hypot(*(raw[:, [L_SH, R_SH], :2].mean(1) - raw[:, [L_HIP, R_HIP], :2].mean(1)).T)
    t = trial.t

    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t, raw_hip_y, ".", ms=3, color="gray", label="raw hip y")
    ax[0].plot(t, res["com"][:, 1] * res["scale"], label="clean hip y")
    ax[0].set_ylabel("hip y (screen height)")
    ax[1].plot(t, raw_len, ".", ms=3, color="gray", label="raw torso length")
    ax[1].plot(t, res["scale"], label="scale (running median)")
    ax[1].set_ylabel("torso length")
    ax[2].plot(t, res["tilt"], label="trunk tilt")
    ax[2].set_ylabel("tilt (deg)")
    ax[2].set_xlabel("time (s)")
    for a in ax:
        if trial.fall_start is not None:
            a.axvline(t[trial.fall_start], color="orange", ls="--", label="fall tag start")
        if trial.impact is not None:
            a.axvline(t[trial.impact], color="red", ls="--", label="impact (first IMU peak)")
        a.legend(fontsize=8, loc="upper left")
    ax[0].set_title(f"{trial.name}  det={trial.detection_rate:.0%}  valid={res['valid'].mean():.0%}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{trial.name}_preprocess.png"
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path, res


if __name__ == "__main__":
    from data_loader import load_all

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", nargs="*", default=["S1A1T1C1", "S1A3T1C1", "S1A6T1C1", "S1A8T1C1", "S1A11T1C1"])
    args = ap.parse_args()
    trials = {x.name: x for x in load_all(subjects={int(n[1:n.index("A")]) for n in args.name})}
    for n in args.name:
        path, res = _plot(trials[n], Path(__file__).parent / "outputs")
        print(f"{n}: valid {res['valid'].mean():.0%}，圖 → {path}")
