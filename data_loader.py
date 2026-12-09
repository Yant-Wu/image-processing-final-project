"""任務 1：讀取萃取好的骨架 CSV，並從 CompleteDataSet.csv 對齊每一幀的標籤與 IMU。

用法：
    uv run data_loader.py                  # 讀全部已完成的試次並印出摘要
    uv run data_loader.py --subjects 1
    uv run data_loader.py --no-cache       # 不讀也不寫快取

在程式裡：
    from data_loader import load_all
    trials = load_all(subjects=[1])        # list[Trial]，依受試者、活動、試次的數字順序排好

每個 Trial：
    name          'S1A1T1C1'
    subject, activity, trial, camera
    t             (T,)       從第一幀起算的秒數（幀間隔不固定，速度一律用它算）
    skel          (T,33,4)   MediaPipe x, y, z, visibility；沒偵測到的幀為 NaN
    tag           (T,)       每幀的官方標籤：1–5 跌倒中、6–11 日常活動（7 站立、11 躺著）；-1 = 對不到
    belt_acc      (T,)       腰帶加速度大小 |a|（g）
    fall_start    跌倒試次中第一個 tag == activity 的幀（官方標註的跌倒開始），其他為 None
    impact        跌倒段內第一次觸地的幀（腰帶加速度第一次超過段內峰值 80%），其他為 None
"""
from __future__ import annotations

import argparse
import pickle
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SKEL_DIR = ROOT / "skeletons"
LABEL_CSV = ROOT / "rawdata_upfall" / "CompleteDataSet.csv"
CACHE = ROOT / "cache" / "trials.pkl"
CACHE_VERSION = 2   # 改了標籤或 impact 的算法就 +1，舊快取會自動重建

FALL_IDS = {1, 2, 3, 4, 5}
ACTIVITY_NAMES = {
    1: "fall_forward_hands", 2: "fall_forward_knees", 3: "fall_backward",
    4: "fall_sideward", 5: "fall_sitting", 6: "walking", 7: "standing",
    8: "sitting", 9: "picking_up", 10: "jumping", 11: "laying",
}
NAME_RE = re.compile(r"S(\d+)A(\d+)T(\d+)C(\d+)")
IMPACT_AFTER_S = 1.0   # 跌倒標註段結束後再往後找幾秒的加速度峰值
IMPACT_FRAC = 0.8      # 第一個超過「峰值 × 此比例」的幀當觸地；跪姿跌倒會先膝蓋著地、再身體著地，要取前者


@dataclass
class Trial:
    name: str
    subject: int
    activity: int
    trial: int
    camera: int
    t: np.ndarray
    skel: np.ndarray
    tag: np.ndarray
    belt_acc: np.ndarray
    image: list = field(repr=False)
    fall_start: int | None = None
    impact: int | None = None

    @property
    def is_fall(self) -> bool:
        return self.activity in FALL_IDS

    @property
    def detected(self) -> np.ndarray:
        return np.isfinite(self.skel[:, 0, 0])

    @property
    def detection_rate(self) -> float:
        return float(self.detected.mean())


# ---------------------------------------------------------------- 標籤
def load_labels(path: Path = LABEL_CSV) -> dict:
    """回傳 {(subject, activity, trial): DataFrame[ts, tag, belt_acc]}，ts 與影像檔名同格式。"""
    raw = pd.read_csv(path, header=[0, 1], low_memory=False)
    top = [a for a, _ in raw.columns]
    belt = top.index("BeltAccelerometer")
    df = pd.DataFrame({
        "ts": raw.iloc[:, 0].astype(str).str.strip(),
        "belt_acc": np.linalg.norm(raw.iloc[:, belt:belt + 3].to_numpy(float), axis=1),
        "subject": raw.iloc[:, top.index("Subject")].astype(int),
        "activity": raw.iloc[:, top.index("Activity")].astype(int),
        "trial": raw.iloc[:, top.index("Trial")].astype(int),
        "tag": raw.iloc[:, top.index("Tag")].astype(int),
    })
    return {k: g[["ts", "tag", "belt_acc"]].reset_index(drop=True)
            for k, g in df.groupby(["subject", "activity", "trial"])}


def _image_to_ts(name: str) -> str:
    # 2018-07-04T12_04_17.738369.png → 2018-07-04T12:04:17.738369
    stem = Path(name).stem
    date, _, time = stem.partition("T")
    return f"{date}T{time.replace('_', ':')}"


def _find_impact(t: np.ndarray, belt: np.ndarray, seg: np.ndarray) -> int | None:
    """在 [跌倒開始, 跌倒段結束 + IMPACT_AFTER_S] 內找第一次觸地。觸地不可能早於跌倒開始，所以不往前找。"""
    lo = int(seg[0])
    hi = int(np.searchsorted(t, t[seg[-1]] + IMPACT_AFTER_S, side="right"))
    win = belt[lo:hi]
    if not np.isfinite(win).any():
        return None
    return lo + int(np.flatnonzero(win >= IMPACT_FRAC * np.nanmax(win))[0])


# ---------------------------------------------------------------- 單一試次
def load_trial(path: Path, labels: dict) -> Trial:
    s, a, tr, c = map(int, NAME_RE.search(path.stem).groups())
    df = pd.read_csv(path)
    T = len(df)
    skel = np.full((T, 33, 4), np.nan)
    cols = [f"j{j}_{ax}" for j in range(33) for ax in ("x", "y", "z", "v")]
    det = df["detected"].to_numpy() == 1
    skel[det] = df.loc[det, cols].to_numpy(float).reshape(-1, 33, 4)
    t = df["timestamp"].to_numpy(float)
    t = t - t[0]

    tag = np.full(T, -1)
    belt = np.full(T, np.nan)
    lab = labels.get((s, a, tr))
    if lab is not None:
        m = df["image"].map(_image_to_ts).map(dict(zip(lab.ts, range(len(lab)))))
        ok = m.notna().to_numpy()
        idx = m[ok].astype(int).to_numpy()
        tag[ok] = lab.tag.to_numpy()[idx]
        belt[ok] = lab.belt_acc.to_numpy()[idx]

    tri = Trial(path.stem, s, a, tr, c, t, skel, tag, belt, df["image"].tolist())
    if tri.is_fall:
        seg = np.flatnonzero(tag == a)
        if seg.size:
            tri.fall_start = int(seg[0])
            tri.impact = _find_impact(t, belt, seg)
    return tri


# ---------------------------------------------------------------- 全部
def _sort_key(p: Path):
    return tuple(map(int, NAME_RE.search(p.stem).groups()))


def _stamp(p: Path):
    st = p.stat()
    return st.st_mtime_ns, st.st_size


def _read_cache() -> dict:
    """快取格式：{"version": int, "trials": {name: (檔案 mtime/size, Trial 的欄位 dict)}}。
    存成純 dict 而不是 Trial 物件，避免「用 data_loader.py 直接執行時寫的快取，被別的模組 import 時讀不回來」。"""
    try:
        with open(CACHE, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict) and obj.get("version") == CACHE_VERSION:
            return obj["trials"]
    except Exception:  # noqa: BLE001  檔案壞掉、舊格式都直接重建
        pass
    return {}


def load_all(subjects=None, activities=None, use_cache=True) -> list[Trial]:
    """讀取 skeletons/ 底下所有已完成的試次。新萃取或重新萃取的檔會自動補進快取。"""
    paths = sorted(SKEL_DIR.glob("S*A*T*C*.csv"), key=_sort_key)
    if subjects is not None:
        subjects = set(subjects)
        paths = [p for p in paths if _sort_key(p)[0] in subjects]
    if activities is not None:
        activities = set(activities)
        paths = [p for p in paths if _sort_key(p)[1] in activities]

    cached = _read_cache() if use_cache else {}
    stale = [p for p in paths if cached.get(p.stem, (None,))[0] != _stamp(p)]
    if stale:
        labels = load_labels()
        for p in stale:
            cached[p.stem] = (_stamp(p), asdict(load_trial(p, labels)))
        if use_cache:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            with open(CACHE, "wb") as f:
                pickle.dump({"version": CACHE_VERSION, "trials": cached}, f)
    return [Trial(**cached[p.stem][1]) for p in paths]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    trials = load_all(args.subjects, use_cache=not args.no_cache)

    rows = []
    for x in trials:
        row = {"name": x.name, "act": ACTIVITY_NAMES[x.activity], "frames": len(x.t),
               "sec": round(x.t[-1], 1), "det": round(x.detection_rate, 2),
               "tag_ok": round(float((x.tag >= 0).mean()), 2),
               "fall_start": x.fall_start, "impact": x.impact, "fall_s": None, "det_pre": None}
        if x.fall_start is not None and x.impact is not None:
            row["fall_s"] = round(x.t[x.impact] - x.t[x.fall_start], 2)              # 預警最多能提前多久
            row["det_pre"] = round(float(x.detected[x.fall_start:x.impact + 1].mean()), 2)  # 觸地前的偵測率
        rows.append(row)
    df = pd.DataFrame(rows).astype({"fall_start": "Int64", "impact": "Int64",
                                    "fall_s": "Float64", "det_pre": "Float64"})
    print(df.to_string(index=False))
    print(f"\n共 {len(trials)} 個試次（跌倒 {sum(x.is_fall for x in trials)}）")
    bad = df[(df.det_pre < 0.8).fillna(False) | (df.tag_ok < 0.95)]
    if len(bad):
        print("要注意的試次（觸地前偵測率 < 80% 或標籤對不上 > 5%）：", ", ".join(bad.name))
