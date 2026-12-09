"""Day 1：檢查 3D Skeletons UP-Fall 資料集的格式。

用法：
    python3 day1_inspect.py data/upfall_skeleton
    python3 day1_inspect.py data/upfall_skeleton --plot C1S1A1T1

輸出：
    1. 終端機印出資料格式摘要（欄位、關節數、幀數、各活動檔案數、impact 標註）
    2. outputs/file_index.csv   每個 CSV 一列：subject/camera/activity/trial/幀數/impact 範圍
    3. outputs/<名稱>_hip.png   （加 --plot 時）髖中心高度 + impact 標註，用來目視找 onset
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ACTIVITIES = {
    1: "Fall forward (hands)", 2: "Fall forward (knees)", 3: "Fall backward",
    4: "Fall sideward", 5: "Fall sitting", 6: "Walking", 7: "Standing",
    8: "Sitting", 9: "Picking up", 10: "Jumping", 11: "Laying",
}
FALL_IDS = {1, 2, 3, 4, 5}
# 檔名有 C1S1A1T1 和 C2S1_A1_T2 兩種寫法
NAME_RE = re.compile(r"C(\d+)_?S(\d+)_?A(\d+)_?T(\d+)", re.I)
# 欄位有 joint_1_x 和 Joint1_X 兩種寫法
JOINT_RE = re.compile(r"joint_?(\d+)_([a-z]+)", re.I)

# MediaPipe 0-based 索引：左右肩 11/12、左右髖 23/24
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24


def parse_name(path: Path):
    m = NAME_RE.search(path.stem)
    if not m:
        return None
    c, s, a, t = map(int, m.groups())
    return {"camera": c, "subject": s, "activity": a, "trial": t}


def joint_columns(df: pd.DataFrame):
    """回傳 {軸名: [欄位...]}，以及關節編號是否從 1 開始。"""
    axes, ids = {}, set()
    for col in df.columns:
        m = JOINT_RE.fullmatch(col.strip())
        if m:
            ids.add(int(m.group(1)))
            axes.setdefault(m.group(2).lower(), []).append(col)
    one_based = bool(ids) and min(ids) == 1
    return axes, sorted(ids), one_based


def label_column(df: pd.DataFrame):
    for col in df.columns:
        if col.strip().lower() in ("label", "impact", "impact_label"):
            return col
    return None


def to_array(df: pd.DataFrame, ids, one_based):
    """組成 (T, J, 3) 的 xyz 陣列，關節順序依 MediaPipe 0-based 排好。"""
    offset = 1 if one_based else 0
    lookup = {}
    for c in df.columns:
        m = JOINT_RE.fullmatch(c.strip())
        if m:
            lookup[(int(m.group(1)), m.group(2).lower())] = c
    cols = [lookup[(j, ax)] for j in ids for ax in ("x", "y", "z")]
    arr = df[cols].to_numpy(dtype=float).reshape(len(df), len(ids), 3)
    return arr, offset


def impact_range(labels: np.ndarray):
    idx = np.flatnonzero(labels > 0)
    if idx.size == 0:
        return None, None, 0
    return int(idx[0]), int(idx[-1]), int(idx.size)


def summarize(data_dir: Path, out_dir: Path):
    files = sorted(p for p in data_dir.rglob("*.csv") if parse_name(p))
    if not files:
        raise SystemExit(f"在 {data_dir} 底下找不到 C?S?A?T?.csv 檔案，請確認已解壓縮。")

    # ---- 1. 用第一個檔案看欄位格式 ----
    first = pd.read_csv(files[0])
    axes, ids, one_based = joint_columns(first)
    lab = label_column(first)
    print("=" * 60)
    print(f"範例檔：{files[0].relative_to(data_dir)}")
    print(f"欄位數：{first.shape[1]}，幀數：{first.shape[0]}")
    print(f"關節數：{len(ids)}（編號 {ids[0]}–{ids[-1]}，{'1-based' if one_based else '0-based'}）")
    print(f"每個關節的軸：{sorted(axes)}  ← 有 v/visibility 代表有信心度")
    other = [c for c in first.columns if not JOINT_RE.fullmatch(c.strip())]
    print(f"非關節欄位：{other}")
    print(f"標註欄位：{lab}")
    print(first.iloc[:3, :7].to_string())
    if len(ids) != 33:
        print("!! 關節數不是 33，和即時系統的 MediaPipe 格式不一致，要先處理")

    # ---- 2. 逐檔統計 ----
    rows = []
    for p in files:
        info = parse_name(p)
        df = pd.read_csv(p)
        _, fids, ob = joint_columns(df)
        arr, _ = to_array(df, fids, ob)
        lc = label_column(df)
        labels = df[lc].to_numpy() if lc else np.zeros(len(df))
        s, e, n = impact_range(labels)
        zero_frames = int(np.all(np.abs(arr) < 1e-9, axis=(1, 2)).sum())
        nan_frames = int(np.isnan(arr).any(axis=(1, 2)).sum())
        rows.append({
            **info,
            "activity_name": ACTIVITIES.get(info["activity"], "?"),
            "is_fall": info["activity"] in FALL_IDS,
            "n_frames": len(df),
            "impact_start": s, "impact_end": e, "impact_frames": n,
            "zero_frames": zero_frames, "nan_frames": nan_frames,
            "file": str(p.relative_to(data_dir)),
        })
    idx = pd.DataFrame(rows).sort_values(["subject", "camera", "activity", "trial"])
    out_dir.mkdir(parents=True, exist_ok=True)
    idx.to_csv(out_dir / "file_index.csv", index=False)

    # ---- 3. 摘要 ----
    print("=" * 60)
    print(f"總檔案數：{len(idx)}，受試者：{sorted(map(int, idx.subject.unique()))}，鏡頭：{sorted(map(int, idx.camera.unique()))}")
    print("\n各受試者 × 活動 的檔案數：")
    print(pd.crosstab(idx.subject, idx.activity).to_string())
    missing_adl = sorted(set(range(6, 12)) - set(idx.activity))
    if missing_adl:
        print(f"\n!! 缺少日常活動 {missing_adl}：活動辨識（macro-F1）需要另外補資料")
    print("\n幀數分布：")
    print(idx.groupby("is_fall").n_frames.describe().round(1).to_string())
    falls = idx[idx.is_fall]
    print(f"\n跌倒檔案中有 impact 標註的：{(falls.impact_frames > 0).sum()} / {len(falls)}")
    print(f"非跌倒檔案中有 impact 標註的：{(idx[~idx.is_fall].impact_frames > 0).sum()}（應為 0）")
    print(f"有全零幀的檔案：{(idx.zero_frames > 0).sum()}，有 NaN 幀的檔案：{(idx.nan_frames > 0).sum()}")
    print(f"\n已輸出 {out_dir / 'file_index.csv'}")


def plot_one(data_dir: Path, name: str, out_dir: Path):
    import matplotlib.pyplot as plt

    path = next((p for p in data_dir.rglob(f"{name}.csv")), None)
    if path is None:
        raise SystemExit(f"找不到 {name}.csv")
    df = pd.read_csv(path)
    axes, ids, one_based = joint_columns(df)
    arr, offset = to_array(df, ids, one_based)
    hip_y = arr[:, [L_HIP, R_HIP], 1].mean(axis=1)
    sh_y = arr[:, [L_SHOULDER, R_SHOULDER], 1].mean(axis=1)
    lc = label_column(df)
    labels = df[lc].to_numpy() if lc else np.zeros(len(df))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hip_y, label="hip center y")
    ax.plot(sh_y, label="shoulder center y", alpha=0.7)
    for i in np.flatnonzero(labels > 0):
        ax.axvline(i, color="red", alpha=0.15)
    ax.set_xlabel("frame")
    ax.set_ylabel("y (image coords: larger = lower)")
    ax.set_title(f"{name}  (red = impact label)")
    ax.legend()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}_hip.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"已輸出 {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "outputs")
    ap.add_argument("--plot", help="畫出單一序列，例如 C1S1A1T1")
    args = ap.parse_args()
    if args.plot:
        plot_one(args.data_dir, args.plot, args.out)
    else:
        summarize(args.data_dir, args.out)
