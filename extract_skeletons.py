"""批次處理 UP-Fall：下載一個 zip → 解壓縮 → MediaPipe 萃取骨架 → 刪掉 zip 與影像。

硬碟同時只會放一個試次的資料（約 0.2–1.5 GB）。已經做完的試次會自動跳過，
中斷後重新執行同一行指令就會接著做。

安裝（在 final-code 資料夾內，依 pyproject.toml / uv.lock 建好 .venv）：
    uv sync

用法：
    uv run extract_skeletons.py --priority 1                # 先跑受試者 1（11 個檔）
    uv run extract_skeletons.py --priority 2 --subjects 1-9 # 你負責受試者 1–9
    uv run extract_skeletons.py --priority 2 --subjects 10-17
    uv run extract_skeletons.py --priority 1 --dry-run      # 只列出會處理哪些檔
    uv run extract_skeletons.py --dataset-csv               # 下載 CompleteDataSet.csv（82 MB）

輸出：
    skeletons/S{s}A{a}T{t}C1.csv     每幀一列：frame, image, timestamp, detected,
                                     j0_x, j0_y, j0_z, j0_v, ..., j32_v（MediaPipe 0-based 編號）
    previews/S{s}A{a}T{t}C1.mp4      跌倒與撿東西試次的低解析度影片，第 2 週標 onset 用
    outputs/extract_log.csv          每個試次的處理紀錄（成功/失敗、幀數、偵測率、耗時）
"""
import argparse
import csv
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
LIST_CSV = ROOT / "upfall_download_list.csv"
WORK = ROOT / "_work"
SKEL_DIR = ROOT / "skeletons"
PREVIEW_DIR = ROOT / "previews"
LOG_CSV = ROOT / "outputs" / "extract_log.csv"
MODEL_PATH = ROOT / "models" / "pose_landmarker_full.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")
DATASET_CSV_ID = "1JBGU5W2uq9rl8h7bJNt2lN4SjfZnFxmQ"

PREVIEW_ACTIVITIES = {1, 2, 3, 4, 5, 9}   # 需要人工看畫面標 onset / 確認的活動
FALLBACK_FPS = 18.0                       # 檔名解析不出時間時才會用到
MIN_FREE_GB = 3.0                         # 下載前至少要留的空間（在 zip 預估大小之外）
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
TS_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2})[_:](\d{2})[_:](\d{2})(\.\d+)?")


# ---------------------------------------------------------------- 工具函式
def parse_range(s):
    """'1-9' 或 '1,3,5' 或 '1-3,7' → {1,2,3,7}"""
    out = set()
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return out


def natural_key(p: Path):
    """依數字大小排序，避免 1, 10, 11, …, 2 這種字串排序錯誤。"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def parse_timestamp(name: str):
    m = TS_RE.search(name)
    if not m:
        return None
    y, mo, d, h, mi, s, frac = m.groups()
    dt = datetime(int(y), int(mo), int(d), int(h), int(mi), int(s))
    return dt.timestamp() + (float(frac) if frac else 0.0)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024 ** 3


def log(row: dict):
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def ensure_model():
    if MODEL_PATH.exists():
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"下載 MediaPipe 模型 → {MODEL_PATH}")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def gdrive_download(file_id: str, out: Path, retries: int = 3):
    import gdown
    for k in range(1, retries + 1):
        try:
            got = gdown.download(id=file_id, output=str(out), quiet=False)
            if got and out.exists() and out.stat().st_size > 0:
                return
            raise RuntimeError("gdown 沒有產生檔案（可能被 Google Drive 限流）")
        except Exception as e:  # noqa: BLE001
            print(f"  下載失敗（第 {k}/{retries} 次）：{e}")
            if k < retries:
                time.sleep(30 * k)
    raise RuntimeError("下載失敗，稍後再重跑即可（已完成的會自動跳過）")


# ---------------------------------------------------------------- 主要流程
def list_images(folder: Path):
    imgs = [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT and not p.name.startswith("._")]
    stamped = [(parse_timestamp(p.name), p) for p in imgs]
    if imgs and all(t is not None for t, _ in stamped):
        stamped.sort(key=lambda x: x[0])
        return [p for _, p in stamped], [t for t, _ in stamped], True
    imgs.sort(key=natural_key)
    return imgs, [i / FALLBACK_FPS for i in range(len(imgs))], False


def extract(images, times, out_csv: Path, preview: Path | None):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    t0 = times[0]
    fps = 1.0 / np.median(np.diff(times)) if len(times) > 1 else FALLBACK_FPS
    header = ["frame", "image", "timestamp", "detected"] + \
             [f"j{j}_{a}" for j in range(33) for a in ("x", "y", "z", "v")]
    writer_vid, detected, last_ms = None, 0, -1
    tmp_csv = out_csv.with_suffix(".tmp")
    with vision.PoseLandmarker.create_from_options(opts) as lm, open(tmp_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, (p, t) in enumerate(zip(images, times)):
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            ms = max(int(round((t - t0) * 1000)), last_ms + 1)   # VIDEO 模式要求時間嚴格遞增
            last_ms = ms
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
            if res.pose_landmarks:
                pts = res.pose_landmarks[0]
                vals = [v for q in pts for v in (q.x, q.y, q.z, q.visibility)]
                detected += 1
                ok = 1
            else:
                vals, ok = [""] * 132, 0
            w.writerow([i, p.name, f"{t:.6f}", ok] + vals)

            if preview is not None:
                small = cv2.resize(bgr, (320, int(bgr.shape[0] * 320 / bgr.shape[1])))
                cv2.putText(small, str(i), (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                if writer_vid is None:
                    preview.parent.mkdir(parents=True, exist_ok=True)
                    writer_vid = cv2.VideoWriter(str(preview), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (small.shape[1], small.shape[0]))
                writer_vid.write(small)
    if writer_vid is not None:
        writer_vid.release()
    tmp_csv.rename(out_csv)
    return detected, fps


def process(row, args):
    s, a, t = int(row["subject"]), int(row["activity"]), int(row["trial"])
    name = f"S{s}A{a}T{t}C1"
    out_csv = SKEL_DIR / f"{name}.csv"
    if out_csv.exists():
        print(f"[跳過] {name} 已完成")
        return
    need = float(row["est_MB"]) * 2.5 / 1024 + MIN_FREE_GB   # zip + 解壓後影像
    if free_gb(ROOT) < need:
        sys.exit(f"硬碟剩 {free_gb(ROOT):.1f} GB，處理 {name} 需要約 {need:.1f} GB，先清出空間再重跑。")

    work = WORK / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    start = time.time()
    status, n, det, fps, ordered_by_ts = "ok", 0, 0, 0.0, False
    try:
        print(f"[下載] {row['filename']}（約 {row['est_MB']} MB）")
        zpath = work / row["filename"]
        gdrive_download(row["url"].split("id=")[1].split("&")[0], zpath)
        print("[解壓縮]")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(work / "img")
        zpath.unlink()
        images, times, ordered_by_ts = list_images(work / "img")
        n = len(images)
        if n == 0:
            raise RuntimeError("zip 裡沒有影像")
        print(f"[萃取] {n} 幀，排序依據：{'檔名時間戳' if ordered_by_ts else '檔名數字（無時間戳）'}")
        preview = PREVIEW_DIR / f"{name}.mp4" if (a in PREVIEW_ACTIVITIES and not args.no_preview) else None
        SKEL_DIR.mkdir(parents=True, exist_ok=True)
        det, fps = extract(images, times, out_csv, preview)
        print(f"[完成] {name}：偵測率 {det / n:.0%}，約 {fps:.1f} fps，{time.time() - start:.0f} 秒")
    except Exception as e:  # noqa: BLE001
        status = f"fail: {e}"
        print(f"[失敗] {name}：{e}")
    finally:
        if not args.keep_images:
            shutil.rmtree(work, ignore_errors=True)
        log({"name": name, "subject": s, "activity": a, "trial": t, "status": status,
             "frames": n, "detected": det, "fps": round(fps, 2),
             "ordered_by_timestamp": ordered_by_ts, "seconds": round(time.time() - start),
             "finished_at": datetime.now().isoformat(timespec="seconds")})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--priority", type=int, nargs="+", default=[1], help="要處理的優先順序，可多個")
    ap.add_argument("--subjects", default="1-17", help="受試者範圍，例如 1-9 或 1,3,5")
    ap.add_argument("--limit", type=int, help="最多處理幾個（測試用）")
    ap.add_argument("--dry-run", action="store_true", help="只列出會處理哪些檔，不下載")
    ap.add_argument("--no-preview", action="store_true", help="不輸出預覽影片")
    ap.add_argument("--keep-images", action="store_true", help="保留解壓後的影像（很佔空間）")
    ap.add_argument("--dataset-csv", action="store_true", help="只下載 CompleteDataSet.csv")
    args = ap.parse_args()

    if args.dataset_csv:
        out = ROOT / "rawdata_upfall" / "CompleteDataSet.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        gdrive_download(DATASET_CSV_ID, out)
        print(f"已下載 {out}")
        return

    subjects = parse_range(args.subjects)
    rows = [r for r in csv.DictReader(open(LIST_CSV))
            if int(r["priority"]) in args.priority and int(r["subject"]) in subjects]
    todo = [r for r in rows if not (SKEL_DIR / f"S{r['subject']}A{r['activity']}T{r['trial']}C1.csv").exists()]
    if args.limit:
        todo = todo[: args.limit]
    gb = sum(float(r["est_MB"]) for r in todo) / 1024
    print(f"符合條件 {len(rows)} 個，尚未完成 {len(todo)} 個，預估下載 {gb:.1f} GB；目前硬碟剩 {free_gb(ROOT):.1f} GB")
    if args.dry_run:
        for r in todo:
            print(f"  P{r['priority']}  {r['filename']}  ~{r['est_MB']} MB")
        return

    ensure_model()
    for i, r in enumerate(todo, 1):
        print(f"\n===== {i}/{len(todo)} =====")
        process(r, args)


if __name__ == "__main__":
    main()
