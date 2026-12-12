"""Run fall detection on a camera or video."""

import argparse
import csv
import math
from pathlib import Path
import re
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np

# Support `uv run app/webcam.py` with the shared modules at the repo root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from features import FEATURE_NAMES
from app.line_alert import LineAlerts


ROOT = Path(__file__).resolve().parents[1]
POSE_MODEL = ROOT / "models" / "pose_landmarker_full.task"
FALL_MODEL = ROOT / "models" / "fall_xgb_1.0s"
UP_FALL_NAME = re.compile(r"S\d+A\d+T\d+C\d+", re.IGNORECASE)


def load_timestamps(video, path):
    if path is None:
        if not UP_FALL_NAME.fullmatch(video.stem):
            return None
        path = ROOT / "videos" / "timestamps.csv"

    times = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["name"] != video.stem:
                continue
            frame = int(row["frame"])
            time_s = float(row["t"])
            if frame in times or not math.isfinite(time_s) or time_s < 0:
                raise ValueError(f"Invalid timestamp for {video.stem}, frame {frame} in {path}")
            times[frame] = time_s
    if not times or set(times) != set(range(len(times))):
        raise ValueError(f"Expected timestamp rows for {video.stem} starting at frame 0 in {path}")
    ordered = [times[frame] for frame in range(len(times))]
    if any(now < before for before, now in zip(ordered, ordered[1:])):
        raise ValueError(f"Timestamps for {video.stem} go backward in {path}")
    return ordered


def crop_4_3(frame):
    height, width = frame.shape[:2]
    unit = min(width // 4, height // 3)
    if unit == 0:
        raise ValueError("Frame is too small to crop to 4:3.")
    left = (width - 4 * unit) // 2
    top = (height - 3 * unit) // 2
    return frame[top:top + 3 * unit, left:left + 4 * unit]


def landmark_array(result):
    if not result.pose_landmarks:
        return np.full((33, 4), np.nan)
    return np.array([(p.x, p.y, p.z, p.visibility) for p in result.pose_landmarks[0]])


def draw_preview(frame, landmarks, fps, tilt, hip_vy, prob, alarm):
    height, width = frame.shape[:2]
    points = {}
    for index, (x, y, _, visibility) in enumerate(landmarks):
        if visibility >= 0.5 and 0 <= x < 1 and 0 <= y < 1:
            points[index] = (int(x * width), int(y * height))
    for link in vision.PoseLandmarksConnections.POSE_LANDMARKS:
        if link.start in points and link.end in points:
            cv2.line(frame, points[link.start], points[link.end], (50, 230, 70), 2)
    for point in points.values():
        cv2.circle(frame, point, 3, (30, 50, 255), -1)

    tilt_text = f"{tilt:.1f} deg" if math.isfinite(tilt) else "n/a"
    speed_text = f"{hip_vy:+.2f} torso/s" if math.isfinite(hip_vy) else "n/a"
    state = "DETECTING" if not math.isfinite(prob) else f"prob {prob:.3f} | {'ALARM' if alarm else 'No alarm'}"
    cv2.rectangle(frame, (0, 0), (width, 74), (24, 24, 24), -1)
    cv2.putText(frame, f"FPS {fps:.1f} | tilt {tilt_text}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"hip_vy {speed_text}", (8, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, state, (8, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (30, 50, 255) if alarm else (255, 255, 255), 1, cv2.LINE_AA)


def run(args):
    from detector import FallDetector

    if not POSE_MODEL.is_file():
        raise FileNotFoundError(f"Place the shared MediaPipe model at {POSE_MODEL}")
    for name in ("config.json", "model.ubj"):
        if not (FALL_MODEL / name).is_file():
            raise FileNotFoundError(f"Missing shared fall model file: {FALL_MODEL / name}")

    timestamps = load_timestamps(args.video, args.timestamps) if args.video is not None else None
    source = args.camera if args.video is None else str(args.video)
    cap = cv2.VideoCapture(source)
    alerts = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open input: {source}")
        if args.line:
            alerts = LineAlerts(ROOT / ".env")
        if args.video is None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        tilt_index = FEATURE_NAMES.index("tilt")
        hip_vy_index = FEATURE_NAMES.index("hip_vy")
        frames = detected = 0
        peak_tilt = peak_hip_vy = -math.inf
        last_ms = -1
        previous_t = -math.inf
        first_t = None
        det = None
        frame_size = None
        previous_alarm = False
        alarm_events = 0

        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            started = time.monotonic()
            while True:
                ok, frame = cap.read()
                if not ok:
                    if args.video is None:
                        raise RuntimeError("The camera stopped delivering frames.")
                    if timestamps is not None and frames != len(timestamps):
                        raise RuntimeError(f"Decoded {frames} frames but found {len(timestamps)} timestamps.")
                    break
                if timestamps is not None:
                    if frames >= len(timestamps):
                        raise RuntimeError(f"No source timestamp for video frame {frames}.")
                    t = timestamps[frames]
                elif args.video is not None:
                    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                else:
                    t = time.monotonic() - started
                if not math.isfinite(t) or t < 0 or t < previous_t:
                    raise RuntimeError(f"Invalid timestamp at frame {frames}: {t!r}")
                if first_t is None:
                    first_t = t
                previous_t = t
                last_ms = max(round(t * 1000), last_ms + 1)

                preview = crop_4_3(frame).copy()
                size = (preview.shape[1], preview.shape[0])
                if det is None:
                    frame_size = size
                    det = FallDetector(FALL_MODEL, frame_size=frame_size)
                elif size != frame_size:
                    raise RuntimeError(f"Input frame size changed from {frame_size} to {size}.")
                rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)
                landmarks = landmark_array(result)
                prob, alarm = det.step(landmarks, t)
                if alarm and not previous_alarm:
                    alarm_events += 1
                    when = f"第 {frames} 幀，{t:.6f} 秒"
                    if args.video is not None and alarm_events == 1:
                        print(f"第一次警報：{when}", flush=True)
                    if alerts is not None:
                        label = f"影片測試（{args.video.name}）" if args.video else "即時攝影機"
                        alerts.notify(f"【{label}】偵測到疑似跌倒前兆。{when}")
                previous_alarm = alarm
                values = det.last["features"]
                tilt, hip_vy = values[tilt_index], values[hip_vy_index]
                if math.isfinite(tilt):
                    peak_tilt = max(peak_tilt, tilt)
                if math.isfinite(hip_vy):
                    peak_hip_vy = max(peak_hip_vy, hip_vy)
                frames += 1
                detected += bool(result.pose_landmarks)

                if not args.headless:
                    fps = frames / (time.monotonic() - started)
                    draw_preview(preview, landmarks, fps, tilt, hip_vy, prob, alarm)
                    cv2.imshow("Pose preview - Q to quit", preview)
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                        break
            elapsed = time.monotonic() - started
        if frames == 0:
            raise RuntimeError(f"No frames could be decoded: {source}")
        if args.video is not None and timestamps is None and frames > 1 and first_t == previous_t:
            raise RuntimeError("The video decoder returned no advancing timestamps (CAP_PROP_POS_MSEC).")
        print(f"Frames: {frames} | Person detected: {detected}/{frames} | Processing FPS: {frames / elapsed:.2f}")
        print(f"Alarm events: {alarm_events}")
        print(f"Max tilt: {peak_tilt:.2f} deg" if math.isfinite(peak_tilt) else "Max tilt: n/a")
        print(f"Max hip_vy: {peak_hip_vy:.2f} torso/s" if math.isfinite(peak_hip_vy) else "Max hip_vy: n/a")
    finally:
        cap.release()
        if alerts is not None:
            alerts.close()
        if not args.headless:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    source.add_argument("--video", type=Path, help="Video file; UP-Fall filenames use videos/timestamps.csv")
    parser.add_argument("--timestamps", type=Path, help="Override the source timestamps CSV for --video")
    parser.add_argument("--headless", action="store_true", help="Process a video without a preview window")
    parser.add_argument("--line", action="store_true", help="Send LINE push notifications on fall alarms")
    args = parser.parse_args()
    if args.headless and args.video is None:
        parser.error("--headless requires --video.")
    if args.timestamps is not None and args.video is None:
        parser.error("--timestamps requires --video.")
    if args.video is not None and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    run(args)


if __name__ == "__main__":
    main()
