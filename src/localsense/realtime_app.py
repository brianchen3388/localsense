from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .camera import open_camera
from .focus_core import (
    DEFAULT_MODEL,
    SCORE_KEYS,
    STATE_COLORS,
    WORK_MODES,
    analyze_face,
    apply_focus_mode,
    apply_tired_gate,
    clamp,
    history_sample,
    self_check as core_self_check,
)


PANEL_WIDTH = 360
HISTORY_WIDTH = 520


def draw_bar(panel: np.ndarray, label: str, value: float, y: int) -> None:
    x, width, height = 20, PANEL_WIDTH - 40, 14
    cv2.putText(panel, f"{label}: {value:5.1f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (x, y + 8), (x + width, y + 8 + height), (70, 70, 70), -1)
    color = (0, 190, 0) if value >= 70 else (0, 180, 230) if value >= 40 else (0, 80, 230)
    cv2.rectangle(panel, (x, y + 8), (x + int(width * clamp(value) / 100), y + 8 + height), color, -1)


def draw_history_panel(history: Sequence[dict[str, object]], height: int) -> np.ndarray:
    panel = np.full((height, HISTORY_WIDTH, 3), 28, dtype=np.uint8)
    cv2.putText(panel, "Score history", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)

    samples = list(history)
    chart_x, chart_y, chart_w, chart_h = 48, 56, HISTORY_WIDTH - 76, 220
    cv2.rectangle(panel, (chart_x, chart_y), (chart_x + chart_w, chart_y + chart_h), (80, 80, 80), 1)
    for value in (0, 50, 100):
        y = chart_y + chart_h - int(chart_h * value / 100)
        cv2.line(panel, (chart_x, y), (chart_x + chart_w, y), (50, 50, 50), 1)
        cv2.putText(panel, str(value), (12, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)

    if len(samples) > 1:
        for key, _, color in SCORE_KEYS:
            points = []
            for index, sample in enumerate(samples):
                x = chart_x + int(index * chart_w / (len(samples) - 1))
                score = float(sample["scores"][key])
                y = chart_y + chart_h - int(chart_h * clamp(score) / 100)
                points.append((x, y))
            cv2.polylines(panel, [np.array(points, dtype=np.int32)], False, color, 1, cv2.LINE_AA)

    for index, (_, label, color) in enumerate(SCORE_KEYS):
        x = 20 + (index % 2) * 240
        y = 308 + (index // 2) * 22
        cv2.line(panel, (x, y - 5), (x + 24, y - 5), color, 2)
        cv2.putText(panel, label, (x + 32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    cv2.putText(panel, "State timeline", (20, 408), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    line_x, line_y, line_w, line_h = 20, 426, HISTORY_WIDTH - 40, 22
    cv2.rectangle(panel, (line_x, line_y), (line_x + line_w, line_y + line_h), (80, 80, 80), 1)
    if samples:
        for index, sample in enumerate(samples):
            x1 = line_x + int(index * line_w / len(samples))
            x2 = line_x + int((index + 1) * line_w / len(samples))
            color = STATE_COLORS.get(str(sample["state"]), (120, 120, 120))
            cv2.rectangle(panel, (x1, line_y + 1), (max(x1 + 1, x2), line_y + line_h - 1), color, -1)
        cv2.putText(panel, str(samples[-1]["state"]), (20, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)

    return panel


def draw_status(
    frame: np.ndarray,
    status: dict[str, object] | None,
    fps: float,
    history: Sequence[dict[str, object]],
) -> np.ndarray:
    height = frame.shape[0]
    panel = np.full((height, PANEL_WIDTH, 3), 28, dtype=np.uint8)
    lines = [f"FPS: {fps:.1f}"]
    if status is None:
        lines.append("Face: not found")
        cv2.putText(panel, "LocalSense", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        draw_bar(panel, "face_score", 0.0, 72)
    else:
        x1, y1, x2, y2 = status["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(panel, "LocalSense", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, f"expression: {status['expression']}", (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        for label, key, y in [
            ("attention_score", "attention_score", 92),
            ("eye_open_score", "eye_open_score", 132),
            ("gaze_center_score", "gaze_center_score", 172),
            ("head_mode_score", "head_mode_score", 212),
            ("mouth_open_score", "mouth_open_score", 252),
            ("smile_score", "smile_score", 292),
            ("brow_tension_score", "brow_tension_score", 332),
        ]:
            draw_bar(panel, label, float(status[key]), y)

        lines.extend(
            [
                f"gaze={status['gaze']} head={status['head']} eyes={status['eyes']}",
                f"pitch/yaw/roll={status['pitch']:.1f}/{status['yaw']:.1f}/{status['roll']:.1f}",
                f"ear={status['ear']:.2f} jaw={status['jaw_open']:.2f} closed={status['eyes_closed_ms']:.0f}ms",
            ]
        )

    for index, line in enumerate(lines):
        cv2.putText(frame, line, (12, 28 + 22 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack((frame, panel, draw_history_panel(history, height)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run realtime face and expression analysis.")
    parser.add_argument("--camera", type=int, default=0, help="camera index, default: 0")
    parser.add_argument("--interval-ms", type=int, default=50, help="frame interval, default: 50")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Face Landmarker .task model path")
    parser.add_argument("--history-size", type=int, default=240, help="history samples kept in the chart")
    parser.add_argument("--tired-ms", type=int, default=800, help="closed-eye duration before tired-like")
    parser.add_argument("--mode", choices=sorted(WORK_MODES), default="computer", help="focus mode")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames, default: run forever")
    parser.add_argument("--no-window", action="store_true", help="print status without opening a window")
    parser.add_argument("--self-check", action="store_true", help="run pure-logic checks and exit")
    args = parser.parse_args()

    if args.self_check:
        return core_self_check()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Missing model file: {model_path}", file=sys.stderr)
        return 1

    camera = open_camera(args.camera)
    if not camera.isOpened():
        print(f"Cannot open camera {args.camera}.", file=sys.stderr)
        return 1

    vision = mp.tasks.vision
    face_landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
        )
    )
    drawing = vision.drawing_utils
    connections = vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
    interval = max(1, args.interval_ms) / 1000
    history: deque[dict[str, object]] = deque(maxlen=max(2, args.history_size))
    eyes_closed_since: float | None = None
    frames = 0
    last_time = time.perf_counter()

    try:
        while True:
            started = time.perf_counter()
            ok, frame = camera.read()
            if not ok:
                print("Camera opened, but no frame was captured.", file=sys.stderr)
                return 1

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = face_landmarker.detect_for_video(image, int(time.perf_counter() * 1000))
            status = None

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                blendshapes = result.face_blendshapes[0] if result.face_blendshapes else None
                height, width = frame.shape[:2]
                status = analyze_face(landmarks, width, height, blendshapes)
                drawing.draw_landmarks(
                    image=frame,
                    landmark_list=landmarks,
                    connections=connections,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=drawing.DrawingSpec(color=(0, 220, 0), thickness=1),
                )

            now = time.perf_counter()
            fps = 1 / max(0.001, now - last_time)
            last_time = now
            eyes_closed_since = apply_tired_gate(status, now, eyes_closed_since, max(1, args.tired_ms))
            apply_focus_mode(status, args.mode)
            history.append(history_sample(status, now))
            display = draw_status(frame, status, fps, history)

            frames += 1
            if args.no_window:
                print(status if status is not None else {"face": "not found"})
            else:
                cv2.imshow("LocalSense realtime face", display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.max_frames and frames >= args.max_frames:
                break

            elapsed = time.perf_counter() - started
            if elapsed < interval:
                time.sleep(interval - elapsed)
    finally:
        face_landmarker.close()
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
