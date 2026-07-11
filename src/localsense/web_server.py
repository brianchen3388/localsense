from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import mediapipe as mp

from .camera import open_camera
from .focus_core import (
    DEFAULT_MODEL,
    SCORE_KEYS,
    STATE_COLORS,
    WORK_MODES,
    analyze_face,
    apply_focus_mode,
    apply_tired_gate,
    history_sample,
)


STATIC_DIR = Path(__file__).resolve().parents[1] / "app"


MIME_MAP = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


def guess_mime(path: Path) -> str:
    return MIME_MAP.get(path.suffix.lower(), mimetypes.guess_type(str(path))[0] or "application/octet-stream")


def serve_static(handler: BaseHTTPRequestHandler, url_path: str) -> bool:
    """Serve a static file from STATIC_DIR. Returns True when a file was served."""
    clean = url_path.lstrip("/")
    if not clean:
        clean = "index.html"
    static_root = STATIC_DIR.resolve()
    file_path = (static_root / clean).resolve()
    try:
        file_path.relative_to(static_root)
    except ValueError:
        return False
    if not file_path.is_file():
        return False
    handler.send_response(200)
    handler.send_header("Content-Type", guess_mime(file_path))
    handler.send_header("Cache-Control", "no-cache")
    handler.end_headers()
    handler.wfile.write(file_path.read_bytes())
    return True


def bgr_hex(color: tuple[int, int, int]) -> str:
    b, g, r = color
    return f"#{r:02x}{g:02x}{b:02x}"


def focus_label(score: float) -> tuple[str, str]:
    if score >= 75:
        return "Focused", "You were strongly engaged."
    if score >= 55:
        return "Slightly unfocused", "Your attention dipped but stayed recoverable."
    return "Unfocused", "Your eyes, gaze, or posture moved away from the selected work mode."


def analyze_session(samples: list[dict[str, object]]) -> dict[str, object]:
    if not samples:
        return {"overallAttention": 0.0, "focusedPercent": 0.0, "durationSeconds": 0.0, "segments": []}

    first = float(samples[0]["time"])
    last = float(samples[-1]["time"])
    scores = [float(sample["scores"]["attention_score"]) for sample in samples]
    overall = sum(scores) / len(scores)
    focused_percent = sum(1 for score in scores if score >= 75) * 100 / len(scores)

    windows: list[dict[str, object]] = []
    window_seconds = 10.0
    bucket_start = 0.0
    bucket_scores: list[float] = []
    for sample, score in zip(samples, scores):
        offset = float(sample["time"]) - first
        while offset >= bucket_start + window_seconds and bucket_scores:
            avg = sum(bucket_scores) / len(bucket_scores)
            label, note = focus_label(avg)
            windows.append({"start": round(bucket_start), "end": round(bucket_start + window_seconds), "label": label, "note": note, "averageAttention": avg})
            bucket_start += window_seconds
            bucket_scores = []
        bucket_scores.append(score)
    if bucket_scores:
        avg = sum(bucket_scores) / len(bucket_scores)
        label, note = focus_label(avg)
        windows.append({"start": round(bucket_start), "end": round(last - first), "label": label, "note": note, "averageAttention": avg})

    segments: list[dict[str, object]] = []
    for window in windows:
        if segments and segments[-1]["label"] == window["label"]:
            old_duration = float(segments[-1]["end"]) - float(segments[-1]["start"])
            new_duration = float(window["end"]) - float(window["start"])
            total = max(1.0, old_duration + new_duration)
            segments[-1]["averageAttention"] = (
                float(segments[-1]["averageAttention"]) * old_duration + float(window["averageAttention"]) * new_duration
            ) / total
            segments[-1]["end"] = window["end"]
        else:
            segments.append(window)
    return {
        "overallAttention": overall,
        "focusedPercent": focused_percent,
        "durationSeconds": max(0.0, last - first),
        "segments": segments,
    }


def compressed_history(samples: list[dict[str, object]], buckets: int = 20) -> list[dict[str, object]]:
    if len(samples) <= buckets:
        return samples

    first = float(samples[0]["time"])
    last = float(samples[-1]["time"])
    duration = last - first
    if duration <= 0:
        return samples[-buckets:]

    groups: list[list[dict[str, object]]] = [[] for _ in range(buckets)]
    for sample in samples:
        offset = float(sample["time"]) - first
        index = min(buckets - 1, int(offset / duration * buckets))
        groups[index].append(sample)

    result: list[dict[str, object]] = []
    for index, group in enumerate(groups):
        if not group:
            continue
        scores = {
            key: sum(float(sample["scores"][key]) for sample in group) / len(group)
            for key, _, _ in SCORE_KEYS
        }
        result.append(
            {
                "time": first + duration * (index + 0.5) / buckets,
                "elapsed": duration * (index + 0.5) / buckets,
                "state": Counter(str(sample["state"]) for sample in group).most_common(1)[0][0],
                "scores": scores,
            }
        )
    return result


class FaceWorker:
    def __init__(self, camera: int, model: Path, interval_ms: int, history_size: int, tired_ms: int, mode: str) -> None:
        self.camera = camera
        self.model = model
        self.interval = max(1, interval_ms) / 1000
        self.history: deque[dict[str, object]] = deque(maxlen=max(2, history_size))
        self.samples: list[dict[str, object]] = []
        self.tired_ms = max(1, tired_ms)
        self.mode = mode if mode in WORK_MODES else "computer"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.frame: bytes | None = None
        self.status: dict[str, object] | None = None
        self.fps = 0.0
        self.error: str | None = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def snapshot(self) -> dict[str, object]:
        with self.lock:
            return {
                "running": not self.stop.is_set() and self.error is None,
                "mode": self.mode,
                "fps": self.fps,
                "status": self.status,
                "history": list(self.history),
                "error": self.error,
                "scoreKeys": [{"key": k, "label": label, "color": bgr_hex(color)} for k, label, color in SCORE_KEYS],
                "stateColors": {state: bgr_hex(color) for state, color in STATE_COLORS.items()},
            }

    def latest_frame(self) -> bytes | None:
        with self.lock:
            return self.frame

    def all_samples(self) -> list[dict[str, object]]:
        with self.lock:
            return list(self.samples)

    def run(self) -> None:
        camera = open_camera(self.camera)
        if not camera.isOpened():
            self.error = f"Cannot open camera {self.camera}."
            return

        vision = mp.tasks.vision
        face_landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model)),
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
        last_time = time.perf_counter()
        eyes_closed_since: float | None = None

        try:
            while not self.stop.is_set():
                started = time.perf_counter()
                ok, frame = camera.read()
                if not ok:
                    self.error = "Camera opened, but no frame was captured."
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    int(time.perf_counter() * 1000),
                )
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
                eyes_closed_since = apply_tired_gate(status, now, eyes_closed_since, self.tired_ms)
                apply_focus_mode(status, self.mode)
                fps = 1 / max(0.001, now - last_time)
                last_time = now
                sample = history_sample(status, now)

                if status:
                    cv2.putText(
                        frame,
                        f"{status['expression']}  attention={status['attention_score']:.1f}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    with self.lock:
                        self.frame = jpg.tobytes()
                        self.status = status
                        self.fps = fps
                        self.history.append(sample)
                        self.samples.append(sample)

                elapsed = time.perf_counter() - started
                if elapsed < self.interval:
                    time.sleep(self.interval - elapsed)
        finally:
            face_landmarker.close()
            camera.release()


class AppState:
    def __init__(self, camera: int, model: Path, interval_ms: int, history_size: int, tired_ms: int) -> None:
        self.camera = camera
        self.model = model
        self.interval_ms = interval_ms
        self.history_size = history_size
        self.tired_ms = tired_ms
        self.worker: FaceWorker | None = None
        self.last_analysis: dict[str, object] | None = None
        self.last_history: list[dict[str, object]] = []
        self.lock = threading.Lock()

    def start(self, mode: str) -> dict[str, object]:
        with self.lock:
            if self.worker is not None:
                self.worker.stop.set()
                self.worker.thread.join(timeout=3)
            self.last_analysis = None
            self.last_history = []
            self.worker = FaceWorker(self.camera, self.model, self.interval_ms, self.history_size, self.tired_ms, mode)
            self.worker.start()
            return self.snapshot()

    def stop(self) -> dict[str, object]:
        with self.lock:
            worker = self.worker
            self.worker = None
        if worker is None:
            return {"analysis": self.last_analysis, "history": self.last_history}
        worker.stop.set()
        worker.thread.join(timeout=3)
        samples = worker.all_samples()
        self.last_history = compressed_history(samples)
        self.last_analysis = analyze_session(samples)
        return {"analysis": self.last_analysis, "history": self.last_history}

    def snapshot(self) -> dict[str, object]:
        worker = self.worker
        base = {
            "running": False,
            "mode": "computer",
            "fps": 0.0,
            "status": None,
            "history": self.last_history,
            "error": None,
            "analysis": self.last_analysis,
            "scoreKeys": [{"key": k, "label": label, "color": bgr_hex(color)} for k, label, color in SCORE_KEYS],
            "stateColors": {state: bgr_hex(color) for state, color in STATE_COLORS.items()},
        }
        if worker is None:
            return base
        data = worker.snapshot()
        data["analysis"] = self.last_analysis
        return data

    def frame(self) -> bytes | None:
        worker = self.worker
        return worker.latest_frame() if worker else None

    def interval(self) -> float:
        worker = self.worker
        return worker.interval if worker else 0.05

    def running(self) -> bool:
        worker = self.worker
        return worker is not None and not worker.stop.is_set()


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def read_json(handler: BaseHTTPRequestHandler) -> dict[str, object]:
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if not length:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, data: dict[str, object]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/metrics":
                self.send_json(state.snapshot())
            elif path == "/video":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                while state.running():
                    frame = state.frame()
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    try:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        time.sleep(state.interval())
                    except (BrokenPipeError, ConnectionResetError):
                        break
            elif serve_static(self, path):
                return
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/start":
                data = read_json(self)
                mode = str(data.get("mode", "computer"))
                self.send_json(state.start(mode))
            elif path == "/stop":
                self.send_json(state.stop())
            else:
                self.send_error(404)

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LocalSense in a local web page.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--interval-ms", type=int, default=50)
    parser.add_argument("--history-size", type=int, default=240)
    parser.add_argument("--tired-ms", type=int, default=800)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    args = parser.parse_args()

    model = Path(args.model)
    if not model.exists():
        print(f"Missing model file: {model}", file=sys.stderr)
        return 1

    state = AppState(args.camera, model, args.interval_ms, args.history_size, args.tired_ms)
    server = ReusableHTTPServer((args.host, args.port), make_handler(state))
    print(f"http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
