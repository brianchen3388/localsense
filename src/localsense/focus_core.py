from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
RIGHT_IRIS = (468, 469, 470, 471, 472)
LEFT_IRIS = (473, 474, 475, 476, 477)
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task"
SCORE_KEYS = (
    ("attention_score", "attention", (60, 220, 60)),
    ("eye_open_score", "eye_open", (80, 190, 255)),
    ("gaze_center_score", "gaze_center", (255, 190, 70)),
    ("gaze_mode_score", "gaze_mode", (255, 220, 90)),
    ("head_mode_score", "head_mode", (255, 120, 120)),
    ("mouth_open_score", "mouth_open", (120, 120, 255)),
    ("smile_score", "smile", (220, 120, 255)),
    ("brow_tension_score", "brow_tension", (120, 255, 220)),
)
WORK_MODES = {"computer", "paper", "mixed"}
STATE_COLORS = {
    "neutral": (70, 200, 70),
    "smile-like": (220, 120, 255),
    "tired-like": (0, 165, 255),
    "looking-away": (0, 80, 230),
    "mouth-open": (255, 180, 80),
    "frown-like": (160, 100, 255),
    "no-face": (90, 90, 90),
}


def point(landmarks: Sequence[object], index: int, width: int, height: int) -> np.ndarray:
    lm = landmarks[index]
    return np.array([lm.x * width, lm.y * height], dtype=np.float64)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(max(low, min(high, value)))


def score_from_abs(value: float, limit: float) -> float:
    return clamp(100.0 * (1.0 - abs(value) / limit))


def score_from_range(value: float, low: float, high: float) -> float:
    return clamp(100.0 * (value - low) / (high - low))


def eye_aspect_ratio(landmarks: Sequence[object], eye: Sequence[int], width: int, height: int) -> float:
    p = [point(landmarks, index, width, height) for index in eye]
    vertical = distance(p[1], p[5]) + distance(p[2], p[4])
    horizontal = distance(p[0], p[3])
    return vertical / (2.0 * horizontal) if horizontal else 0.0


def face_box(landmarks: Sequence[object], width: int, height: int) -> tuple[int, int, int, int]:
    xs = [lm.x * width for lm in landmarks]
    ys = [lm.y * height for lm in landmarks]
    x1, x2 = int(max(0, min(xs))), int(min(width - 1, max(xs)))
    y1, y2 = int(max(0, min(ys))), int(min(height - 1, max(ys)))
    return x1, y1, x2, y2


def iris_ratio(
    landmarks: Sequence[object],
    iris: Sequence[int],
    left_corner: int,
    right_corner: int,
    width: int,
    height: int,
) -> float | None:
    if len(landmarks) <= max(iris):
        return None
    center = np.mean([point(landmarks, index, width, height) for index in iris], axis=0)
    left = point(landmarks, left_corner, width, height)
    right = point(landmarks, right_corner, width, height)
    eye_min, eye_max = sorted((left[0], right[0]))
    span = eye_max - eye_min
    return float((center[0] - eye_min) / span) if span else None


def iris_y_ratio(
    landmarks: Sequence[object],
    iris: Sequence[int],
    upper_lid: Sequence[int],
    lower_lid: Sequence[int],
    width: int,
    height: int,
) -> float | None:
    if len(landmarks) <= max(iris):
        return None
    center_y = float(np.mean([point(landmarks, index, width, height)[1] for index in iris]))
    upper_y = float(np.mean([point(landmarks, index, width, height)[1] for index in upper_lid]))
    lower_y = float(np.mean([point(landmarks, index, width, height)[1] for index in lower_lid]))
    top, bottom = sorted((upper_y, lower_y))
    span = bottom - top
    return (center_y - top) / span if span else None


def average_iris_ratio(landmarks: Sequence[object], width: int, height: int) -> float | None:
    ratios = [
        iris_ratio(landmarks, RIGHT_IRIS, 33, 133, width, height),
        iris_ratio(landmarks, LEFT_IRIS, 362, 263, width, height),
    ]
    ratios = [ratio for ratio in ratios if ratio is not None]
    return sum(ratios) / len(ratios) if ratios else None


def average_iris_y_ratio(landmarks: Sequence[object], width: int, height: int) -> float | None:
    ratios = [
        iris_y_ratio(landmarks, RIGHT_IRIS, (160, 158), (153, 144), width, height),
        iris_y_ratio(landmarks, LEFT_IRIS, (385, 387), (373, 380), width, height),
    ]
    ratios = [ratio for ratio in ratios if ratio is not None]
    return sum(ratios) / len(ratios) if ratios else None


def gaze_label(ratio: float | None) -> str:
    if ratio is None:
        return "unknown"
    if ratio < 0.42:
        return "left"
    if ratio > 0.58:
        return "right"
    return "center"


def gaze_vertical_label(ratio: float | None) -> str:
    if ratio is None:
        return "unknown"
    if ratio < 0.42:
        return "up"
    if ratio > 0.58:
        return "down"
    return "center"


def pose_angle(value: float) -> float:
    if value > 90:
        return value - 180
    if value < -90:
        return value + 180
    return value


def head_pose(landmarks: Sequence[object], width: int, height: int) -> tuple[str, float, float, float]:
    image_points = np.array(
        [
            point(landmarks, 1, width, height),
            point(landmarks, 152, width, height),
            point(landmarks, 33, width, height),
            point(landmarks, 263, width, height),
            point(landmarks, 61, width, height),
            point(landmarks, 291, width, height),
        ],
        dtype=np.float64,
    )
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0),
        ],
        dtype=np.float64,
    )
    camera_matrix = np.array(
        [[width, 0.0, width / 2], [0.0, width, height / 2], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ok, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return "unknown", 0.0, 0.0, 0.0

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, *_ = cv2.RQDecomp3x3(rotation_matrix)
    pitch, yaw, roll = (pose_angle(float(value)) for value in angles)

    if yaw < -12:
        label = "left"
    elif yaw > 12:
        label = "right"
    elif pitch < -12:
        label = "down"
    elif pitch > 12:
        label = "up"
    else:
        label = "forward"

    return label, pitch, yaw, roll


def blend_scores(blendshapes: Sequence[object] | None) -> dict[str, float]:
    return {item.category_name: float(item.score) for item in blendshapes or []}


def is_looking_away(gaze: str, gaze_center_score: float, head_forward_score: float) -> bool:
    return gaze in {"left", "right"} and gaze_center_score < 60 and head_forward_score < 80


def head_score_for_mode(status: dict[str, object], mode: str) -> float:
    pitch = float(status["pitch"])
    yaw = float(status["yaw"])
    roll = float(status["roll"])
    if mode == "paper":
        return min(score_from_abs(pitch + 25.0, 35.0), score_from_abs(yaw, 35.0), score_from_abs(roll, 25.0))
    if mode == "mixed":
        pitch_score = 100.0 if pitch <= 12.0 else score_from_abs(pitch - 12.0, 25.0)
        return min(pitch_score, score_from_abs(yaw, 35.0), score_from_abs(roll, 25.0))
    return float(status["head_forward_score"])


def gaze_score_for_mode(status: dict[str, object], mode: str) -> float:
    if mode == "paper":
        return clamp(float(status.get("gaze_down_score", 0.0)) * 0.75 + float(status["gaze_center_score"]) * 0.25)
    return float(status["gaze_center_score"])


def apply_focus_mode(status: dict[str, object] | None, mode: str) -> None:
    if status is None:
        return
    mode = mode if mode in WORK_MODES else "computer"
    head_mode_score = head_score_for_mode(status, mode)
    gaze_mode_score = gaze_score_for_mode(status, mode)
    status["focus_mode"] = mode
    status["head_mode_score"] = head_mode_score
    status["gaze_mode_score"] = gaze_mode_score
    status["attention_score"] = clamp(
        gaze_mode_score * 0.38
        + float(status["eye_open_score"]) * 0.34
        + head_mode_score * 0.18
        + (100.0 - float(status["mouth_open_score"])) * 0.04
        + (100.0 - float(status["brow_tension_score"])) * 0.04
        + (100.0 - float(status["smile_score"])) * 0.02
    )


def apply_tired_gate(
    status: dict[str, object] | None,
    now: float,
    eyes_closed_since: float | None,
    tired_ms: int,
) -> float | None:
    if status is None or status["eyes"] != "closed":
        if status is not None:
            status["eyes_closed_ms"] = 0.0
        return None

    if eyes_closed_since is None:
        eyes_closed_since = now

    closed_ms = (now - eyes_closed_since) * 1000
    status["eyes_closed_ms"] = closed_ms
    if closed_ms >= tired_ms:
        status["expression"] = "tired-like"
    return eyes_closed_since


def analyze_face(
    landmarks: Sequence[object],
    width: int,
    height: int,
    blendshapes: Sequence[object] | None = None,
) -> dict[str, object]:
    x1, y1, x2, y2 = face_box(landmarks, width, height)
    face_width = max(1, x2 - x1)
    face_height = max(1, y2 - y1)
    blend = blend_scores(blendshapes)

    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, width, height)
    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, width, height)
    ear = (left_ear + right_ear) / 2
    blink = (blend.get("eyeBlinkLeft", 0.0) + blend.get("eyeBlinkRight", 0.0)) / 2
    eyes = "closed" if ear < 0.18 or blink > 0.55 else "open"

    mouth_width = distance(point(landmarks, 61, width, height), point(landmarks, 291, width, height))
    mouth_open_ratio = distance(point(landmarks, 13, width, height), point(landmarks, 14, width, height)) / max(1.0, mouth_width)
    mouth = "open" if mouth_open_ratio > 0.24 or blend.get("jawOpen", 0.0) > 0.35 else "closed"

    lip_center_y = (point(landmarks, 13, width, height)[1] + point(landmarks, 14, width, height)[1]) / 2
    corner_y = (point(landmarks, 61, width, height)[1] + point(landmarks, 291, width, height)[1]) / 2
    smile_score = mouth_width / face_width + max(0.0, (lip_center_y - corner_y) / face_height)
    smile = (blend.get("mouthSmileLeft", 0.0) + blend.get("mouthSmileRight", 0.0)) / 2
    jaw_open = blend.get("jawOpen", 0.0)
    brow_down = (blend.get("browDownLeft", 0.0) + blend.get("browDownRight", 0.0)) / 2

    gaze_ratio = average_iris_ratio(landmarks, width, height)
    gaze_y_ratio = average_iris_y_ratio(landmarks, width, height)
    gaze = gaze_label(gaze_ratio)
    gaze_vertical = gaze_vertical_label(gaze_y_ratio)
    head, pitch, yaw, roll = head_pose(landmarks, width, height)
    eye_open_score = min(score_from_range(ear, 0.16, 0.30), clamp(100.0 * (1.0 - blink)))
    gaze_center_score = 0.0 if gaze_ratio is None else score_from_abs(gaze_ratio - 0.5, 0.22)
    gaze_down_score = 0.0 if gaze_y_ratio is None else score_from_abs(gaze_y_ratio - 0.68, 0.26)
    head_forward_score = min(score_from_abs(pitch, 25.0), score_from_abs(yaw, 35.0), score_from_abs(roll, 25.0))
    mouth_open_score = clamp(max(mouth_open_ratio / 0.35, jaw_open / 0.7) * 100.0)
    smile_value = clamp(max((smile_score - 0.30) / 0.20, smile / 0.5) * 100.0)
    brow_tension_score = clamp(brow_down / 0.5 * 100.0)

    if is_looking_away(gaze, gaze_center_score, head_forward_score):
        expression = "looking-away"
    elif smile_score > 0.42 or smile > 0.35:
        expression = "smile-like"
    elif brow_down > 0.35:
        expression = "frown-like"
    elif mouth == "open":
        expression = "mouth-open"
    else:
        expression = "neutral"

    return {
        "box": (x1, y1, x2, y2),
        "eyes": eyes,
        "ear": ear,
        "mouth": mouth,
        "mouth_open_ratio": mouth_open_ratio,
        "gaze": gaze,
        "gaze_ratio": gaze_ratio,
        "gaze_vertical": gaze_vertical,
        "gaze_vertical_ratio": gaze_y_ratio,
        "head": head,
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "smile": smile,
        "jaw_open": jaw_open,
        "brow_down": brow_down,
        "attention_score": 0.0,
        "eye_open_score": eye_open_score,
        "gaze_center_score": gaze_center_score,
        "gaze_down_score": gaze_down_score,
        "gaze_mode_score": gaze_center_score,
        "head_forward_score": head_forward_score,
        "head_mode_score": head_forward_score,
        "mouth_open_score": mouth_open_score,
        "smile_score": smile_value,
        "brow_tension_score": brow_tension_score,
        "focus_mode": "computer",
        "eyes_closed_ms": 0.0,
        "expression": expression,
    }


def history_sample(status: dict[str, object] | None, timestamp: float) -> dict[str, object]:
    return {
        "time": timestamp,
        "state": str(status["expression"]) if status else "no-face",
        "scores": {key: float(status[key]) if status else 0.0 for key, _, _ in SCORE_KEYS},
    }


def self_check() -> int:
    class Landmark:
        def __init__(self, x: float, y: float) -> None:
            self.x = x
            self.y = y

    landmarks = [Landmark(0.0, 0.0) for _ in range(478)]
    for index, x, y in [
        (33, 0.30, 0.50),
        (133, 0.40, 0.50),
        (160, 0.33, 0.46),
        (158, 0.37, 0.46),
        (153, 0.37, 0.54),
        (144, 0.33, 0.54),
    ]:
        landmarks[index] = Landmark(x, y)

    assert eye_aspect_ratio(landmarks, RIGHT_EYE, 640, 480) > 0.3
    for index in RIGHT_IRIS:
        landmarks[index] = Landmark(0.35, 0.53)
    assert gaze_vertical_label(iris_y_ratio(landmarks, RIGHT_IRIS, (160, 158), (153, 144), 640, 480)) == "down"
    for index in (160, 158, 153, 144):
        landmarks[index] = Landmark(landmarks[index].x, 0.50)
    assert eye_aspect_ratio(landmarks, RIGHT_EYE, 640, 480) < 0.05
    assert score_from_abs(0.0, 10.0) == 100.0
    assert score_from_abs(10.0, 10.0) == 0.0
    assert not is_looking_away("center", 90.0, 30.0)
    assert is_looking_away("left", 40.0, 50.0)
    assert history_sample(None, 0.0)["state"] == "no-face"
    assert len(history_sample(None, 0.0)["scores"]) == len(SCORE_KEYS)
    focus_status = {
        "pitch": 0.0,
        "yaw": 0.0,
        "roll": 0.0,
        "head_forward_score": 100.0,
        "gaze_center_score": 100.0,
        "gaze_down_score": 100.0,
        "eye_open_score": 100.0,
        "mouth_open_score": 0.0,
        "brow_tension_score": 0.0,
        "smile_score": 0.0,
    }
    apply_focus_mode(focus_status, "computer")
    assert focus_status["attention_score"] == 100.0
    focus_status["gaze_center_score"] = 0.0
    apply_focus_mode(focus_status, "computer")
    assert focus_status["attention_score"] < 70.0
    focus_status["pitch"] = -25.0
    apply_focus_mode(focus_status, "paper")
    assert focus_status["head_mode_score"] == 100.0
    focus_status["gaze_down_score"] = 0.0
    apply_focus_mode(focus_status, "paper")
    assert focus_status["attention_score"] < 75.0
    status = {"eyes": "closed", "expression": "neutral"}
    closed_since = apply_tired_gate(status, 1.0, None, 800)
    assert status["expression"] == "neutral"
    apply_tired_gate(status, 1.9, closed_since, 800)
    assert status["expression"] == "tired-like"
    print("self-check passed")
    return 0
