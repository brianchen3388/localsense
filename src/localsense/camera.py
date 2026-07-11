from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2


def open_camera(index: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else 0
    return cv2.VideoCapture(index, backend)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture one frame from the webcam.")
    parser.add_argument("--camera", type=int, default=0, help="camera index, default: 0")
    parser.add_argument("--out", default="captures", help="output directory")
    parser.add_argument("--show", action="store_true", help="show the captured frame")
    args = parser.parse_args()

    camera = open_camera(args.camera)
    if not camera.isOpened():
        print(f"Cannot open camera {args.camera}.", file=sys.stderr)
        return 1

    frame = None
    ok = False
    for _ in range(10):
        ok, frame = camera.read()
        if not ok:
            break

    camera.release()

    if not ok or frame is None:
        print("Camera opened, but no frame was captured.", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"camera_{datetime.now():%Y%m%d_%H%M%S}.jpg"

    if not cv2.imwrite(str(path), frame):
        print(f"Failed to write image: {path}", file=sys.stderr)
        return 1

    print(path.resolve())

    if args.show:
        cv2.imshow("LocalSense capture", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
