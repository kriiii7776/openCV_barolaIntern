"""Live face, eye, and smile detector with adaptive image enhancement.

Run with a webcam:
    python face_eye_smile_detector.py
Press q or Escape to quit; press s to toggle preprocessing statistics.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Tuple, Union

import cv2
import numpy as np


Cascade = Any


def load_cascade(name: str) -> Cascade:
    """Load one of OpenCV's packaged Haar cascade XML files."""
    classifier = getattr(cv2, "CascadeClassifier", None)
    if classifier is None:
        raise RuntimeError(
            "This program requires the standard OpenCV 4.x build. "
            "Reinstall dependencies with: python -m pip install -r requirements.txt"
        )
    cascade_path = Path(cv2.data.haarcascades) / name
    cascade = classifier(str(cascade_path))
    if cascade.empty():
        raise RuntimeError(f"Could not load cascade: {cascade_path}")
    return cascade


def gray_world_balance(frame: np.ndarray) -> np.ndarray:
    """Correct mild colour casts while preserving natural channel contrast."""
    image = frame.astype(np.float32)
    means = image.mean(axis=(0, 1))
    target = float(means.mean())
    scales = np.clip(target / np.maximum(means, 1.0), 0.75, 1.35)
    return np.clip(image * scales, 0, 255).astype(np.uint8)


def enhance_for_detection(frame: np.ndarray, clahe: cv2.CLAHE) -> Tuple[np.ndarray, np.ndarray, float]:
    """Adapt colour and local contrast, returning display, gray image, brightness."""
    balanced = gray_world_balance(frame)
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    brightness = float(lightness.mean())

    # A dim frame benefits from stronger local contrast; bright frames need less.
    if brightness < 75:
        clahe.setClipLimit(3.5)
    elif brightness > 185:
        clahe.setClipLimit(1.5)
    else:
        clahe.setClipLimit(2.25)
    corrected_l = clahe.apply(lightness)
    enhanced = cv2.cvtColor(cv2.merge((corrected_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    return enhanced, gray, brightness


def put_label(image: np.ndarray, label: str, origin: Tuple[int, int], colour: Tuple[int, int, int]) -> None:
    cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(image, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)


def detect_features(
    image: np.ndarray,
    gray: np.ndarray,
    face_cascade: Cascade,
    eye_cascade: Cascade,
    smile_cascade: Cascade,
) -> int:
    """Draw detections in-place and return detected face count."""
    min_face = max(70, min(gray.shape[:2]) // 7)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.12, minNeighbors=5, minSize=(min_face, min_face)
    )

    for x, y, w, h in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (60, 220, 70), 2)
        put_label(image, "Face", (x, max(20, y - 8)), (60, 220, 70))

        face_gray = gray[y : y + h, x : x + w]
        # Eyes are normally in the upper face; this reduces mouth/nostril false positives.
        upper_face = face_gray[: int(h * 0.58), :]
        eyes = eye_cascade.detectMultiScale(
            upper_face, scaleFactor=1.11, minNeighbors=7, minSize=(max(18, w // 10), max(18, h // 12))
        )
        for ex, ey, ew, eh in eyes[:2]:
            cv2.rectangle(image, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 190, 0), 2)
            put_label(image, "Eye", (x + ex, y + ey - 5), (255, 190, 0))

        # Haar smiles work best on the lower 55% of a face ROI.
        mouth_y = int(h * 0.43)
        mouth_gray = face_gray[mouth_y:, :]
        smiles = smile_cascade.detectMultiScale(
            mouth_gray, scaleFactor=1.25, minNeighbors=18, minSize=(max(30, w // 4), max(15, h // 10))
        )
        if len(smiles):
            sx, sy, sw, sh = max(smiles, key=lambda rect: rect[2] * rect[3])
            cv2.rectangle(image, (x + sx, y + mouth_y + sy), (x + sx + sw, y + mouth_y + sy + sh), (50, 80, 255), 2)
            put_label(image, "Smile", (x + sx, y + mouth_y + sy - 5), (50, 80, 255))
    return len(faces)


def parse_source(value: str) -> Union[int, str]:
    return int(value) if value.isdigit() else value


def main() -> int:
    parser = argparse.ArgumentParser(description="Live face, eye, and smile detection with adaptive enhancement.")
    parser.add_argument("--source", default="0", help="Camera index (default: 0) or video file/stream URL.")
    parser.add_argument("--width", type=int, default=960, help="Requested capture width (default: 960).")
    parser.add_argument("--height", type=int, default=540, help="Requested capture height (default: 540).")
    parser.add_argument("--no-enhance", action="store_true", help="Disable automatic colour and contrast adjustment.")
    args = parser.parse_args()

    capture = cv2.VideoCapture(parse_source(args.source))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not capture.isOpened():
        print(f"Unable to open video source: {args.source}", file=sys.stderr)
        return 1

    face_cascade = load_cascade("haarcascade_frontalface_default.xml")
    eye_cascade = load_cascade("haarcascade_eye.xml")
    smile_cascade = load_cascade("haarcascade_smile.xml")
    clahe = cv2.createCLAHE(clipLimit=2.25, tileGridSize=(8, 8))
    show_stats = True
    last_time = time.perf_counter()
    fps = 0.0

    print("Running detection. Press q/Esc to quit; s toggles status text.")
    while True:
        ok, frame = capture.read()
        if not ok:
            print("Video stream ended or a frame could not be read.", file=sys.stderr)
            break
        if args.no_enhance:
            output = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean())
        else:
            output, gray, brightness = enhance_for_detection(frame, clahe)

        faces = detect_features(output, gray, face_cascade, eye_cascade, smile_cascade)
        now = time.perf_counter()
        instantaneous_fps = 1.0 / max(now - last_time, 1e-6)
        fps = instantaneous_fps if fps == 0 else (fps * 0.9 + instantaneous_fps * 0.1)
        last_time = now
        if show_stats:
            mode = "adaptive colour + CLAHE" if not args.no_enhance else "raw frame"
            cv2.rectangle(output, (8, 8), (420, 68), (0, 0, 0), -1)
            cv2.putText(output, f"{fps:.1f} FPS | Faces: {faces} | Light: {brightness:.0f}", (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(output, mode, (16, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
        cv2.imshow("Face, Eye & Smile Detection", output)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            show_stats = not show_stats

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
