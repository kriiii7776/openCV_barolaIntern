"""Browser-accessible real-time detection stream.

Run: python app.py
Then open http://127.0.0.1:5000
"""

from __future__ import annotations

import atexit
import os
import threading
import time

import cv2
from flask import Flask, Response, jsonify, render_template_string

from face_eye_smile_detector import detect_features, enhance_for_detection, load_cascade, parse_source

app = Flask(__name__)
lock = threading.Lock()
capture: cv2.VideoCapture | None = None
last_error: str | None = None

face_cascade = load_cascade("haarcascade_frontalface_default.xml")
eye_cascade = load_cascade("haarcascade_eye.xml")
smile_cascade = load_cascade("haarcascade_smile.xml")
clahe = cv2.createCLAHE(clipLimit=2.25, tileGridSize=(8, 8))


def get_capture() -> cv2.VideoCapture | None:
    global capture, last_error
    if capture is not None and capture.isOpened():
        return capture
    source = parse_source(os.environ.get("VIDEO_SOURCE", "0"))
    # DirectShow avoids long Media Foundation startup stalls on many Windows
    # webcams. File/URL inputs continue to use OpenCV's default backend.
    capture = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    if not capture.isOpened():
        last_error = f"Unable to open video source {source!r}. Check the camera or set VIDEO_SOURCE."
        capture.release()
        capture = None
    return capture


def stream_frames():
    global last_error
    while True:
        with lock:
            camera = get_capture()
            if camera is None:
                frame = None
            else:
                ok, frame = camera.read()
        if frame is None or not ok:
            last_error = last_error or "Could not read a frame from the video source."
            time.sleep(0.2)
            continue
        output, gray, brightness = enhance_for_detection(frame, clahe)
        face_count = detect_features(output, gray, face_cascade, eye_cascade, smile_cascade)
        cv2.rectangle(output, (8, 8), (365, 42), (0, 0, 0), -1)
        cv2.putText(output, f"Faces: {face_count} | Light: {brightness:.0f} | adaptive", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        encoded, buffer = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if encoded:
            last_error = None
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"


@app.get("/")
def index():
    return render_template_string("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live Face Detection</title><style>
body{margin:0;background:#10151d;color:#eef3fa;font-family:system-ui,sans-serif;text-align:center}main{max-width:1000px;margin:3rem auto;padding:0 1rem}h1{margin-bottom:.35rem}p{color:#aebac8}img{width:100%;background:#000;border-radius:12px;box-shadow:0 12px 44px #0008}.note{font-size:.9rem}
</style></head><body><main><h1>Face, Eye & Smile Detection</h1><p>Live stream with adaptive colour balance and contrast enhancement.</p>
<img src="{{ url_for('video_feed') }}" alt="Live camera stream"><p class="note">Green: face · amber: eye · red: smile</p></main></body></html>""")


@app.get("/video_feed")
def video_feed():
    return Response(stream_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/health")
def health():
    return jsonify(status="ok", camera_open=bool(capture and capture.isOpened()), error=last_error)


@atexit.register
def release_camera():
    if capture is not None:
        capture.release()


if __name__ == "__main__":
    # Camera reads are protected by ``lock``; threading keeps /health and the
    # page responsive while the MJPEG endpoint continuously streams frames.
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
