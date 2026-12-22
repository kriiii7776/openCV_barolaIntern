# Real-time Face, Eye, and Smile Detection

This project detects faces, eyes, and smiles from a webcam, video file, or compatible stream. It uses OpenCV Haar cascades with two live image improvements before detection:

- Gray-world colour balancing to reduce mild colour casts.
- Adaptive local contrast enhancement (CLAHE) on the LAB lightness channel, with a strength that responds to the frame brightness.

These adjustments preserve more facial detail in uneven or dim lighting while avoiding excessive contrast in bright scenes.

## Requirements

- Python 3.9 or later
- A webcam for live-camera mode, with camera permissions enabled for Python

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

The project uses the stable OpenCV 4.x package specified in `requirements.txt`; its Haar cascade models are bundled, so no separate model download is required.

## Desktop detector

Start the OpenCV camera window:

```powershell
python face_eye_smile_detector.py
```

Use another camera index, a video file, or a compatible stream:

```powershell
python face_eye_smile_detector.py --source 1
python face_eye_smile_detector.py --source sample.mp4
```

Available options:

- `--width 1280 --height 720` requests a different capture resolution.
- `--no-enhance` runs detection on raw frames for comparison.
- `q` or `Esc` closes the application; `s` toggles the live FPS, face count, and lightness display.

## Browser server

Start a browser-accessible live stream with:

```powershell
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The server intentionally binds only to `127.0.0.1`, so the camera stream stays on the current computer. Its health endpoint is available at [http://127.0.0.1:5000/health](http://127.0.0.1:5000/health).

To use a video file or a different camera, set `VIDEO_SOURCE` before starting:

```powershell
$env:VIDEO_SOURCE = "sample.mp4"
python app.py
```

## Troubleshooting

- Close other applications that may already be using the webcam.
- In Windows, allow desktop apps/Python to access the camera in **Settings → Privacy & security → Camera**.
- If the browser stream is blank after starting the server, reload the page with `Ctrl+F5` and check `/health` for a camera error.

## Project structure

- `face_eye_smile_detector.py` — desktop detector with keyboard controls.
- `app.py` — local Flask server with an MJPEG video stream.
- `requirements.txt` — runtime dependencies.
