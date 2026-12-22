# Real-time Face, Eye, and Smile Detection

This OpenCV application detects faces, eyes, and smiles from a webcam, video file, or compatible stream. Before detection, it balances colour channels and applies adaptive local contrast (CLAHE) to the LAB lightness channel. This helps retain facial detail in uneven or dim lighting without over-amplifying already bright video.

## Install and run

```powershell
python -m pip install -r requirements.txt
python face_eye_smile_detector.py
```

The Haar cascades used here are available in the stable OpenCV 4.x packages specified in `requirements.txt`.

## Browser server

Start a browser-accessible live stream with:

```powershell
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). To use a video file or different camera, set `VIDEO_SOURCE` before starting, for example: `$env:VIDEO_SOURCE = "sample.mp4"`.

Pass another camera index, a file, or a stream URL with `--source`:

```powershell
python face_eye_smile_detector.py --source 1
python face_eye_smile_detector.py --source sample.mp4
```

Options:

- `--width 1280 --height 720` requests a different capture resolution.
- `--no-enhance` compares detection on raw frames.
- `q` or `Esc` closes the app; `s` hides or shows the live FPS, face count, and lightness readout.

The application uses Haar cascade files included with `opencv-python`, so it needs no separately downloaded models.
