# FaceFinder

A real-time computer vision toolkit with two scripts for face detection and full-body pose/face landmark tracking.

---

## Scripts

### `facefinder.py` — Simple Face Detection

Uses OpenCV's built-in Haar Cascade classifier to detect faces from your webcam in real time. Draws a green bounding box around each detected face.

**Controls:**
- `Q` — Quit

---

### `skeleton.py` — Skeleton Tracker + Mouth Openness

A more advanced tracker that combines two models:

- **YOLOv8 Pose** (`yolov8n-pose.pt`) — Detects body keypoints and draws a full skeleton overlay
- **MediaPipe Face Landmarker** (`face_landmarker.task`) — Detects 468 facial landmarks to measure mouth openness in real time

**What it shows:**
- Full body skeleton with joint connections
- Head position coordinates (tracked from nose keypoint)
- Mouth openness percentage (0–100%) displayed as a live bar

**Controls:**
- `F` — Toggle fullscreen
- `S` — Save a screenshot (saved to the project folder as `screenshot_YYYYMMDD_HHMMSS.png`)
- `Q` — Quit

---

## Requirements

Install dependencies via pip:

```bash
pip install opencv-python ultralytics mediapipe
```

The `face_landmarker.task` model file (~30 MB) will be downloaded automatically on first run of `skeleton.py` if it is not already present.

---

## Usage

**Face detection only:**
```bash
python facefinder.py
```

**Full skeleton + mouth tracking:**
```bash
python skeleton.py
```

Both scripts require a working webcam connected as device `0`.
