from ultralytics import YOLO
import cv2
import os
import time
import urllib.request
from datetime import datetime
import mediapipe as mp

# ── Download face landmark model if needed ───────────────────────────────────
FACE_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
if not os.path.exists(FACE_MODEL):
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    print("Downloading face landmarker model (~30 MB)...")
    urllib.request.urlretrieve(url, FACE_MODEL)
    print("Done.")

# ── Models ────────────────────────────────────────────────────────────────────
pose_model = YOLO("yolov8n-pose.pt")

FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

face_options = FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=FACE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
)

# ── Camera ────────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit(1)

WINDOW = "Skeleton Tracker"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("Controls:  F = toggle fullscreen  |  S = screenshot  |  Q = quit")

fullscreen = True
screenshot_dir = os.path.dirname(os.path.abspath(__file__))
start_time = time.time()

with FaceLandmarker.create_from_options(face_options) as face_landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        h, w = frame.shape[:2]

        # ── Skeleton / pose ───────────────────────────────────────────────────
        results = pose_model(frame, verbose=False)
        annotated = results[0].plot()

        head_coords = None
        kps = results[0].keypoints
        if kps is not None and len(kps) > 0:
            nose = kps.xy[0][0]
            nx, ny = int(nose[0].item()), int(nose[1].item())
            if nx > 0 and ny > 0:
                head_coords = (nx, ny)

        if head_coords:
            cv2.circle(annotated, head_coords, 14, (0, 255, 255), 2)
            cv2.putText(annotated, f"Head: {head_coords}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # ── Mouth openness ────────────────────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)
        face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)

        mouth_openness = 0
        if face_result.face_landmarks:
            lm = face_result.face_landmarks[0]
            # Landmark 13 = inner upper lip center, 14 = inner lower lip center
            mouth_gap = abs(lm[14].y - lm[13].y) * h
            # Normalize by face height: landmark 10 (forehead) to 152 (chin)
            face_height = abs(lm[152].y - lm[10].y) * h
            if face_height > 0:
                mouth_openness = min(100, int((mouth_gap / face_height) * 500))

        # Draw mouth openness bar
        bar_x, bar_y, bar_w, bar_h = 10, 70, 200, 18
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)
        fill = int(bar_w * mouth_openness / 100)
        cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (0, 210, 100), -1)
        cv2.putText(annotated, f"Mouth: {mouth_openness}%", (bar_x, bar_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 210, 100), 2)

        # Hint text
        cv2.putText(annotated, "F: fullscreen  S: screenshot  Q: quit",
                    (10, annotated.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(WINDOW, annotated)

        if head_coords:
            print(f"Head: {head_coords}  Mouth: {mouth_openness}%", end="\r")

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("f"):
            fullscreen = not fullscreen
            prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, prop)
        elif key == ord("s"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(screenshot_dir, f"screenshot_{timestamp}.png")
            cv2.imwrite(filename, annotated)
            print(f"\nScreenshot saved: {filename}")

cap.release()
cv2.destroyAllWindows()
