import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
import numpy as np
import os

# ──────────────────────────────────────────────
# PATH FIX — always use absolute path to model
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

# ──────────────────────────────────────────────
# Check if model file exists before running
# ──────────────────────────────────────────────
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"\n❌ Model file not found at:\n   {MODEL_PATH}\n"
        f"👉 Download it from:\n"
        f"   https://storage.googleapis.com/mediapipe-models/"
        f"hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task\n"
        f"   and place it in: {BASE_DIR}"
    )

print(f"✅ Model found at: {MODEL_PATH}")

# ──────────────────────────────────────────────
# MediaPipe Hand Landmarker Setup
# ──────────────────────────────────────────────
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)

options = HandLandmarkerOptions(
    base_options=base_options,
    running_mode=RunningMode.VIDEO,      # or RunningMode.IMAGE
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

# ──────────────────────────────────────────────
# Webcam + Overlay Loop
# ──────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Fingertip landmark indices
FINGERTIPS = [4, 8, 12, 16, 20]

# Trail storage
trails = []

# Colors for each finger
FINGER_COLORS = [
    (0, 255, 255),   # Thumb  - Cyan
    (0, 100, 255),   # Index  - Orange
    (0, 255, 100),   # Middle - Green
    (255, 0, 200),   # Ring   - Pink
    (200, 150, 255), # Pinky  - Purple
]

with HandLandmarker.create_from_options(options) as detector:
    frame_index = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera not found!")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_index += 1

        # Convert to MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect hands
        timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
        result = detector.detect_for_video(mp_image, timestamp_ms)

        # Overlay layer
        overlay = np.zeros_like(frame, dtype=np.uint8)

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                for i, tip_idx in enumerate(FINGERTIPS):
                    lm = hand_landmarks[tip_idx]
                    cx, cy = int(lm.x * w), int(lm.y * h)

                    color = FINGER_COLORS[i]

                    # Draw glowing circle on fingertip
                    cv2.circle(overlay, (cx, cy), 18, color, -1)
                    cv2.circle(overlay, (cx, cy), 25, color, 2)

                    # Store trail points
                    trails.append((cx, cy, color))

                # Draw hand skeleton connections
                connections = [
                    (0,1),(1,2),(2,3),(3,4),
                    (0,5),(5,6),(6,7),(7,8),
                    (0,9),(9,10),(10,11),(11,12),
                    (0,13),(13,14),(14,15),(15,16),
                    (0,17),(17,18),(18,19),(19,20),
                    (5,9),(9,13),(13,17),
                ]
                for start, end in connections:
                    s = hand_landmarks[start]
                    e = hand_landmarks[end]
                    sx, sy = int(s.x * w), int(s.y * h)
                    ex, ey = int(e.x * w), int(e.y * h)
                    cv2.line(overlay, (sx, sy), (ex, ey), (100, 200, 255), 2)

        # Draw trails (keep last 80 points)
        trails = trails[-80:]
        for idx, (tx, ty, tc) in enumerate(trails):
            alpha = idx / len(trails)
            radius = max(2, int(alpha * 10))
            cv2.circle(overlay, (tx, ty), radius, tc, -1)

        # Blend overlay with camera frame
        blended = cv2.addWeighted(frame, 0.7, overlay, 0.9, 0)

        # UI Text
        cv2.putText(blended, "✋ Gravity Hand FX | Press Q to quit",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)

        cv2.imshow("🌌 Gravity Cam - Hand Overlay", blended)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()