import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import csv
import os
import numpy as np

MODEL_PATH = "hand_landmarker.task"
DATA_PATH = "data/landmarks.csv"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def draw_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, points[a], points[b], (0, 200, 0), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)


def normalize_landmarks(landmarks):
    """
    Subtract the wrist position so the hand is centred at the origin,
    then divide by the furthest landmark distance so size doesn't matter.
    This makes the features invariant to where in the frame the hand is
    and how close it is to the camera.
    """
    coords = np.array([(lm.x, lm.y, lm.z) for lm in landmarks])
    coords -= coords[0]  # subtract wrist
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
    return coords.flatten().tolist()


def load_label_counts():
    counts = {}
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, newline="") as f:
            for row in csv.reader(f):
                if row:
                    counts[row[0]] = counts.get(row[0], 0) + 1
    return counts


def save_sample(label, features):
    with open(DATA_PATH, "a", newline="") as f:
        csv.writer(f).writerow([label] + features)


os.makedirs("data", exist_ok=True)
label_counts = load_label_counts()
current_label = None
feedback_msg = ""
feedback_timer = 0

options = mp_vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    running_mode=mp_vision.RunningMode.VIDEO,
)

cap = cv2.VideoCapture(0)
timestamp_ms = 0

with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        timestamp_ms += 33

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        hand_visible = bool(result.hand_landmarks)

        if hand_visible:
            landmarks = result.hand_landmarks[0]
            draw_landmarks(frame, landmarks)

        # --- HUD ---
        h, w = frame.shape[:2]

        # Top bar background
        cv2.rectangle(frame, (0, 0), (w, 90), (30, 30, 30), -1)

        if current_label:
            count = label_counts.get(current_label, 0)
            cv2.putText(frame, f"Label: {current_label}   Saved: {count}",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        else:
            cv2.putText(frame, "Press A-Z to choose a label",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)

        hint = "SPACE = save sample   Q = quit"
        cv2.putText(frame, hint, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

        # Hand status dot
        dot_colour = (0, 255, 0) if hand_visible else (0, 0, 255)
        cv2.circle(frame, (w - 30, 30), 12, dot_colour, -1)

        # Feedback flash
        if feedback_timer > 0:
            cv2.putText(frame, feedback_msg, (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            feedback_timer -= 1

        cv2.imshow("Collect Data - press A-Z to select sign, SPACE to save", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("]"):
            break
        elif key == ord(" "):
            if not current_label:
                feedback_msg = "Choose a label first (press A-Z)"
                feedback_timer = 40
            elif not hand_visible:
                feedback_msg = "No hand detected — show your hand first"
                feedback_timer = 40
            else:
                features = normalize_landmarks(landmarks)
                save_sample(current_label, features)
                label_counts[current_label] = label_counts.get(current_label, 0) + 1
                feedback_msg = f"Saved! ({label_counts[current_label]} total for '{current_label}')"
                feedback_timer = 40
        elif 97 <= key <= 122:  # a-z
            current_label = chr(key).upper()
            feedback_msg = f"Now collecting: {current_label}"
            feedback_timer = 40

cap.release()
cv2.destroyAllWindows()

print("\nSamples collected:")
for label in sorted(label_counts):
    print(f"  {label}: {label_counts[label]}")