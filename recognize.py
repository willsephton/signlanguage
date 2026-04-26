import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import joblib
from collections import deque, Counter

MODEL_PATH = "hand_landmarker.task"
CLASSIFIER_PATH = "models/model.pkl"
LABELS_PATH = "models/labels.pkl"

# How many recent frames to consider when smoothing the prediction.
# Higher = more stable but slower to react to a new sign.
SMOOTHING_WINDOW = 10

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
    coords = np.array([(lm.x, lm.y, lm.z) for lm in landmarks])
    coords -= coords[0]
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
    return coords.flatten().tolist()


classifier = joblib.load(CLASSIFIER_PATH)
labels = joblib.load(LABELS_PATH)
print(f"Model loaded — knows: {labels}")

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
prediction_buffer = deque(maxlen=SMOOTHING_WINDOW)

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

        h, w = frame.shape[:2]

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            draw_landmarks(frame, landmarks)

            features = normalize_landmarks(landmarks)
            proba = classifier.predict_proba([features])[0]
            confidence = proba.max()
            raw_prediction = labels[proba.argmax()]

            prediction_buffer.append(raw_prediction)
            smoothed = Counter(prediction_buffer).most_common(1)[0][0]

            # Large letter display
            cv2.rectangle(frame, (0, h - 160), (w, h), (20, 20, 20), -1)
            cv2.putText(frame, smoothed, (30, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 4.5, (255, 255, 255), 8)
            cv2.putText(frame, f"{confidence * 100:.0f}% confidence",
                        (200, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 2)
        else:
            prediction_buffer.clear()
            cv2.rectangle(frame, (0, h - 160), (w, h), (20, 20, 20), -1)
            cv2.putText(frame, "Show your hand", (30, h - 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 100), 2)

        # Top hint bar
        cv2.rectangle(frame, (0, 0), (w, 36), (30, 30, 30), -1)
        known = "  ".join(str(l) for l in labels)
        cv2.putText(frame, f"Knows: {known}    Q = quit",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)

        cv2.imshow("Sign Language Recognizer", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()