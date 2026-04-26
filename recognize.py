import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import joblib
import time
from collections import deque, Counter

MODEL_PATH = "hand_landmarker.task"
CLASSIFIER_PATH = "models/model.pkl"
LABELS_PATH = "models/labels.pkl"

SMOOTHING_WINDOW = 10   # frames to majority-vote over
HOLD_SECONDS = 1.2      # how long to hold a sign before it appends
COOLDOWN = 1.0          # seconds before the same letter can append again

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


def draw_progress_bar(frame, x, y, width, height, progress, colour):
    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), -1)
    fill = int(width * progress)
    if fill > 0:
        cv2.rectangle(frame, (x, y), (x + fill, y + height), colour, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (120, 120, 120), 1)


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

# Word builder state
word = ""
hold_letter = None
hold_start = None
last_appended_letter = None
last_append_time = 0
flash_timer = 0

with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        timestamp_ms += 33
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        smoothed = None
        confidence = 0.0
        progress = 0.0

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            draw_landmarks(frame, landmarks)

            features = normalize_landmarks(landmarks)
            proba = classifier.predict_proba([features])[0]
            confidence = proba.max()
            raw_prediction = labels[proba.argmax()]
            prediction_buffer.append(raw_prediction)
            smoothed = Counter(prediction_buffer).most_common(1)[0][0]

            # Hold detection
            if smoothed == hold_letter:
                held_for = time.time() - hold_start
                in_cooldown = (
                    smoothed == last_appended_letter
                    and time.time() - last_append_time < COOLDOWN
                )
                if in_cooldown:
                    progress = 0.0
                else:
                    progress = min(held_for / HOLD_SECONDS, 1.0)
                    if held_for >= HOLD_SECONDS:
                        word += smoothed
                        last_appended_letter = smoothed
                        last_append_time = time.time()
                        hold_start = time.time()
                        flash_timer = 25
            else:
                hold_letter = smoothed
                hold_start = time.time()
                progress = 0.0
        else:
            prediction_buffer.clear()
            hold_letter = None
            hold_start = None

        # ── Drawing ────────────────────────────────────────────────────

        # Word bar (top)
        cv2.rectangle(frame, (0, 0), (w, 70), (20, 20, 20), -1)
        display_word = word if word else "start signing..."
        word_colour = (255, 255, 255) if word else (80, 80, 80)
        cv2.putText(frame, display_word, (14, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, word_colour, 2)

        # Flash overlay when a letter appends
        if flash_timer > 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 220, 120), -1)
            alpha = (flash_timer / 25) * 0.25
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            flash_timer -= 1

        # Bottom bar
        cv2.rectangle(frame, (0, h - 130), (w, h), (20, 20, 20), -1)

        if smoothed:
            # Large current letter
            cv2.putText(frame, smoothed, (20, h - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.8, (255, 255, 255), 7)

            # Confidence
            cv2.putText(frame, f"{confidence * 100:.0f}%",
                        (150, h - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (160, 160, 160), 1)

            # Progress bar
            bar_colour = (80, 80, 80) if progress == 0.0 and hold_letter == last_appended_letter else (0, 200, 120)
            draw_progress_bar(frame, 150, h - 55, w - 170, 22, progress, bar_colour)
            cv2.putText(frame, "hold to add", (150, h - 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
        else:
            cv2.putText(frame, "show your hand", (20, h - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (80, 80, 80), 2)

        # Controls hint
        cv2.rectangle(frame, (0, h - 155), (w, h - 130), (30, 30, 30), -1)
        cv2.putText(frame, "BACKSPACE = delete    SPACE = add space    C = clear    Q = quit",
                    (10, h - 136), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 120, 120), 1)

        cv2.imshow("Sign Language Recognizer", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == 8:          # backspace
            word = word[:-1]
        elif key == ord(" "):   # space
            word += " "
        elif key == ord("c"):   # clear
            word = ""

cap.release()
cv2.destroyAllWindows()

if word.strip():
    print(f"\nFinal word/phrase: {word}")