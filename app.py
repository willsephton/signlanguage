import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import joblib
import time
import threading
import queue
from collections import deque, Counter
from flask import Flask, Response, render_template_string, request, jsonify

MODEL_PATH = "hand_landmarker.task"
CLASSIFIER_PATH = "models/model.pkl"
LABELS_PATH = "models/labels.pkl"

SMOOTHING_WINDOW = 10
HOLD_SECONDS = 1.2
COOLDOWN = 1.0

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Sign Language Recognizer</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0f0f0f;
      color: #fff;
      font-family: 'Segoe UI', sans-serif;
      display: flex;
      flex-direction: column;
      align-items: center;
      min-height: 100vh;
      padding: 24px 16px;
      gap: 20px;
    }
    h1 { font-size: 1.4rem; color: #aaa; font-weight: 400; letter-spacing: 0.05em; }
    #stream {
      width: 100%;
      max-width: 820px;
      border-radius: 12px;
      border: 1px solid #2a2a2a;
      display: block;
    }
    .controls {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      justify-content: center;
    }
    button {
      padding: 12px 28px;
      font-size: 0.95rem;
      cursor: pointer;
      background: #1e1e1e;
      color: #ddd;
      border: 1px solid #3a3a3a;
      border-radius: 8px;
      transition: background 0.15s;
    }
    button:hover { background: #2e2e2e; }
    button:active { background: #3e3e3e; }
    .hint {
      font-size: 0.78rem;
      color: #555;
      text-align: center;
      line-height: 1.7;
    }
  </style>
</head>
<body>
  <h1>Sign Language Recognizer</h1>
  <img id="stream" src="/video_feed" alt="webcam feed">
  <div class="controls">
    <button onclick="sendKey('space')">Space</button>
    <button onclick="sendKey('backspace')">Backspace</button>
    <button onclick="sendKey('clear')">Clear</button>
  </div>
  <p class="hint">
    Hold a sign for 1.2 s to add a letter &nbsp;|&nbsp;
    Keyboard: <strong>Space</strong> · <strong>Backspace</strong> · <strong>C</strong> to clear
  </p>
  <script>
    function sendKey(key) {
      fetch('/key', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key })
      });
    }
    document.addEventListener('keydown', e => {
      if (e.key === ' ')         { e.preventDefault(); sendKey('space'); }
      if (e.key === 'Backspace') { sendKey('backspace'); }
      if (e.key === 'c' || e.key === 'C') { sendKey('clear'); }
    });
  </script>
</body>
</html>
"""

# ── Shared state ───────────────────────────────────────────────────────────────

output_frame = None
frame_lock = threading.Lock()
command_queue = queue.Queue()   # Flask threads → camera thread


# ── Helper functions ───────────────────────────────────────────────────────────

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


# ── Camera thread ──────────────────────────────────────────────────────────────

def camera_loop():
    global output_frame

    classifier = joblib.load(CLASSIFIER_PATH)
    labels = joblib.load(LABELS_PATH)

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

            # Drain any commands from the browser
            while not command_queue.empty():
                cmd = command_queue.get_nowait()
                if cmd == "backspace":
                    word = word[:-1]
                elif cmd == "space":
                    word += " "
                elif cmd == "clear":
                    word = ""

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

            # ── Drawing ────────────────────────────────────────────────

            # Word bar
            cv2.rectangle(frame, (0, 0), (w, 70), (20, 20, 20), -1)
            display_word = word if word else "start signing..."
            word_colour = (255, 255, 255) if word else (80, 80, 80)
            cv2.putText(frame, display_word, (14, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, word_colour, 2)

            # Flash
            if flash_timer > 0:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 220, 120), -1)
                alpha = (flash_timer / 25) * 0.25
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                flash_timer -= 1

            # Bottom bar
            cv2.rectangle(frame, (0, h - 120), (w, h), (20, 20, 20), -1)

            if smoothed:
                cv2.putText(frame, smoothed, (20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 3.8, (255, 255, 255), 7)
                cv2.putText(frame, f"{confidence * 100:.0f}%",
                            (150, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (160, 160, 160), 1)
                bar_colour = (80, 80, 80) if progress == 0.0 and hold_letter == last_appended_letter else (0, 200, 120)
                draw_progress_bar(frame, 150, h - 50, w - 170, 22, progress, bar_colour)
                cv2.putText(frame, "hold to add", (150, h - 57),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
            else:
                cv2.putText(frame, "show your hand", (20, h - 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (80, 80, 80), 2)

            with frame_lock:
                output_frame = frame.copy()

    cap.release()


# ── Flask app ──────────────────────────────────────────────────────────────────

app = Flask(__name__)


def generate_frames():
    while True:
        with frame_lock:
            if output_frame is None:
                continue
            ret, buffer = cv2.imencode(".jpg", output_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/key", methods=["POST"])
def handle_key():
    data = request.get_json()
    key = data.get("key")
    if key in ("backspace", "space", "clear"):
        command_queue.put(key)
    return jsonify({"ok": True})


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    t = threading.Thread(target=camera_loop, daemon=True)
    t.start()
    print("Open http://localhost:5000 in your browser")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)