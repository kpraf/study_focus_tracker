"""
Study Focus Tracker
-------------------
Detects focus states in real-time using webcam + MediaPipe Face Mesh.
States: Focused | Drowsy | Distracted | Away

Run:
    python tracker.py

Press Q to quit and generate session report.
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import csv
import os
from datetime import datetime
from scipy.spatial import distance as dist

# ─── Try importing sound libraries ───────────────────────────────────────────
try:
    import winsound
    SOUND_BACKEND = "winsound"
except ImportError:
    try:
        import pygame
        pygame.mixer.init()
        SOUND_BACKEND = "pygame"
    except ImportError:
        SOUND_BACKEND = None

# ─── MediaPipe setup ─────────────────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_styles    = mp.solutions.drawing_styles

# ─── MediaPipe landmark indices ──────────────────────────────────────────────
# Right eye (from face perspective, camera-left)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
# Left eye (from face perspective, camera-right)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]

# Nose tip, chin, left/right ear — for head pose
NOSE_TIP      = 1
CHIN          = 199
LEFT_EAR      = 234
RIGHT_EAR     = 454
LEFT_EYE_OUTER  = 33
RIGHT_EYE_OUTER = 263

# ─── Thresholds ──────────────────────────────────────────────────────────────
EAR_THRESHOLD          = 0.25   # Below this → eyes closed
EAR_CONSEC_FRAMES      = 20     # Frames eye must be closed to trigger drowsy
HEAD_TURN_THRESHOLD    = 0.30   # Ratio of nose offset to face width → distracted
AWAY_TIMEOUT_SEC       = 3.0    # Seconds without face → Away state

# ─── State colors (BGR) ──────────────────────────────────────────────────────
STATE_COLORS = {
    "Focused":     (50,  200, 50),
    "Drowsy":      (0,   165, 255),
    "Distracted":  (0,   0,   255),
    "Away":        (128, 128, 128),
}

# ─── EAR calculation ─────────────────────────────────────────────────────────
def eye_aspect_ratio(landmarks, eye_indices, img_w, img_h):
    """
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    Uses 6 landmark points per eye.
    """
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append((lm.x * img_w, lm.y * img_h))
    pts = np.array(pts)

    # Vertical distances
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    # Horizontal distance
    C = dist.euclidean(pts[0], pts[3])

    ear = (A + B) / (2.0 * C)
    return ear

# ─── Head pose (simplified) ──────────────────────────────────────────────────
def head_turn_ratio(landmarks, img_w, img_h):
    """
    Returns ratio: how far the nose is from the horizontal center of the face.
    Positive = nose to the right, negative = nose to the left.
    |ratio| > HEAD_TURN_THRESHOLD → distracted.
    """
    nose   = landmarks[NOSE_TIP]
    l_ear  = landmarks[LEFT_EAR]
    r_ear  = landmarks[RIGHT_EAR]

    nose_x  = nose.x  * img_w
    l_ear_x = l_ear.x * img_w
    r_ear_x = r_ear.x * img_w

    face_center_x = (l_ear_x + r_ear_x) / 2.0
    face_width    = abs(l_ear_x - r_ear_x)

    if face_width < 1:
        return 0.0

    ratio = (nose_x - face_center_x) / face_width
    return ratio

# ─── Sound alert ─────────────────────────────────────────────────────────────
def play_alert():
    if SOUND_BACKEND == "winsound":
        winsound.Beep(1000, 300)
    elif SOUND_BACKEND == "pygame":
        # Generate a simple beep via numpy + pygame
        try:
            sample_rate = 22050
            freq        = 1000
            duration    = 0.3
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            wave = (np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
            stereo = np.column_stack([wave, wave])
            sound = pygame.sndarray.make_sound(stereo)
            sound.play()
        except Exception:
            pass
    # else: silent fallback

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_FILE = os.path.join(os.path.dirname(__file__), "session_log.csv")

def init_log():
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "state", "ear"])

def append_log(state, ear_value):
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().isoformat(), state, f"{ear_value:.3f}"])

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("\n=== Study Focus Tracker ===")
    print("Press Q to quit and generate report.\n")

    init_log()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    drowsy_frame_count = 0
    last_alert_time    = 0
    last_face_time     = time.time()
    current_state      = "Away"
    log_interval       = 1.0   # log every second
    last_log_time      = 0

    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)

        now = time.time()
        ear_display = 0.0

        if result.multi_face_landmarks:
            last_face_time = now
            lms = result.multi_face_landmarks[0].landmark

            # Draw mesh (subtle)
            mp_drawing.draw_landmarks(
                frame,
                result.multi_face_landmarks[0],
                mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style()
            )

            # ── EAR ──────────────────────────────────────────────────────────
            right_ear = eye_aspect_ratio(lms, RIGHT_EYE, w, h)
            left_ear  = eye_aspect_ratio(lms, LEFT_EYE,  w, h)
            avg_ear   = (right_ear + left_ear) / 2.0
            ear_display = avg_ear

            # ── Head turn ────────────────────────────────────────────────────
            turn = head_turn_ratio(lms, w, h)

            # ── State logic ──────────────────────────────────────────────────
            if avg_ear < EAR_THRESHOLD:
                drowsy_frame_count += 1
            else:
                drowsy_frame_count = 0

            if drowsy_frame_count >= EAR_CONSEC_FRAMES:
                current_state = "Drowsy"
                # Alert at most once every 3 seconds
                if now - last_alert_time > 3.0:
                    play_alert()
                    last_alert_time = now
            elif abs(turn) > HEAD_TURN_THRESHOLD:
                current_state = "Distracted"
            else:
                current_state = "Focused"

            # Draw EAR and turn ratio debug info
            cv2.putText(frame, f"EAR: {avg_ear:.2f}  Turn: {turn:+.2f}",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (200, 200, 200), 1, cv2.LINE_AA)

        else:
            # No face detected
            if now - last_face_time > AWAY_TIMEOUT_SEC:
                current_state = "Away"
            drowsy_frame_count = 0

        # ── Logging ──────────────────────────────────────────────────────────
        if now - last_log_time >= log_interval:
            append_log(current_state, ear_display)
            last_log_time = now

        # ── HUD overlay ──────────────────────────────────────────────────────
        color = STATE_COLORS[current_state]

        # Translucent status bar at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, f"State: {current_state}",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    color, 2, cv2.LINE_AA)

        # Colored border around frame
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 4)

        cv2.imshow("Study Focus Tracker  [Q to quit]", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()

    print(f"\nSession log saved → {LOG_FILE}")
    print("Run  python report.py  to view your session report.\n")


if __name__ == "__main__":
    main()
