# 👁️ Study Focus Tracker

Real-time focus monitoring using your webcam, MediaPipe Face Mesh, and OpenCV.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# 1. Start the live tracker
python tracker.py

# 2. After quitting (press Q), generate your session report
python report.py
```

## Project Structure

```
study_focus_tracker/
├── tracker.py         ← Main webcam + detection loop
├── report.py          ← Session report generator
├── requirements.txt   ← Python dependencies
├── session_log.csv    ← Auto-generated log (created on first run)
└── session_report.png ← Auto-generated chart (created by report.py)
```

## How It Works

### States

| State | Condition |
|-------|-----------|
| **Focused** | Face forward, both eyes open, EAR ≥ 0.25 |
| **Drowsy** | EAR < 0.25 for ≥ 20 consecutive frames |
| **Distracted** | Head turned > 30% of face width off-center |
| **Away** | No face detected for > 3 seconds |

### Key Concept: Eye Aspect Ratio (EAR)

```
EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
```

Six eye landmark points per eye → ratio close to 0 when eye is closed.

### Head Turn (Simplified)

```
turn_ratio = (nose_x - face_center_x) / face_width
```

No 3D math required — purely from 2D landmark positions.

## Adjusting Thresholds

Edit the constants at the top of `tracker.py`:

```python
EAR_THRESHOLD       = 0.25  # Lower = harder to trigger drowsy
EAR_CONSEC_FRAMES   = 20    # More frames = less sensitive
HEAD_TURN_THRESHOLD = 0.30  # Higher = more head rotation allowed
AWAY_TIMEOUT_SEC    = 3.0   # Seconds until "Away" state kicks in
```
