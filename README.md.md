# Assignment 2: IMU Gesture Recognition

## Overview
Real-time and recorded motion-gesture recognition on a **Raspberry Pi 4** equipped with a **Sense HAT** inertial measurement unit (IMU). The system records triaxial accelerometer and gyroscope time series, extracts time- and frequency-domain statistical features, classifies gestures on the Pi, and provides live terminal and LED feedback.

- **Platform:** Raspberry Pi 4 + Sense HAT (IMU & 8×8 LED Matrix)
- **Sampling Rate:** ~50 Hz (`20 ms` interval) over fixed-duration capture windows
- **Signals:** 6-axis raw IMU channels (`ax`, `ay`, `az`, `gx`, `gy`, `gz`) plus acceleration and angular-velocity magnitudes (`a_mag`, `g_mag`)
- **Dataset:** 48 labeled CSV trials split by separate recording sessions (32 training trials, 16 unseen test trials)

## Folder Structure
```text
imu_assignment/
├── probe_sensor.py          # Verifies Sense HAT IMU readings and effective sampling rate
├── record.py                # Interactive CLI recorder for labeled train/test CSV trials
├── data/
│   ├── train/               # 32 training trial CSV files
│   └── test/                # 16 separate-session test trial CSV files
├── src/
│   ├── features.py          # Window segmentation and time/frequency feature extractor
│   ├── train.py             # Classifier training, session-split evaluation, and model export
│   └── live_demo.py         # Live Sense HAT capture, classification, confidence, and LED feedback
├── models/
│   └── model_bundle.joblib  # Saved scaler + trained classifier + class metadata
├── report/
│   └── assignment2_report.pdf
├── requirements.txt
└── README.md
```

## Setup & Installation
Run on the Raspberry Pi over SSH inside `~/imu_assignment`:
```bash
pip install -r requirements.txt
```

## How to Run

### 1. Probe IMU Sensor & Sampling Rate
Verify Sense HAT connectivity and confirm the ~50 Hz sampling loop:
```bash
python3 probe_sensor.py
```

### 2. Record Training & Test Trials
Record labeled gesture windows (`train` or `test`) with a countdown prompt:
```bash
python3 record.py <train|test> <gesture_label> [num_trials]
```

### 3. Train & Evaluate Classifier
Extract features from `data/train/` and `data/test/`, compare classifiers on the unseen test session, print the confusion matrix, and save `models/model_bundle.joblib`:
```bash
python3 src/train.py
```

### 4. Run Live Gesture Recognition Demo
Start live gesture detection on the Raspberry Pi with terminal predictions, confidence scores, timing metrics, and Sense HAT LED matrix feedback:
```bash
python3 src/live_demo.py
```
*(Press `Ctrl + C` to exit cleanly and clear the Sense HAT LED matrix.)*