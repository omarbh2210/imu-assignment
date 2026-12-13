import sys
import time
from collections import deque
from pathlib import Path
import joblib
import numpy as np
from sense_hat import SenseHat

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
from features import extract_window_features

# Edit this list in VS Code if your approved 3-action sequence uses different names:
TARGET_SEQUENCE = ["raise", "rotate", "translate"]
DEBOUNCE_WINDOWS = 3  # consecutive matching windows required to confirm an action

bundle = joblib.load(ROOT_DIR / "models" / "model_bundle.joblib")
model = bundle["model"]
WINDOW_SIZE = bundle["window_size"]
STEP_SIZE = bundle["step_size"]
known_classes = set(bundle["classes"])

for step in TARGET_SEQUENCE:
    if step not in known_classes:
        raise ValueError(f"Sequence step '{step}' not in trained classes {sorted(known_classes)}")

sense = SenseHat()
sense.clear(0, 0, 40)  # dim blue = ready

buffer = deque(maxlen=WINDOW_SIZE)
samples_since_pred = 0

step_idx = 0
candidate_label = None
candidate_count = 0
last_accepted_action = None

print(f"Loaded {bundle['model_name']} (test acc: {bundle['test_accuracy']*100:.1f}%)")
print(f"Target Sequence: {' -> '.join(TARGET_SEQUENCE)}")
print("Hold Pi in standard grip. Press Sense HAT joystick center to reset, Ctrl+C to exit.\n")

try:
    while True:
        for event in sense.stick.get_events():
            if event.action == "pressed":
                step_idx = 0
                candidate_label = None
                candidate_count = 0
                last_accepted_action = None
                sense.clear(255, 180, 0)
                print("\n[RESET] Sequence reset by joystick.")
                time.sleep(0.3)
                sense.clear(0, 0, 40)

        a = sense.get_accelerometer_raw()
        g = sense.get_gyroscope_raw()
        buffer.append([a["x"], a["y"], a["z"], g["x"], g["y"], g["z"]])
        samples_since_pred += 1

        if len(buffer) == WINDOW_SIZE and samples_since_pred >= STEP_SIZE:
            samples_since_pred = 0
            feats = extract_window_features(np.array(buffer)).reshape(1, -1)
            pred = model.predict(feats)[0]

            if pred == candidate_label:
                candidate_count += 1
            else:
                candidate_label = pred
                candidate_count = 1

            status = f"win={pred:10s} ({candidate_count}/{DEBOUNCE_WINDOWS}) | progress={step_idx}/{len(TARGET_SEQUENCE)}"

            if candidate_count == DEBOUNCE_WINDOWS:
                if pred == "idle":
                    last_accepted_action = None
                elif pred != last_accepted_action:
                    last_accepted_action = pred
                    expected = TARGET_SEQUENCE[step_idx]
                    if pred == expected:
                        step_idx += 1
                        print(f"\n{status} -> MATCHED '{pred}' ({step_idx}/{len(TARGET_SEQUENCE)})")
                        sense.clear(0, 120, 255)
                        if step_idx == len(TARGET_SEQUENCE):
                            print("\n*** SEQUENCE COMPLETE! ***\n")
                            sense.clear(0, 255, 0)
                            time.sleep(1.5)
                            sense.clear(0, 0, 40)
                            step_idx = 0
                            last_accepted_action = None
                    else:
                        print(f"\n{status} -> WRONG ORDER (expected '{expected}', got '{pred}') -> RESET")
                        sense.clear(255, 0, 0)
                        time.sleep(0.6)
                        sense.clear(0, 0, 40)
                        step_idx = 0
                        last_accepted_action = None
            else:
                print(status, end="\r")

except KeyboardInterrupt:
    sense.clear()
    print("\nStopped.")
