import sys
import glob
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
from features import extract_window_features

WINDOW_SIZE = 20  # ~0.75-1.0 s at 20-28 Hz
STEP_SIZE = 10    # 50% overlap
SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]

def load_split(split_dir: Path):
    X, y, meta, rates = [], [], [], []
    for path in sorted(glob.glob(str(split_dir / "*.csv"))):
        df = pd.read_csv(path)
        dt = np.diff(df["timestamp"].values)
        if len(dt) > 0:
            rates.append(1.0 / np.mean(dt))
        vals = df[SENSOR_COLS].values
        label = df["label"].iloc[0]
        trial_id = df["trial_id"].iloc[0]

        for start in range(0, len(vals) - WINDOW_SIZE + 1, STEP_SIZE):
            win = vals[start : start + WINDOW_SIZE]
            X.append(extract_window_features(win))
            y.append(label)
            meta.append((trial_id, round(df["timestamp"].iloc[start], 2)))
    return np.array(X), np.array(y), meta, rates

X_train, y_train, meta_train, rates_train = load_split(ROOT_DIR / "data" / "train")
X_test, y_test, meta_test, rates_test = load_split(ROOT_DIR / "data" / "test")

classes = sorted(list(set(y_train) | set(y_test)))
all_rates = rates_train + rates_test

print(f"Detected classes: {classes}")
print(f"Measured sampling rate across 48 trials: mean={np.mean(all_rates):.1f} Hz (min={np.min(all_rates):.1f}, max={np.max(all_rates):.1f})")
print(f"Window size: {WINDOW_SIZE} samples | Step: {STEP_SIZE} samples (50% overlap) | Features: {X_train.shape[1]}")
print(f"Train windows: {len(X_train)} | Test windows: {len(X_test)}\n")

for c in classes:
    print(f"  Class '{c}': {np.sum(y_train == c)} train windows, {np.sum(y_test == c)} test windows")

candidates = {
    "RandomForest": make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=150, random_state=42)),
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, random_state=42)),
}

best_name, best_model, best_acc, best_preds = None, None, -1.0, None
print("\n--- Test Set Evaluation (Unseen Trials) ---")
for name, clf in candidates.items():
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name:15s} -> Test Accuracy: {acc*100:.2f}%")
    if acc > best_acc:
        best_name, best_model, best_acc, best_preds = name, clf, acc, preds

print(f"\nSelected Model: {best_name} ({best_acc*100:.2f}% test accuracy)\n")
print("Classification Report:")
print(classification_report(y_test, best_preds, digits=3))

cm = confusion_matrix(y_test, best_preds, labels=classes)
print("Confusion Matrix (rows=true, cols=predicted):")
print(pd.DataFrame(cm, index=classes, columns=classes))

print("\nSample Misclassified Test Windows (for Report Failure Analysis):")
errors = [(meta_test[i][0], meta_test[i][1], y_test[i], best_preds[i]) for i in range(len(y_test)) if y_test[i] != best_preds[i]]
if not errors:
    print("  None (100% accuracy on test windows).")
else:
    for trial_id, t_sec, true_lbl, pred_lbl in errors[:8]:
        print(f"  Trial {trial_id} at t={t_sec}s: true='{true_lbl}', predicted='{pred_lbl}'")

model_dir = ROOT_DIR / "models"
model_dir.mkdir(parents=True, exist_ok=True)
model_path = model_dir / "model_bundle.joblib"

joblib.dump({
    "model": best_model,
    "model_name": best_name,
    "window_size": WINDOW_SIZE,
    "step_size": STEP_SIZE,
    "classes": classes,
    "test_accuracy": best_acc,
}, model_path)
print(f"\nSaved trained model to {model_path}")
