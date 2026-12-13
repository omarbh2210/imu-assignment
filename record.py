import sys, os, csv, time
from sense_hat import SenseHat

if len(sys.argv) != 4 or sys.argv[1] not in ("train", "test"):
    print("Usage: python3 record.py <train|test> <label> <trial_num>")
    sys.exit(1)

split, label, trial_num = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(f"data/{split}", exist_ok=True)
trial_id = f"{split}_{label}_{trial_num:02d}"
filepath = f"data/{split}/{trial_id}.csv"

sense = SenseHat()
sense.clear(255, 180, 0)
print(f"[{trial_id}] Get ready (2s)...")
time.sleep(2.0)

sense.clear(0, 255, 0)
print(f"[{trial_id}] RECORDING for 5s...")
rows = []
t0 = time.perf_counter()
while True:
    t = time.perf_counter() - t0
    if t >= 5.0:
        break
    a = sense.get_accelerometer_raw()
    g = sense.get_gyroscope_raw()
    rows.append([round(t, 5), a['x'], a['y'], a['z'], g['x'], g['y'], g['z'], label, trial_id])

sense.clear()
with open(filepath, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["timestamp", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "label", "trial_id"])
    writer.writerows(rows)

target = 8 if split == "train" else 4
done = len([fn for fn in os.listdir(f"data/{split}") if fn.startswith(f"{split}_{label}_")])
print(f"Saved {len(rows)} samples -> {filepath} ({done}/{target} {split} trials for '{label}')")
