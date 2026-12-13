from sense_hat import SenseHat
import csv
import time
from pathlib import Path
from datetime import datetime

# Initialize Sense HAT
sense = SenseHat()

# Project directory
BASE_DIR = Path.home() / "imu_assignment"

CLASSES = ["idle", "raise", "rotate", "translate"]
SETS = ["train", "test"]

# Sampling configuration
TRIAL_DURATION = 5
COUNTDOWN = 3

def record_trial(dataset, movement, trial_number, duration=TRIAL_DURATION):

    if dataset not in SETS:
        print("Invalid dataset. Choose train or test.")
        return

    if movement not in CLASSES:
        print("Invalid movement class.")
        return

    # Create output directory
    output_dir = BASE_DIR / "data" / "raw" / dataset / movement
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create unique filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = (
        f"trial_{trial_number:02d}_{timestamp}.csv"
    )

    output_file = output_dir / filename

    print("\n===================================")
    print(f"Dataset:   {dataset}")
    print(f"Movement:  {movement}")
    print(f"Trial:     {trial_number}")
    print(f"Duration:  {duration} seconds")
    print("===================================")

    input("Prepare yourself and press ENTER to start the countdown...")

    for i in range(COUNTDOWN, 0, -1):
        print(f"Recording starts in {i}...")
        time.sleep(1)

    print("RECORDING NOW!")

    rows = []

    start_time = time.perf_counter()
    previous_time = start_time

    while True:

        current_time = time.perf_counter()
        elapsed = current_time - start_time

        if elapsed >= duration:
            break

        accel = sense.get_accelerometer_raw()
        gyro = sense.get_gyroscope_raw()

        wall_time = datetime.now().isoformat(timespec="milliseconds")

        dt = current_time - previous_time

        previous_time = current_time

        rows.append({
            "timestamp": wall_time,
            "elapsed_seconds": elapsed,
            "dt_seconds": dt,
            "ax": accel["x"],
            "ay": accel["y"],
            "az": accel["z"],
            "gx": gyro["x"],
            "gy": gyro["y"],
            "gz": gyro["z"],
            "label": movement,
            "dataset": dataset,
            "trial": trial_number
        })

        time.sleep(0.01)

    # Save CSV file
    fieldnames = [
        "timestamp",
        "elapsed_seconds",
        "dt_seconds",
        "ax",
        "ay",
        "az",
        "gx",
        "gy",
        "gz",
        "label",
        "dataset",
        "trial"
    ]

    with open(output_file, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nRecording completed!")
    print(f"Samples recorded: {len(rows)}")
    print(f"Saved to: {output_file}")
    print("===================================\n")


if __name__ == "__main__":

    print("IMU DATA RECORDING PROGRAM")
    print("--------------------------------")

    dataset = input("Dataset (train/test): ").strip().lower()
    movement = input("Movement (idle/raise/rotate/translate): ").strip().lower()

    trial_number = int(input("Trial number (1-12): "))

    duration = float(
        input(f"Duration in seconds [{TRIAL_DURATION}]: ") or TRIAL_DURATION
    )

    record_trial(dataset, movement, trial_number, duration)
