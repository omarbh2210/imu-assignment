from sense_hat import SenseHat
import time

sense = SenseHat()

print("================================")
print("       IMU SENSOR TEST")
print("================================")
print("Keep the Pi still initially.")
print("Press CTRL+C to stop.")
print()

previous_time = time.perf_counter()
sample_count = 0

try:
    while True:
        current_time = time.perf_counter()
        dt = current_time - previous_time
        previous_time = current_time

        accel = sense.get_accelerometer_raw()
        gyro = sense.get_gyroscope_raw()

        sample_count += 1

        print(
            f"Sample: {sample_count:4d} | "
            f"dt: {dt:.4f}s | "
            f"ACC: x={accel['x']:+.3f}, "
            f"y={accel['y']:+.3f}, "
            f"z={accel['z']:+.3f} | "
            f"GYRO: x={gyro['x']:+.3f}, "
            f"y={gyro['y']:+.3f}, "
            f"z={gyro['z']:+.3f}"
        )

        time.sleep(0.05)

except KeyboardInterrupt:
    print("\nSensor test stopped.")
    print(f"Total samples: {sample_count}")
