import time
import numpy as np
from sense_hat import SenseHat

sense = SenseHat()
sense.clear()

for _ in range(10):
    sense.get_accelerometer_raw()
    sense.get_gyroscope_raw()

print("1) Hold Pi still for 3 seconds...")
ts, accs, gyros = [], [], []
t0 = time.perf_counter()
while time.perf_counter() - t0 < 3.0:
    t = time.perf_counter()
    a = sense.get_accelerometer_raw()
    g = sense.get_gyroscope_raw()
    ts.append(t)
    accs.append([a['x'], a['y'], a['z']])
    gyros.append([g['x'], g['y'], g['z']])

dt = np.diff(ts)
accs, gyros = np.array(accs), np.array(gyros)
print(f"Samples: {len(ts)} | Rate: {1.0/dt.mean():.1f} Hz | Mean dt: {dt.mean()*1000:.2f} ms (min {dt.min()*1000:.2f}, max {dt.max()*1000:.2f})")
print(f"Stationary Acc mean (g):      {accs.mean(axis=0).round(3)}")
print(f"Stationary Gyro mean (rad/s): {gyros.mean(axis=0).round(3)}")

print("\n2) Rotate and move the Pi in your hand for 4 seconds...")
accs_m, gyros_m = [], []
t0 = time.perf_counter()
while time.perf_counter() - t0 < 4.0:
    a = sense.get_accelerometer_raw()
    g = sense.get_gyroscope_raw()
    accs_m.append([a['x'], a['y'], a['z']])
    gyros_m.append([g['x'], g['y'], g['z']])

accs_m, gyros_m = np.array(accs_m), np.array(gyros_m)
print(f"Moving Acc range (max-min) [x,y,z]:  {(accs_m.max(axis=0) - accs_m.min(axis=0)).round(3)}")
print(f"Moving Gyro range (max-min) [x,y,z]: {(gyros_m.max(axis=0) - gyros_m.min(axis=0)).round(3)}")
