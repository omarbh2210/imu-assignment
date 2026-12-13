import numpy as np

FEATURE_STATS = ["mean", "std", "min", "max", "range", "rms", "energy"]
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "acc_mag", "gyro_mag"]

def extract_window_features(window_6col: np.ndarray) -> np.ndarray:
    """
    window_6col: shape (W, 6) -> [acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z]
    Returns 1D feature vector of length 56 (8 channels x 7 stats).
    """
    acc = window_6col[:, :3]
    gyro = window_6col[:, 3:6]

    acc_mag = np.linalg.norm(acc, axis=1, keepdims=True)
    gyro_mag = np.linalg.norm(gyro, axis=1, keepdims=True)

    data = np.hstack([acc, gyro, acc_mag, gyro_mag])  # shape (W, 8)

    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    min_v = np.min(data, axis=0)
    max_v = np.max(data, axis=0)
    ptp = max_v - min_v
    rms = np.sqrt(np.mean(data ** 2, axis=0))
    energy = np.mean(data ** 2, axis=0)

    return np.concatenate([mean, std, min_v, max_v, ptp, rms, energy])
