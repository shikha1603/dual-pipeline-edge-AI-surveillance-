"""
setup_mock_data.py — Mock Data Generation & Model Pre-Training
Generates synthetic "normal walking path" CSV data and pre-trains
the LSTM Autoencoder so the PoC is runnable immediately.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pipeline_b import build_model, train_model, compute_threshold, save_model_artifacts

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_PATH = os.path.join(DATA_DIR, "normal_paths.csv")

FRAME_W, FRAME_H = 640, 480
TIMESTEPS = 50
NUM_PATHS = 500
NOISE_STD = 8.0


def generate_linear_path(start, end, steps, noise_std):
    xs = np.linspace(start[0], end[0], steps) + np.random.normal(0, noise_std, steps)
    ys = np.linspace(start[1], end[1], steps) + np.random.normal(0, noise_std, steps)
    return np.column_stack([xs, ys])


def generate_curved_path(start, end, steps, noise_std):
    t = np.linspace(0, 1, steps)
    mid_x = (start[0] + end[0]) / 2 + 0.3 * FRAME_H * np.random.choice([-1, 1])
    mid_y = (start[1] + end[1]) / 2 + 0.1 * FRAME_W * np.random.choice([-1, 1])
    xs = (1-t)**2 * start[0] + 2*(1-t)*t*mid_x + t**2 * end[0] + np.random.normal(0, noise_std, steps)
    ys = (1-t)**2 * start[1] + 2*(1-t)*t*mid_y + t**2 * end[1] + np.random.normal(0, noise_std, steps)
    return np.column_stack([xs, ys])


def generate_normal_paths(num_paths):
    paths = []
    for i in range(num_paths):
        pt = i % 8
        m = 50
        ry = lambda: np.random.randint(m, FRAME_H - m)
        rx = lambda: np.random.randint(m, FRAME_W - m)
        if pt == 0: path = generate_linear_path((0, ry()), (FRAME_W, ry()), TIMESTEPS, NOISE_STD)
        elif pt == 1: path = generate_linear_path((FRAME_W, ry()), (0, ry()), TIMESTEPS, NOISE_STD)
        elif pt == 2: path = generate_linear_path((rx(), 0), (rx(), FRAME_H), TIMESTEPS, NOISE_STD)
        elif pt == 3: path = generate_linear_path((rx(), FRAME_H), (rx(), 0), TIMESTEPS, NOISE_STD)
        elif pt == 4: path = generate_linear_path((m, m), (FRAME_W-m, FRAME_H-m), TIMESTEPS, NOISE_STD)
        elif pt == 5: path = generate_linear_path((FRAME_W-m, FRAME_H-m), (m, m), TIMESTEPS, NOISE_STD)
        elif pt == 6: path = generate_curved_path((0, ry()), (FRAME_W, ry()), TIMESTEPS, NOISE_STD)
        else: path = generate_curved_path((FRAME_W, ry()), (0, ry()), TIMESTEPS, NOISE_STD)
        path[:, 0] = np.clip(path[:, 0], 0, FRAME_W)
        path[:, 1] = np.clip(path[:, 1], 0, FRAME_H)
        paths.append(path)
    return np.array(paths)


def save_to_csv(paths, csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    rows = []
    for pid, path in enumerate(paths):
        for step, (x, y) in enumerate(path):
            rows.append({"path_id": pid, "step": step, "x": round(x, 2), "y": round(y, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"[Setup] Saved {len(paths)} paths ({len(rows)} rows) to {csv_path}")


def main():
    print("=" * 60)
    print("  DUAL-PIPELINE EDGE AI — MOCK DATA SETUP")
    print("=" * 60)

    print("\n[1/4] Generating synthetic normal walking paths...")
    paths = generate_normal_paths(NUM_PATHS)
    print(f"  Generated {paths.shape[0]} paths, {paths.shape[1]} timesteps")

    print("\n[2/4] Saving to CSV...")
    save_to_csv(paths, CSV_PATH)

    print("\n[3/4] Normalizing and training LSTM Autoencoder...")
    all_points = paths.reshape(-1, 2)
    scaler = MinMaxScaler()
    scaler.fit(all_points)
    paths_scaled = np.array([scaler.transform(p) for p in paths])

    model = build_model(timesteps=TIMESTEPS, features=2)
    print(model)
    train_model(model, paths_scaled, epochs=50, batch_size=32)

    print("\n[4/4] Computing threshold and saving...")
    threshold = compute_threshold(model, paths_scaled, sigma_multiplier=2.0)
    save_model_artifacts(model, scaler, threshold)

    print("\n" + "=" * 60)
    print("  SETUP COMPLETE — Run: streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
