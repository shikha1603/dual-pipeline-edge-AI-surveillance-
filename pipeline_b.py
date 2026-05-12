"""
Pipeline B — The Detective (Unsupervised Deep Learning)
LSTM Autoencoder for trajectory anomaly detection using PyTorch.
Trained on normal walking paths; high reconstruction error = anomaly.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lstm_autoencoder.pth")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LSTMAutoencoder(nn.Module):
    """
    LSTM Autoencoder for trajectory reconstruction.

    Architecture:
        Encoder: LSTM(64) compresses sequence to latent vector
        Decoder: LSTM(64) reconstructs the sequence from repeated latent
        Output: Linear(2) for (x, y) reconstruction at each timestep
    """

    def __init__(self, input_dim=2, hidden_dim=64, timesteps=50):
        super().__init__()
        self.timesteps = timesteps
        self.hidden_dim = hidden_dim

        # Encoder
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)

        # Decoder
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        # Output projection
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # Encode: (batch, timesteps, 2) -> (batch, hidden_dim)
        _, (h, _) = self.encoder(x)
        latent = h[-1]  # (batch, hidden_dim)

        # Repeat latent for each timestep
        repeated = latent.unsqueeze(1).repeat(1, self.timesteps, 1)  # (batch, timesteps, hidden_dim)

        # Decode
        decoded, _ = self.decoder(repeated)

        # Project to output features
        output = self.output_layer(decoded)  # (batch, timesteps, 2)
        return output


def build_model(timesteps=50, features=2):
    """Construct the LSTM autoencoder."""
    model = LSTMAutoencoder(input_dim=features, hidden_dim=64, timesteps=timesteps)
    model.to(DEVICE)
    return model


def train_model(model, X_train_np, epochs=50, batch_size=32, lr=1e-3):
    """
    Train the autoencoder on normal trajectory data.

    Args:
        model: LSTMAutoencoder instance
        X_train_np: numpy array of shape (n_samples, timesteps, 2)
        epochs: Maximum training epochs
        batch_size: Training batch size
        lr: Learning rate

    Returns:
        List of epoch losses
    """
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Split into train/val (85/15)
    n = len(X_train_np)
    split = int(n * 0.85)
    X_train_t = torch.FloatTensor(X_train_np[:split]).to(DEVICE)
    X_val_t = torch.FloatTensor(X_train_np[split:]).to(DEVICE)

    best_val_loss = float("inf")
    patience_counter = 0
    patience = 5
    losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        # Shuffle
        perm = torch.randperm(len(X_train_t))
        X_train_t = X_train_t[perm]

        for i in range(0, len(X_train_t), batch_size):
            batch = X_train_t[i:i + batch_size]
            optimizer.zero_grad()
            output = model(batch)
            loss = criterion(output, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_loss = criterion(val_out, X_val_t).item()

        losses.append(avg_loss)
        print(f"  Epoch {epoch + 1}/{epochs} — Train Loss: {avg_loss:.6f} — Val Loss: {val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    return losses


def compute_threshold(model, X_train_np, sigma_multiplier=2.0):
    """
    Compute anomaly threshold from training data.
    threshold = mean(errors) + sigma_multiplier * std(errors)
    """
    model.eval()
    X_t = torch.FloatTensor(X_train_np).to(DEVICE)

    with torch.no_grad():
        reconstructions = model(X_t).cpu().numpy()

    mse_per_sample = np.mean(np.power(X_train_np - reconstructions, 2), axis=(1, 2))
    threshold = float(np.mean(mse_per_sample) + sigma_multiplier * np.std(mse_per_sample))
    return threshold


def save_model_artifacts(model, scaler, threshold):
    """Save model, scaler, and config to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    config = {"threshold": threshold}
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[Pipeline B] Saved model to {MODEL_PATH}")
    print(f"[Pipeline B] Saved scaler to {SCALER_PATH}")
    print(f"[Pipeline B] Threshold = {threshold:.6f}")


def load_pipeline_b():
    """Load all Pipeline B artifacts from disk."""
    model = build_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    scaler = joblib.load(SCALER_PATH)
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)
    threshold = config["threshold"]
    print(f"[Pipeline B] Loaded model, scaler, threshold={threshold:.6f}")
    return model, scaler, threshold


def detect_anomaly(model, sequence, scaler, threshold):
    """
    Run anomaly detection on a single trajectory sequence.

    Args:
        model: Trained LSTMAutoencoder
        sequence: Raw (timesteps, 2) array of (x, y) coordinates
        scaler: Fitted MinMaxScaler
        threshold: Anomaly threshold

    Returns:
        Dict with reconstruction_error, is_anomaly, classification
    """
    model.eval()
    seq_scaled = scaler.transform(sequence)
    seq_t = torch.FloatTensor(seq_scaled).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        reconstruction = model(seq_t).cpu().numpy()

    error = float(np.mean(np.power(seq_scaled.reshape(1, -1, 2) - reconstruction, 2)))

    is_anomaly = error >= threshold
    classification = "🚨 Loitering / Intent Detected" if is_anomaly else "✅ Normal Passing By"

    return {
        "reconstruction_error": round(error, 6),
        "threshold": round(threshold, 6),
        "is_anomaly": is_anomaly,
        "classification": classification,
    }
