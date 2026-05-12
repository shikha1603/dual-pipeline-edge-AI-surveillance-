# 🛡️ Dual-Pipeline Edge AI Surveillance System

> **Patent PoC** — A spatial-gating, dual-pipeline architecture for intelligent edge surveillance that activates deep learning only when needed, minimizing compute on resource-constrained devices.

<p align="center">
  <img src="assets/architecture.png" alt="System Architecture" width="700">
</p>

---

## 🧠 Core Concept

Traditional surveillance systems run heavy deep-learning models **continuously**, wasting power and compute on empty frames. This system solves that with a **dual-pipeline gating architecture**:

| Pipeline | Codename | Purpose | Compute Cost |
|----------|----------|---------|--------------|
| **Pipeline A** | The Bouncer | YOLOv8n person detection → centroid extraction → temporal tracking | 🟢 Low (runs always at 3 FPS) |
| **Pipeline B** | The Detective | LSTM Autoencoder anomaly detection on movement trajectories | 🔴 High (activated only when needed) |

**The Gating Logic:** Pipeline B is *dormant* until Pipeline A confirms a person has been tracked continuously for **≥ 5 seconds**. This spatial-temporal gate ensures the expensive LSTM inference only runs when there's a genuine subject to analyze.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        WEBCAM / VIDEO FEED                       │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
        ┌──────────────────────────┐
        │   PIPELINE A (Bouncer)   │
        │   YOLOv8n · 3 FPS        │
        │   Person Detection        │
        │   Centroid Extraction     │
        │   Rolling Buffer (50)     │
        └──────────┬───────────────┘
                   │
                   ▼
        ┌──────────────────────────┐
        │   GATING LOGIC           │
        │   Duration ≥ 5s?         │──── NO ───▶ Buffer cleared
        │   Buffer ≥ 15 entries?   │             Pipeline B sleeps
        └──────────┬───────────────┘
                   │ YES
                   ▼
        ┌──────────────────────────┐
        │   PIPELINE B (Detective) │
        │   LSTM Autoencoder       │
        │   Trajectory → Reconstruct│
        │   Error > Threshold?     │
        └──────────┬───────────────┘
                   │
          ┌────────┴────────┐
          ▼                 ▼
    ✅ Normal           🚨 Anomaly
    Passing By          Loitering/Intent
```

---

## 🖥️ Dashboard UI

The Streamlit dashboard provides a real-time split-screen view:

```
┌────────────────────────────┬────────────────────────────┐
│  📹 Live Feed (3 FPS)      │  📊 System Dashboard       │
│                            │                            │
│  Webcam + YOLO Bounding    │  Pipeline B: DORMANT 💤    │
│  Boxes + Centroid Dots     │  Raw Tensor Array [x, y]   │
│                            │  Reconstruction Error      │
│  Edge Mode: 3 FPS          │  Anomaly Threshold         │
│  Persons Detected: N       │  Classification Result     │
│                            │  Tracking Duration / Buffer│
└────────────────────────────┴────────────────────────────┘
```

---

## 📂 Project Structure

```
DualPipeline-EdgeAI-Surveillance/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
│
├── setup_mock_data.py        # Generate synthetic data & train model
├── pipeline_a.py             # YOLOv8n detection + centroid tracking
├── pipeline_b.py             # LSTM Autoencoder (PyTorch)
├── app.py                    # Streamlit dashboard (entry point)
│
├── models/                   # Trained model artifacts (generated)
│   ├── lstm_autoencoder.pth
│   ├── scaler.pkl
│   └── config.json
│
├── data/                     # Synthetic training data (generated)
│   └── normal_paths.csv
│
└── assets/                   # Documentation assets
    └── architecture.png
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+ (tested on 3.14)
- Webcam (optional — synthetic demo mode available)

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/DualPipeline-EdgeAI-Surveillance.git
cd DualPipeline-EdgeAI-Surveillance

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data & train the LSTM model
python setup_mock_data.py

# Launch the dashboard
streamlit run app.py
```

### First Run Output

```
============================================================
  DUAL-PIPELINE EDGE AI — MOCK DATA SETUP
============================================================

[1/4] Generating synthetic normal walking paths...
  Generated 500 paths, 50 timesteps

[2/4] Saving to CSV...

[3/4] Normalizing and training LSTM Autoencoder...
  Epoch 1/50 — Train Loss: 0.063 — Val Loss: 0.063
  ...
  Epoch 50/50 — Train Loss: 0.003 — Val Loss: 0.003

[4/4] Computing threshold and saving...
  Threshold = 0.007106

============================================================
  SETUP COMPLETE — Run: streamlit run app.py
============================================================
```

---

## 🔬 How It Works

### Pipeline A — The Bouncer
1. Captures frames from webcam (or synthetic feed) at **3 FPS**
2. Runs **YOLOv8n** inference detecting only `Person` (COCO class 0)
3. Extracts bounding box **centroids** `(cx, cy)` for each detection
4. Stores centroids in a **rolling deque buffer** (max 50 entries) with timestamps
5. **Gating Logic**: If tracking duration ≥ 5s AND buffer ≥ 15 entries → activates Pipeline B

### Pipeline B — The Detective
1. Takes the centroid trajectory array from Pipeline A
2. Normalizes coordinates using a pre-fitted **MinMaxScaler**
3. Feeds through a **LSTM Autoencoder** (Encoder → Bottleneck → Decoder)
4. Computes **reconstruction error** (MSE between input and output)
5. If `error ≥ threshold` → 🚨 **Anomaly** (Loitering/Intent Detected)
6. If `error < threshold` → ✅ **Normal** (Passing By)

### LSTM Autoencoder Architecture
```
Input(50, 2)
  → LSTM(64, ReLU)           # Encoder — compresses to latent vector
  → RepeatVector(50)          # Bottleneck — repeats for each timestep
  → LSTM(64, ReLU)           # Decoder — reconstructs sequence
  → Linear(2)                # Output — (x, y) per timestep
```

---

## ⚙️ Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `buffer_size` | 50 | Max entries in rolling centroid buffer |
| `gate_threshold_sec` | 5.0 | Seconds of tracking to trigger Pipeline B |
| `min_buffer_entries` | 15 | Minimum buffer size for gate activation |
| `sigma_multiplier` | 2.0 | Threshold = mean + N×σ of training errors |
| `YOLO confidence` | 0.5 | Minimum detection confidence |
| `FPS cap` | 3 | Simulated edge device framerate |

---

## 🧪 Demo Modes

| Mode | Description |
|------|-------------|
| **Webcam (YOLO)** | Live webcam feed with real YOLOv8n person detection |
| **Synthetic Demo** | Simulated person walking/loitering — no camera needed |

The synthetic demo cycles through 4 path types:
1. Left → Right (normal)
2. Right → Left (normal)
3. Diagonal traversal (normal)
4. **Loitering** in center area (anomaly)

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Object Detection | [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) |
| Anomaly Detection | [PyTorch](https://pytorch.org/) LSTM Autoencoder |
| Computer Vision | [OpenCV](https://opencv.org/) |
| Dashboard | [Streamlit](https://streamlit.io/) |
| Data Processing | NumPy, Pandas, scikit-learn |

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## ⚠️ Disclaimer

This is a **proof-of-concept** for research and demonstration purposes. It is not intended for production surveillance deployment. Always ensure compliance with local privacy laws and regulations when deploying any surveillance technology.
