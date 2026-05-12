<div align="center">

# 🛡️ Dual-Pipeline Edge AI Surveillance System

### Spatial-Gating × LSTM Anomaly Detection for Intelligent Edge Devices

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://ultralytics.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

**A proof-of-concept for a patented dual-pipeline architecture that uses spatial gating to activate deep learning anomaly detection only when needed — minimizing compute on resource-constrained edge devices.**

[Getting Started](#-quick-start) · [Architecture](#-architecture) · [Demo](#-demo-screenshots) · [Deploy](#-deploy-to-render) · [How It Works](#-how-it-works)

</div>

---

## 🎯 The Problem

Traditional surveillance systems run **heavy deep-learning models continuously** on every frame, even when nothing is happening. This wastes power, compute, and bandwidth — making them impractical for edge devices with limited resources.

## 💡 The Solution

This system implements a **dual-pipeline gating architecture** that intelligently activates expensive inference only when a subject warrants analysis:

| Pipeline | Codename | What It Does | Compute Cost |
|:--------:|:--------:|:-------------|:------------:|
| **A** | 🚪 The Bouncer | YOLOv8n person detection → centroid tracking → temporal buffer | 🟢 Low |
| **B** | 🔍 The Detective | LSTM Autoencoder anomaly detection on movement trajectories | 🔴 High |

> **Key Insight:** Pipeline B remains *dormant* until Pipeline A confirms a person has been continuously tracked for **≥ 5 seconds**. This spatial-temporal gate ensures expensive LSTM inference only runs when there's genuine activity to analyze.

---

## 🏗️ Architecture

<div align="center">
<img src="assets/architecture.png" alt="System Architecture" width="700">
</div>

```
                    ┌────────────────────┐
                    │   WEBCAM / VIDEO   │
                    └────────┬───────────┘
                             │
                             ▼
              ┌──────────────────────────┐
              │   PIPELINE A (Bouncer)   │
              │   ● YOLOv8n · 3 FPS      │
              │   ● Person Detection     │
              │   ● Centroid Extraction  │
              │   ● Rolling Buffer (50)  │
              └──────────┬───────────────┘
                         │
                         ▼
              ┌──────────────────────────┐
              │     GATING LOGIC         │
              │   Duration ≥ 5s ?        │──── NO ──▶ Clear buffer
              │   Buffer ≥ 15 entries?   │            Pipeline B sleeps 💤
              └──────────┬───────────────┘
                         │ YES
                         ▼
              ┌──────────────────────────┐
              │  PIPELINE B (Detective)  │
              │   ● LSTM Autoencoder     │
              │   ● Reconstruct path     │
              │   ● Compute MSE error    │
              └──────────┬───────────────┘
                         │
                ┌────────┴────────┐
                ▼                 ▼
       ✅ Normal Path      🚨 Anomaly Detected
       "Passing By"        "Loitering / Intent"
```

---

## 🖥️ Demo Screenshots

### Initial State — Awaiting Detection
<div align="center">
<img src="assets/dashboard_initial.png" alt="Dashboard Initial State" width="800">
</div>

<br>

### Active State — Loitering Detected 🚨
<div align="center">
<img src="assets/dashboard_running.png" alt="Dashboard Active - Loitering Detected" width="800">
</div>

---

## 📂 Project Structure

```
DualPipeline-EdgeAI-Surveillance/
│
├── app.py                    # 🖥️  Streamlit dashboard (entry point)
├── pipeline_a.py             # 🚪 YOLOv8n detection + centroid tracking
├── pipeline_b.py             # 🔍 LSTM Autoencoder (PyTorch)
├── setup_mock_data.py        # 🏭 Synthetic data generator + model trainer
│
├── requirements.txt          # 📦 Python dependencies
├── build.sh                  # 🔧 Render build script
├── render.yaml               # ☁️  Render deployment blueprint
├── .python-version           # 🐍 Python version pin (3.11.9)
├── .streamlit/
│   └── config.toml           # 🎨 Dark theme + server config
│
├── models/                   # 🧠 Trained model artifacts (auto-generated)
│   ├── lstm_autoencoder.pth  #    LSTM Autoencoder weights
│   ├── scaler.pkl            #    MinMaxScaler (fitted)
│   └── config.json           #    Anomaly threshold config
│
├── data/                     # 📊 Training data (auto-generated)
│   └── normal_paths.csv      #    500 synthetic walking trajectories
│
├── assets/                   # 🖼️  Documentation assets
│   ├── architecture.png
│   ├── dashboard_initial.png
│   └── dashboard_running.png
│
├── LICENSE                   # 📄 MIT License
└── README.md                 # 📖 You are here
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+** (tested on 3.11 and 3.14)
- **Webcam** (optional — synthetic demo mode available)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/DualPipeline-EdgeAI-Surveillance.git
cd DualPipeline-EdgeAI-Surveillance

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate       # Linux/Mac
# venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate synthetic data & train the LSTM model
python setup_mock_data.py

# 5. Launch the dashboard
streamlit run app.py
```

### Expected Training Output

```
============================================================
  DUAL-PIPELINE EDGE AI — MOCK DATA SETUP
============================================================

[1/4] Generating synthetic normal walking paths...
  Generated 500 paths, 50 timesteps

[2/4] Saving to CSV...
  Saved 500 paths (25000 rows) to data/normal_paths.csv

[3/4] Normalizing and training LSTM Autoencoder...
  Epoch  1/50 — Train Loss: 0.063221 — Val Loss: 0.063010
  ...
  Epoch 50/50 — Train Loss: 0.002956 — Val Loss: 0.002724

[4/4] Computing threshold and saving...
  Threshold = 0.007106

============================================================
  SETUP COMPLETE — Run: streamlit run app.py
============================================================
```

---

## ☁️ Deploy to Render

This project is pre-configured for **one-click deployment** on [Render](https://render.com).

### Option 1: Blueprint (Recommended)

1. Push the repo to GitHub
2. On Render: **New → Blueprint → Select your repo**
3. Render auto-detects `render.yaml` and handles everything

### Option 2: Manual Setup

| Setting | Value |
|---------|-------|
| **Runtime** | Python |
| **Build Command** | `bash build.sh` |
| **Start Command** | `streamlit run app.py --server.port $PORT --server.headless true --server.address 0.0.0.0` |

> **Note:** The build script automatically generates the training data and pre-trains the LSTM model during the build phase.

---

## 🔬 How It Works

### Pipeline A — The Bouncer

1. Captures frames from webcam (or synthetic feed) at **3 FPS** (simulated edge mode)
2. Runs **YOLOv8n** inference — detects only `Person` (COCO class 0, confidence ≥ 0.5)
3. Extracts bounding box **centroids**: `cx = (x1+x2)/2`, `cy = (y1+y2)/2`
4. Stores centroids in a **rolling deque buffer** (max 50 entries) with timestamps
5. **Gating Logic**: If tracking duration ≥ 5s AND buffer ≥ 15 entries → activates Pipeline B

### Pipeline B — The Detective

1. Takes the centroid trajectory array from Pipeline A
2. Normalizes coordinates using a pre-fitted **MinMaxScaler**
3. Feeds through a trained **LSTM Autoencoder**
4. Computes **reconstruction error** (MSE between input and output)
5. Classifies based on threshold:
   - `error < threshold` → ✅ **Normal Passing By**
   - `error ≥ threshold` → 🚨 **Loitering / Intent Detected**

### LSTM Autoencoder Architecture

```
Input (batch, 50, 2)
    │
    ▼
┌─────────────────┐
│ LSTM Encoder     │   64 hidden units
│ (compress)       │   → latent vector (batch, 64)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ RepeatVector     │   Repeat latent × 50 timesteps
│ (bottleneck)     │   → (batch, 50, 64)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ LSTM Decoder     │   64 hidden units
│ (reconstruct)   │   → (batch, 50, 64)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Linear Output   │   Dense(2)
│ (x, y coords)   │   → (batch, 50, 2)
└─────────────────┘
```

### Why Unsupervised?

The model is trained **only on normal walking paths**. It learns what "normal" movement looks like. When it encounters an anomalous pattern (loitering, circling, erratic movement), it fails to reconstruct it accurately — resulting in a high reconstruction error that triggers the alert.

---

## ⚙️ Configuration

| Parameter | Default | Location | Description |
|-----------|:-------:|----------|-------------|
| `buffer_size` | `50` | `pipeline_a.py` | Max entries in rolling centroid buffer |
| `gate_threshold_sec` | `5.0` | `pipeline_a.py` | Seconds of tracking before triggering Pipeline B |
| `min_buffer_entries` | `15` | `pipeline_a.py` | Minimum buffer size for gate activation |
| `sigma_multiplier` | `2.0` | `setup_mock_data.py` | Threshold = mean + N×σ of training errors |
| `YOLO confidence` | `0.5` | `app.py` | Minimum detection confidence |
| `FPS cap` | `3` | `app.py` | Simulated edge device framerate |
| `LSTM hidden_dim` | `64` | `pipeline_b.py` | LSTM hidden layer size |
| `Training epochs` | `50` | `setup_mock_data.py` | Max autoencoder training epochs |

---

## 🧪 Demo Modes

| Mode | When to Use |
|------|-------------|
| **🎥 Webcam (YOLO)** | Local testing with a real camera — full YOLOv8n inference |
| **🤖 Synthetic Demo** | No camera needed — simulated person walking/loitering |

The synthetic demo cycles through 4 trajectory types:

| # | Path Type | Expected Classification |
|:-:|-----------|:----------------------:|
| 1 | Left → Right | ✅ Normal |
| 2 | Right → Left | ✅ Normal |
| 3 | Diagonal traversal | ✅ Normal |
| 4 | **Loitering in center** | 🚨 Anomaly |

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|:----------:|---------|
| Object Detection | ![YOLOv8](https://img.shields.io/badge/-YOLOv8n-00FFFF?style=flat-square) | Real-time person detection |
| Anomaly Detection | ![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) | LSTM Autoencoder |
| Computer Vision | ![OpenCV](https://img.shields.io/badge/-OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white) | Frame processing & drawing |
| Dashboard | ![Streamlit](https://img.shields.io/badge/-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) | Real-time web UI |
| ML Preprocessing | ![scikit-learn](https://img.shields.io/badge/-scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) | Data normalization |
| Data Handling | ![NumPy](https://img.shields.io/badge/-NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![Pandas](https://img.shields.io/badge/-Pandas-150458?style=flat-square&logo=pandas&logoColor=white) | Array operations & CSV I/O |

---

## 🤝 Contributing

Contributions are welcome! Here's how:

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature/amazing-feature`
3. **Commit** your changes: `git commit -m 'Add amazing feature'`
4. **Push** to the branch: `git push origin feature/amazing-feature`
5. **Open** a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## ⚠️ Disclaimer

This is a **proof-of-concept** for research and educational purposes only. It is not intended for production surveillance deployment. Always ensure compliance with local privacy laws and regulations when working with any surveillance technology.

---

<div align="center">

**Built with ❤️ using PyTorch, YOLOv8, and Streamlit**

⭐ Star this repo if you find it useful!

</div>
