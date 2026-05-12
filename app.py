"""
app.py — Streamlit Dashboard for Dual-Pipeline Edge AI Surveillance
Split-screen UI: Live Feed (left) + System Dashboard (right)
"""

import os
import sys
import time
import collections
import numpy as np
import cv2
import streamlit as st

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline_b import load_pipeline_b, detect_anomaly

# ─── Page Config ───
st.set_page_config(
    page_title="Edge AI Surveillance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Custom CSS ───
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

.main .block-container { padding-top: 1rem; max-width: 1400px; }
[data-testid="stSidebar"] { display: none; }

.header-title {
    font-family: 'Inter', sans-serif;
    font-size: 1.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #58a6ff, #bc8cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.header-sub {
    font-family: 'Inter', sans-serif;
    color: #8b949e;
    font-size: 0.85rem;
    margin-bottom: 1rem;
}
.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
}
.metric-label {
    font-family: 'Inter', sans-serif;
    color: #8b949e;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    color: #e6edf3;
    font-size: 1.1rem;
    font-weight: 700;
}
.status-dormant {
    background: linear-gradient(135deg, #1a2332, #16213e);
    border: 1px solid #1f6feb44;
    border-radius: 10px;
    padding: 0.8rem;
    text-align: center;
}
.status-active {
    background: linear-gradient(135deg, #3a1a1a, #2d1515);
    border: 1px solid #f8514966;
    border-radius: 10px;
    padding: 0.8rem;
    text-align: center;
}
.status-text {
    font-family: 'Inter', sans-serif;
    font-weight: 700;
    font-size: 1rem;
}
.tensor-display {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #3fb950;
    background: #0d1117;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 0.6rem;
    max-height: 120px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-all;
}
.classification-normal {
    background: linear-gradient(135deg, #1a3a2a, #0d2818);
    border: 2px solid #3fb95088;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
}
.classification-anomaly {
    background: linear-gradient(135deg, #3a1a1a, #2d0d0d);
    border: 2px solid #f8514988;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    animation: pulse 1.5s ease-in-out infinite;
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.7; }
}
</style>
""", unsafe_allow_html=True)

# ─── Header ───
st.markdown('<div class="header-title">🛡️ Dual-Pipeline Edge AI Surveillance</div>', unsafe_allow_html=True)
st.markdown('<div class="header-sub">Patent PoC — Spatial Gating × LSTM Anomaly Detection | Edge Mode: 3 FPS</div>', unsafe_allow_html=True)
st.markdown("---")


# ─── Session State Init ───
if "buffer" not in st.session_state:
    st.session_state.buffer = collections.deque(maxlen=50)
if "gate_status" not in st.session_state:
    st.session_state.gate_status = "CLOSED"
if "pipeline_b_result" not in st.session_state:
    st.session_state.pipeline_b_result = None
if "frame_count" not in st.session_state:
    st.session_state.frame_count = 0
if "use_webcam" not in st.session_state:
    st.session_state.use_webcam = True
if "synthetic_path_index" not in st.session_state:
    st.session_state.synthetic_path_index = 0


# ─── Load Pipeline B Model ───
@st.cache_resource
def get_pipeline_b():
    try:
        return load_pipeline_b()
    except Exception as e:
        st.error(f"Pipeline B model not found. Run `python setup_mock_data.py` first.\n{e}")
        return None, None, None

model, scaler, threshold = get_pipeline_b()


# ─── Load YOLO ───
@st.cache_resource
def get_yolo():
    try:
        from ultralytics import YOLO
        return YOLO("yolov8n.pt")
    except Exception as e:
        st.warning(f"YOLO load issue: {e}")
        return None

yolo_model = get_yolo()


# ─── Synthetic Feed Generator ───
def generate_synthetic_frame(frame_idx):
    """Generate a synthetic frame with a simulated person."""
    w, h = 640, 480
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Grid background
    for x in range(0, w, 40):
        cv2.line(frame, (x, 0), (x, h), (20, 20, 30), 1)
    for y in range(0, h, 40):
        cv2.line(frame, (0, y), (w, y), (20, 20, 30), 1)

    path_type = st.session_state.synthetic_path_index
    t = frame_idx % 180

    if path_type == 0:  # left to right
        cx = int(t / 180 * w)
        cy = h // 2 + int(np.sin(t * 0.05) * 30)
    elif path_type == 1:  # right to left
        cx = int((1 - t / 180) * w)
        cy = h // 2 + int(np.cos(t * 0.05) * 25)
    elif path_type == 2:  # diagonal
        cx = int(t / 180 * w)
        cy = int(t / 180 * h)
    else:  # loitering (stays in center area)
        cx = w // 2 + int(np.sin(t * 0.08) * 40)
        cy = h // 2 + int(np.cos(t * 0.06) * 35)

    cx = np.clip(cx, 30, w - 30)
    cy = np.clip(cy, 60, h - 30)

    # Draw person shape
    cv2.circle(frame, (cx, cy - 40), 15, (100, 200, 255), -1)
    cv2.rectangle(frame, (cx-15, cy-25), (cx+15, cy+20), (100, 200, 255), -1)
    cv2.line(frame, (cx-8, cy+20), (cx-12, cy+50), (100, 200, 255), 3)
    cv2.line(frame, (cx+8, cy+20), (cx+12, cy+50), (100, 200, 255), 3)

    bx1, by1 = cx-30, cy-55
    bx2, by2 = cx+30, cy+55
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 0), 2)
    cv2.putText(frame, "Person 0.92", (bx1, by1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
    cv2.putText(frame, "[SYNTHETIC FEED]", (10, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

    if t == 0 and frame_idx > 0:
        st.session_state.synthetic_path_index = (path_type + 1) % 4

    return frame, cx, cy


# ─── Main Layout ───
col_feed, col_dash = st.columns([1, 1], gap="large")

with col_feed:
    st.markdown("### 📹 Live Feed — Pipeline A")
    feed_placeholder = st.empty()
    stats_placeholder = st.empty()

with col_dash:
    st.markdown("### 📊 System Dashboard")
    pipeline_status_ph = st.empty()
    st.markdown("**Raw Tensor Array (Buffer)**")
    tensor_ph = st.empty()
    st.markdown("---")
    metrics_row = st.columns(2)
    error_ph = metrics_row[0].empty()
    thresh_ph = metrics_row[1].empty()
    st.markdown("---")
    classification_ph = st.empty()
    st.markdown("---")
    tracking_cols = st.columns(2)
    duration_ph = tracking_cols[0].empty()
    buffer_ph = tracking_cols[1].empty()


# ─── Webcam / Synthetic Selection ───
# On cloud (Render), no webcam is available — force synthetic mode
IS_CLOUD = os.environ.get("RENDER") or os.environ.get("PORT")
if IS_CLOUD:
    source_mode = "Synthetic Demo"
    st.info("☁️ Running in cloud mode — Synthetic Demo active")
else:
    source_mode = st.radio("Feed Source", ["Webcam (YOLO)", "Synthetic Demo"], horizontal=True, index=1)

# ─── Start Button ───
if st.button("▶️ Start Surveillance", type="primary", use_container_width=True):
    cap = None
    use_webcam = (source_mode == "Webcam (YOLO)")

    if use_webcam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.warning("⚠️ No webcam detected — switching to Synthetic Demo")
            use_webcam = False
            cap = None

    st.session_state.buffer.clear()
    frame_idx = 0
    stop_btn = st.button("⏹️ Stop", key="stop_btn")

    while not stop_btn:
        current_time = time.time()

        if use_webcam and cap is not None:
            ret, frame = cap.read()
            if not ret:
                st.error("Webcam frame read failed.")
                break
            frame = cv2.resize(frame, (640, 480))

            # YOLO inference
            if yolo_model is not None:
                results = yolo_model(frame, classes=[0], conf=0.5, verbose=False)
                annotated = frame.copy()
                centroids = []
                for r in results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                            conf = float(box.conf[0])
                            cx, cy = int((x1+x2)/2), int((y1+y2)/2)
                            centroids.append((cx, cy))
                            cv2.rectangle(annotated, (x1,y1), (x2,y2), (255,255,0), 2)
                            cv2.circle(annotated, (cx,cy), 5, (0,0,255), -1)
                            cv2.putText(annotated, f"Person {conf:.2f}", (x1,y1-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 2)
                if centroids:
                    st.session_state.buffer.append((current_time, centroids[0][0], centroids[0][1]))
                persons = len(centroids)
            else:
                annotated = frame
                persons = 0
        else:
            # Synthetic mode
            annotated, cx, cy = generate_synthetic_frame(frame_idx)
            st.session_state.buffer.append((current_time, cx, cy))
            persons = 1

        buf = st.session_state.buffer

        # Gating logic
        duration = 0.0
        if len(buf) >= 2:
            duration = buf[-1][0] - buf[0][0]

        gate_open = len(buf) >= 15 and duration >= 5.0

        # Pipeline B
        pb_result = None
        if gate_open and model is not None and scaler is not None:
            coords = np.array([(e[1], e[2]) for e in buf])
            # Pad or truncate to 50 timesteps
            if len(coords) < 50:
                pad = np.tile(coords[-1], (50 - len(coords), 1))
                coords = np.vstack([coords, pad])
            elif len(coords) > 50:
                coords = coords[-50:]
            pb_result = detect_anomaly(model, coords, scaler, threshold)

        # ─── Update UI ───
        rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        feed_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
        stats_placeholder.markdown(
            f'<div class="metric-card"><span class="metric-label">Edge Mode</span> · '
            f'<span class="metric-value">3 FPS</span> · '
            f'Persons: <strong>{persons}</strong></div>',
            unsafe_allow_html=True
        )

        # Pipeline status
        if gate_open:
            pipeline_status_ph.markdown(
                '<div class="status-active"><span class="status-text" style="color:#f85149;">'
                '🔴 Pipeline B: ACTIVE</span></div>', unsafe_allow_html=True
            )
        else:
            pipeline_status_ph.markdown(
                '<div class="status-dormant"><span class="status-text" style="color:#58a6ff;">'
                '💤 Pipeline B: DORMANT</span></div>', unsafe_allow_html=True
            )

        # Tensor display
        raw_arr = [[round(e[1], 1), round(e[2], 1)] for e in buf]
        display_arr = raw_arr[-10:]  # Show last 10
        tensor_ph.markdown(
            f'<div class="tensor-display">{display_arr}\n... ({len(raw_arr)} entries)</div>',
            unsafe_allow_html=True
        )

        # Metrics
        if pb_result:
            error_ph.metric("Reconstruction Error", f"{pb_result['reconstruction_error']:.6f}")
            thresh_ph.metric("Threshold", f"{pb_result['threshold']:.6f}")
            if pb_result["is_anomaly"]:
                classification_ph.markdown(
                    '<div class="classification-anomaly">'
                    '<span class="status-text" style="color:#f85149;font-size:1.2rem;">'
                    '🚨 LOITERING / INTENT DETECTED</span></div>',
                    unsafe_allow_html=True
                )
            else:
                classification_ph.markdown(
                    '<div class="classification-normal">'
                    '<span class="status-text" style="color:#3fb950;font-size:1.2rem;">'
                    '✅ Normal Passing By</span></div>',
                    unsafe_allow_html=True
                )
        else:
            error_ph.metric("Reconstruction Error", "—")
            thresh_ph.metric("Threshold", f"{threshold:.6f}" if threshold else "—")
            classification_ph.markdown(
                '<div class="metric-card" style="text-align:center;">'
                '<span class="metric-label">Awaiting Gate Activation...</span></div>',
                unsafe_allow_html=True
            )

        duration_ph.metric("Tracking Duration", f"{duration:.1f}s / 5.0s")
        buffer_ph.metric("Buffer Size", f"{len(buf)} / {buf.maxlen}")

        frame_idx += 1
        time.sleep(1/3)  # 3 FPS cap

    if cap is not None:
        cap.release()
