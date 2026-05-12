"""
Pipeline A — The Bouncer (Spatial Extraction)
YOLOv8n person detection with centroid tracking and temporal gating.
"""

import time
import collections
import numpy as np
import cv2
from ultralytics import YOLO

# Gate states
GATE_CLOSED = "CLOSED"
GATE_OPEN = "OPEN"


class PersonTracker:
    """
    Tracks person centroids from webcam/video frames using YOLOv8n.
    Maintains a rolling temporal buffer and implements the 5-second gating logic.
    """
    
    def __init__(self, buffer_size: int = 50, gate_threshold_sec: float = 5.0, min_buffer_entries: int = 15):
        """
        Args:
            buffer_size: Max entries in the rolling buffer
            gate_threshold_sec: Seconds of continuous tracking before triggering Pipeline B
            min_buffer_entries: Minimum buffer entries required to trigger gate
        """
        self.model = YOLO("yolov8n.pt")
        self.buffer = collections.deque(maxlen=buffer_size)
        self.gate_threshold_sec = gate_threshold_sec
        self.min_buffer_entries = min_buffer_entries
        self.gate_status = GATE_CLOSED
        self.last_detection_time = None
        self.detection_gap_tolerance = 1.5  # seconds — allows brief occlusions
    
    def process_frame(self, frame: np.ndarray):
        """
        Process a single frame through YOLOv8n person detection.
        
        Args:
            frame: BGR image from OpenCV
        
        Returns:
            Tuple of:
                - annotated_frame: Frame with bounding boxes drawn
                - gate_status: GATE_OPEN or GATE_CLOSED
                - coordinate_array: numpy array of (x, y) centroids if gate is open, else None
                - metadata: dict with tracking stats
        """
        current_time = time.time()
        
        # Run YOLO inference — person class only (class 0)
        results = self.model(frame, classes=[0], conf=0.5, verbose=False)
        
        # Draw bounding boxes and extract centroids
        annotated_frame = frame.copy()
        centroids = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    # Extract bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    
                    # Compute centroid
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    centroids.append((cx, cy))
                    
                    # Draw bounding box — cyan with glow effect
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    
                    # Draw centroid dot
                    cv2.circle(annotated_frame, (cx, cy), 5, (0, 0, 255), -1)
                    
                    # Label
                    label = f"Person {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # Update buffer logic
        if len(centroids) > 0:
            # Take the first detected person's centroid (primary target)
            primary_centroid = centroids[0]
            self.buffer.append((current_time, primary_centroid[0], primary_centroid[1]))
            self.last_detection_time = current_time
        else:
            # No person detected — check if gap exceeds tolerance
            if self.last_detection_time and (current_time - self.last_detection_time) > self.detection_gap_tolerance:
                self.buffer.clear()
                self.last_detection_time = None
        
        # Gating logic
        coordinate_array = None
        if len(self.buffer) >= self.min_buffer_entries:
            duration = self.buffer[-1][0] - self.buffer[0][0]
            if duration >= self.gate_threshold_sec:
                self.gate_status = GATE_OPEN
                # Extract (x, y) array from buffer
                coordinate_array = np.array([(entry[1], entry[2]) for entry in self.buffer])
            else:
                self.gate_status = GATE_CLOSED
        else:
            self.gate_status = GATE_CLOSED
        
        # Compute metadata
        duration = 0.0
        if len(self.buffer) >= 2:
            duration = self.buffer[-1][0] - self.buffer[0][0]
        
        metadata = {
            "persons_detected": len(centroids),
            "buffer_size": len(self.buffer),
            "buffer_max": self.buffer.maxlen,
            "tracking_duration": round(duration, 1),
            "gate_threshold": self.gate_threshold_sec,
            "gate_status": self.gate_status,
        }
        
        # Draw status overlay on frame
        status_color = (0, 255, 0) if self.gate_status == GATE_CLOSED else (0, 0, 255)
        cv2.putText(annotated_frame, f"Gate: {self.gate_status}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(annotated_frame, f"Buffer: {len(self.buffer)}/{self.buffer.maxlen}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(annotated_frame, f"Duration: {duration:.1f}s / {self.gate_threshold_sec}s", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return annotated_frame, self.gate_status, coordinate_array, metadata
    
    def get_raw_buffer(self):
        """Return the raw buffer contents as a list of [x, y] pairs for display."""
        if len(self.buffer) == 0:
            return []
        return [[entry[1], entry[2]] for entry in self.buffer]
    
    def reset(self):
        """Clear the buffer and reset gate status."""
        self.buffer.clear()
        self.gate_status = GATE_CLOSED
        self.last_detection_time = None


class SyntheticFeed:
    """
    Fallback synthetic video feed when no webcam is available.
    Simulates a person (circle) walking across the frame.
    """
    
    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self.frame_count = 0
        self.path_type = "left_to_right"
        self.paths = ["left_to_right", "right_to_left", "diagonal", "loitering"]
        self.path_index = 0
        self.loiter_cx = width // 2
        self.loiter_cy = height // 2
    
    def get_frame(self):
        """Generate a synthetic frame with a moving person indicator."""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Dark background with grid
        for x in range(0, self.width, 40):
            cv2.line(frame, (x, 0), (x, self.height), (20, 20, 30), 1)
        for y in range(0, self.height, 40):
            cv2.line(frame, (0, y), (self.width, y), (20, 20, 30), 1)
        
        # Compute position based on path type
        t = self.frame_count % 200  # cycle every 200 frames
        
        if self.path_type == "left_to_right":
            cx = int(t / 200 * self.width)
            cy = self.height // 2 + int(np.sin(t * 0.05) * 30)
        elif self.path_type == "right_to_left":
            cx = int((1 - t / 200) * self.width)
            cy = self.height // 2 + int(np.cos(t * 0.05) * 25)
        elif self.path_type == "diagonal":
            cx = int(t / 200 * self.width)
            cy = int(t / 200 * self.height)
        else:  # loitering
            cx = self.loiter_cx + int(np.sin(t * 0.1) * 40)
            cy = self.loiter_cy + int(np.cos(t * 0.08) * 35)
        
        cx = np.clip(cx, 30, self.width - 30)
        cy = np.clip(cy, 60, self.height - 30)
        
        # Draw simulated person (body shape)
        # Head
        cv2.circle(frame, (cx, cy - 40), 15, (100, 200, 255), -1)
        # Body
        cv2.rectangle(frame, (cx - 15, cy - 25), (cx + 15, cy + 20), (100, 200, 255), -1)
        # Legs
        cv2.line(frame, (cx - 8, cy + 20), (cx - 12, cy + 50), (100, 200, 255), 3)
        cv2.line(frame, (cx + 8, cy + 20), (cx + 12, cy + 50), (100, 200, 255), 3)
        
        # Simulated bounding box
        bx1, by1 = cx - 30, cy - 55
        bx2, by2 = cx + 30, cy + 55
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 0), 2)
        cv2.putText(frame, "Person 0.92", (bx1, by1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        
        # Label
        cv2.putText(frame, "[SYNTHETIC FEED]", (10, self.height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        
        self.frame_count += 1
        
        # Switch path every 200 frames
        if t == 0 and self.frame_count > 1:
            self.path_index = (self.path_index + 1) % len(self.paths)
            self.path_type = self.paths[self.path_index]
        
        # Return frame and the centroid as a fake detection
        return frame, cx, cy
