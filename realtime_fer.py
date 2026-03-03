"""
realtime_fer.py
---------------
Real-time Facial Emotion Recognition GUI application.

Features
────────
• Live webcam capture via OpenCV
• DNN-based face detector (OpenCV Caffe SSD) with Haar-cascade fallback
• CNN emotion model inference (emotion_model.h5)
• Multi-face support – each face gets its own label + confidence
• Tkinter GUI with:
    - Live annotated video feed
    - Start / Stop toggle
    - Save Screenshot button
    - Analytics panel: bar chart + stats table (updates every 30 frames)
• Threading: video loop runs in a daemon thread; GUI on main thread
• GPU inference if available (TF auto-selects)

Usage
─────
    python realtime_fer.py [--model emotion_model.h5] [--camera 0]
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import threading
import queue
import urllib.request
import logging
from collections import deque
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib
matplotlib.use("Agg")           # off-screen rendering (embedded in Tk)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Suppress TF verbosity
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess

# ────────────────────────────────────────────────────────────────────────────────
# Constants
# ────────────────────────────────────────────────────────────────────────────────
# Order MUST match Keras alphabetical folder detection used during training:
# flow_from_directory auto-sorts: angry(0) disgust(1) fear(2) happy(3) neutral(4) sad(5) surprise(6)
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
ANALYTICS_UPDATE_EVERY = 30         # frames between analytics refreshes
HISTORY_SECONDS        = 60         # rolling window for timeline
FRAME_QUEUE_MAX        = 2          # max queued frames (keep latency low)

# Colour palette for bounding boxes / chart bars (BGR for OpenCV)
EMOTION_COLORS_BGR: dict[str, tuple] = {
    "Angry":    (0,   0,   220),
    "Disgust":  (0,   140, 0  ),
    "Fear":     (128, 0,   128),
    "Happy":    (0,   200, 220),
    "Sad":      (200, 120, 0  ),
    "Surprise": (0,   180, 255),
    "Neutral":  (180, 180, 180),
}
# RGB for Matplotlib
EMOTION_COLORS_RGB: dict[str, str] = {
    "Angry":    "#DC143C",
    "Disgust":  "#228B22",
    "Fear":     "#8B008B",
    "Happy":    "#00BFFF",
    "Sad":      "#FF8C00",
    "Surprise": "#FFD700",
    "Neutral":  "#A9A9A9",
}

# DNN face detector model URLs (Caffe SSD)
PROTOTXT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "samples/dnn/face_detector/deploy.prototxt"
)
CAFFEMODEL_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
    "res10_300x300_ssd_iter_140000.caffemodel"
)
PROTOTXT_PATH   = os.path.join(os.path.dirname(__file__), "deploy.prototxt")
CAFFEMODEL_PATH = os.path.join(os.path.dirname(__file__), "res10_300x300_ssd.caffemodel")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────────
# Utilities
# ────────────────────────────────────────────────────────────────────────────────

def download_if_missing(url: str, dest: str):
    """Download a file if it doesn't exist locally."""
    if not os.path.isfile(dest):
        log.info(f"Downloading {os.path.basename(dest)} …")
        try:
            urllib.request.urlretrieve(url, dest)
            log.info(f"Saved → {dest}")
        except Exception as exc:
            log.warning(f"Could not download {url}: {exc}")


def load_face_detector():
    """
    Try to load the OpenCV DNN (Caffe SSD) face detector.
    Falls back to Haar cascades if the model files are unavailable.
    Returns (detector, detector_type) where detector_type is 'dnn' or 'haar'.
    """
    download_if_missing(PROTOTXT_URL,   PROTOTXT_PATH)
    download_if_missing(CAFFEMODEL_URL, CAFFEMODEL_PATH)

    if os.path.isfile(PROTOTXT_PATH) and os.path.isfile(CAFFEMODEL_PATH):
        try:
            net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, CAFFEMODEL_PATH)
            log.info("DNN face detector loaded.")
            return net, "dnn"
        except Exception as exc:
            log.warning(f"DNN load failed: {exc}. Falling back to Haar cascades.")

    # Haar cascade fallback
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise RuntimeError("Could not load Haar cascade face detector.")
    log.info("Haar cascade face detector loaded (fallback).")
    return cascade, "haar"


def detect_faces_dnn(net, frame: np.ndarray, conf_threshold: float = 0.5):
    """Return list of (x, y, w, h) using OpenCV DNN detector."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)), 1.0, (300, 300),
        (104.0, 177.0, 123.0)
    )
    net.setInput(blob)
    detections = net.forward()
    faces = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < conf_threshold:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 > x1 and y2 > y1:
            faces.append((x1, y1, x2 - x1, y2 - y1))
    return faces


def detect_faces_haar(cascade, frame: np.ndarray):
    """Return list of (x, y, w, h) using Haar cascade detector."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    return list(faces) if len(faces) > 0 else []


def preprocess_face(
    frame: np.ndarray,
    x: int, y: int, w: int, h: int,
    img_size: int = 48,
    use_rgb: bool = False,
) -> np.ndarray:
    """
    Crop, resize, and prepare face ROI for model inference.

    Pixel scaling MUST match training exactly:
      RGB models (ResNet50 trained with resnet.preprocess_input):
        Training pipeline: flow_from_directory (RGB) → preprocess_input
        preprocess_input zero-centers by subtracting ImageNet BGR means.
        We must apply the exact same transform here.

      Grayscale models (simple CNNs trained with rescale=1/255):
        Divide by 255 to match training normalisation.
    """
    roi = frame[y: y + h, x: x + w]
    roi = cv2.resize(roi, (img_size, img_size))
    if use_rgb:
        # Convert BGR (OpenCV) → RGB (matches flow_from_directory color_mode='rgb')
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        roi = roi.astype(np.float32)
        roi = resnet_preprocess(roi)             # zero-center by ImageNet means
        roi = roi[np.newaxis]                    # (1, H, W, 3)
    else:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32) / 255.0  # simple CNN expects [0, 1]
        roi = gray[np.newaxis, ..., np.newaxis]  # (1, H, W, 1)
    return roi


def draw_overlay(
    frame: np.ndarray,
    faces: list[tuple],
    predictions: list[tuple[str, float]],
):
    """Draw bounding boxes and emotion labels on the frame (in-place)."""
    for (x, y, w, h), (emotion, conf) in zip(faces, predictions):
        color = EMOTION_COLORS_BGR.get(emotion, (255, 255, 255))
        # Bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        # Label background
        label = f"{emotion}  {conf * 100:.1f}%"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(frame, (x, y - lh - baseline - 6), (x + lw + 4, y), color, -1)
        cv2.putText(
            frame, label,
            (x + 2, y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (255, 255, 255), 2, cv2.LINE_AA,
        )
    return frame


# ────────────────────────────────────────────────────────────────────────────────
# Video processing thread
# ────────────────────────────────────────────────────────────────────────────────

class VideoProcessor:
    """
    Runs in a background daemon thread.
    Captures frames → detects faces → runs emotion model → queues annotated frame.
    """

    def __init__(
        self,
        model: tf.keras.Model,
        detector,
        detector_type: str,
        camera_id: int,
        out_queue: queue.Queue,
        emotion_callback,
    ):
        self.model          = model
        self.detector       = detector
        self.detector_type  = detector_type
        self.camera_id      = camera_id
        self.out_queue      = out_queue
        self.emotion_callback = emotion_callback   # called with (emotion_str, timestamp)

        # ── Auto-detect model input requirements ──────────────────
        input_shape = model.input_shape  # e.g. (None, 96, 96, 3)
        self._img_size = input_shape[1]  # height (assumed == width)
        self._use_rgb  = (input_shape[-1] == 3)
        log.info(
            f"Model input: {input_shape[1]}×{input_shape[2]}, "
            f"{'RGB' if self._use_rgb else 'Grayscale'}"
        )

        self._running = threading.Event()
        self._thread  = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._running.set()
        if not self._thread.is_alive():
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self):
        self._running.clear()

    def is_running(self) -> bool:
        return self._running.is_set()

    def _run(self):
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            log.error(f"Cannot open camera {self.camera_id}")
            return

        log.info("Video capture started.")
        frame_count = 0

        while self._running.is_set():
            ret, frame = cap.read()
            if not ret:
                log.warning("Frame capture failed; retrying …")
                time.sleep(0.05)
                continue

            frame_count += 1
            annotated = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # used for Haar detection only

            # ── Face detection ────────────────────────────────────
            if self.detector_type == "dnn":
                faces = detect_faces_dnn(self.detector, frame)
            else:
                faces = detect_faces_haar(self.detector, frame)

            # ── Emotion inference ─────────────────────────────────
            predictions: list[tuple[str, float]] = []
            for (x, y, w, h) in faces:
                roi = preprocess_face(
                    frame, x, y, w, h,
                    img_size=self._img_size,
                    use_rgb=self._use_rgb,
                )
                probs = self.model.predict(roi, verbose=0)[0]
                emotion_idx = int(np.argmax(probs))
                emotion     = EMOTION_LABELS[emotion_idx]
                conf        = float(probs[emotion_idx])
                predictions.append((emotion, conf))
                self.emotion_callback(emotion, datetime.now())

            # ── Annotation ────────────────────────────────────────
            draw_overlay(annotated, faces, predictions)

            # FPS overlay
            cv2.putText(
                annotated,
                f"Faces: {len(faces)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0), 2, cv2.LINE_AA,
            )

            # ── Put to queue (drop oldest if full) ────────────────
            if self.out_queue.full():
                try:
                    self.out_queue.get_nowait()
                except queue.Empty:
                    pass
            self.out_queue.put(annotated)

        cap.release()
        log.info("Video capture stopped.")


# ────────────────────────────────────────────────────────────────────────────────
# Analytics helpers
# ────────────────────────────────────────────────────────────────────────────────

class EmotionTracker:
    """Maintains cumulative counts and a rolling time-window of detections."""

    def __init__(self, window_seconds: int = HISTORY_SECONDS):
        self.counts: dict[str, int] = {e: 0 for e in EMOTION_LABELS}
        self._history: deque = deque()        # (timestamp, emotion)
        self.window = window_seconds
        self._lock  = threading.Lock()

    def record(self, emotion: str, ts: datetime):
        with self._lock:
            self.counts[emotion] += 1
            self._history.append((ts, emotion))
            # evict old entries
            cutoff = time.time() - self.window
            while self._history and self._history[0][0].timestamp() < cutoff:
                self._history.popleft()

    def recent_counts(self) -> dict[str, int]:
        """Counts within the rolling window."""
        with self._lock:
            recent: dict[str, int] = {e: 0 for e in EMOTION_LABELS}
            for _, emotion in self._history:
                recent[emotion] += 1
        return recent

    @property
    def total(self) -> int:
        return sum(self.counts.values())


# ────────────────────────────────────────────────────────────────────────────────
# Tkinter GUI
# ────────────────────────────────────────────────────────────────────────────────

class FERApp(tk.Tk):
    """
    Main Tkinter application for real-time FER.

    Layout:
    ┌────────────────────────────────┬────────────────────────────────┐
    │          Video Feed            │        Analytics Panel          │
    │         (left side)            │       Bar chart + table        │
    └────────────────────────────────┴────────────────────────────────┘
    │                    Controls (bottom)                             │
    └──────────────────────────────────────────────────────────────────┘
    """

    def __init__(self, model_path: str, camera_id: int):
        super().__init__()
        self.title("Facial Emotion Recognition - Real-Time")
        self.configure(bg="#1a1a2e")
        self.resizable(True, True)

        # ── State ─────────────────────────────────────────────────
        self._model_path  = model_path
        self._camera_id   = camera_id
        self._frame_count = 0
        self._last_frame: Optional[np.ndarray] = None
        self._tracker     = EmotionTracker()
        self._frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAX)
        self._processor: Optional[VideoProcessor] = None

        # ── Load model & detector ──────────────────────────────────
        self._model    = self._load_model()
        self._detector, self._detector_type = load_face_detector()

        # ── Build UI ───────────────────────────────────────────────
        self._build_ui()
        self._update_analytics()   # initial draw

        # ── Graceful close ─────────────────────────────────────────
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        log.info("GUI initialised. Press 'Start Detection' to begin.")

    # ── Model loading ──────────────────────────────────────────────────────────

    def _load_model(self) -> tf.keras.Model:
        if not os.path.isfile(self._model_path):
            messagebox.showerror(
                "Model not found",
                f"Could not find emotion model:\n{self._model_path}\n\n"
                "Please run  train.py  first to generate the model file.",
            )
            self.destroy()
            sys.exit(1)
        log.info(f"Loading model from {self._model_path} …")
        model = tf.keras.models.load_model(self._model_path)
        log.info("Model loaded.")
        return model

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        DARK  = "#1a1a2e"
        PANEL = "#16213e"
        ACCENT= "#0f3460"
        TEXT  = "#e94560"

        # ── Font style ────────────────────────────────────────────
        title_font   = ("Segoe UI", 13, "bold")
        label_font   = ("Segoe UI", 10)
        button_font  = ("Segoe UI", 11, "bold")

        # ── Top title bar ─────────────────────────────────────────
        title_bar = tk.Frame(self, bg=ACCENT, pady=6)
        title_bar.pack(fill=tk.X)
        tk.Label(
            title_bar,
            text="Facial Emotion Recognition  |  Real-Time AI",
            font=("Segoe UI", 14, "bold"),
            fg="#e0e0e0",
            bg=ACCENT,
        ).pack()

        # ── Main content area ─────────────────────────────────────
        content = tk.Frame(self, bg=DARK)
        content.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        # Left – video feed
        left_panel = tk.Frame(content, bg=PANEL, bd=2, relief=tk.RIDGE)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        tk.Label(
            left_panel, text="Live Camera Feed",
            font=title_font, fg=TEXT, bg=PANEL
        ).pack(pady=(6, 2))

        self._video_label = tk.Label(left_panel, bg="#000000")
        self._video_label.pack(padx=8, pady=8)

        # Status bar under video
        self._status_var = tk.StringVar(value="Stopped")
        tk.Label(
            left_panel,
            textvariable=self._status_var,
            font=label_font, fg="#90caf9", bg=PANEL,
        ).pack(pady=(0, 6))

        # Right – analytics
        right_panel = tk.Frame(content, bg=PANEL, bd=2, relief=tk.RIDGE, width=380)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(5, 0))
        right_panel.pack_propagate(False)

        tk.Label(
            right_panel, text="Emotion Analytics",
            font=title_font, fg=TEXT, bg=PANEL
        ).pack(pady=(6, 2))

        # Matplotlib bar chart
        self._fig, self._ax = plt.subplots(figsize=(4.2, 2.8))
        self._fig.patch.set_facecolor("#16213e")
        self._ax.set_facecolor("#16213e")
        self._canvas_mpl = FigureCanvasTkAgg(self._fig, master=right_panel)
        self._canvas_mpl.get_tk_widget().pack(padx=6, pady=4)

        # Separator
        ttk.Separator(right_panel, orient="horizontal").pack(fill=tk.X, pady=4, padx=8)

        # Stats table header
        tk.Label(
            right_panel, text="Cumulative Counts",
            font=("Segoe UI", 10, "bold"), fg="#90caf9", bg=PANEL
        ).pack()

        # Stats table
        table_frame = tk.Frame(right_panel, bg=PANEL)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        self._stat_labels: dict[str, tk.Label] = {}
        for i, emo in enumerate(EMOTION_LABELS):
            color_hex = EMOTION_COLORS_RGB[emo]
            row_bg = PANEL if i % 2 == 0 else "#1e2a4a"
            row_frame = tk.Frame(table_frame, bg=row_bg)
            row_frame.pack(fill=tk.X)
            # Colour swatch
            tk.Label(row_frame, bg=color_hex, width=2, text="").pack(side=tk.LEFT, padx=(4, 6))
            tk.Label(row_frame, text=emo, font=label_font, fg="#dce8ff", bg=row_bg, width=10, anchor="w").pack(side=tk.LEFT)
            lbl = tk.Label(
                row_frame, text="0  (0.0%)",
                font=label_font, fg="#f0f4ff", bg=row_bg, width=14, anchor="e"
            )
            lbl.pack(side=tk.RIGHT, padx=6)
            self._stat_labels[emo] = lbl

        # ── Bottom controls ───────────────────────────────────────
        ctrl_bar = tk.Frame(self, bg=ACCENT, pady=8)
        ctrl_bar.pack(fill=tk.X, side=tk.BOTTOM)

        btn_style = {"font": button_font, "relief": tk.FLAT, "cursor": "hand2", "padx": 18, "pady": 6}

        self._toggle_btn = tk.Button(
            ctrl_bar, text="Start Detection",
            bg="#27ae60", fg="white", activebackground="#1e8449",
            command=self._toggle_detection, **btn_style,
        )
        self._toggle_btn.pack(side=tk.LEFT, padx=12)

        tk.Button(
            ctrl_bar, text="Save Screenshot",
            bg="#2980b9", fg="white", activebackground="#1f618d",
            command=self._save_screenshot, **btn_style,
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            ctrl_bar, text="Clear Stats",
            bg="#7f8c8d", fg="white", activebackground="#616a6b",
            command=self._clear_stats, **btn_style,
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            ctrl_bar, text="Quit",
            bg="#c0392b", fg="white", activebackground="#922b21",
            command=self._on_close, **btn_style,
        ).pack(side=tk.RIGHT, padx=12)

    # ── Detection toggle ───────────────────────────────────────────────────────

    def _toggle_detection(self):
        if self._processor and self._processor.is_running():
            self._stop_detection()
        else:
            self._start_detection()

    def _start_detection(self):
        self._processor = VideoProcessor(
            model          = self._model,
            detector       = self._detector,
            detector_type  = self._detector_type,
            camera_id      = self._camera_id,
            out_queue      = self._frame_queue,
            emotion_callback = self._tracker.record,
        )
        self._processor.start()
        self._toggle_btn.config(text="Stop Detection", bg="#c0392b", activebackground="#922b21")
        self._status_var.set("Running...")
        self._poll_frame()

    def _stop_detection(self):
        if self._processor:
            self._processor.stop()
        self._toggle_btn.config(text="Start Detection", bg="#27ae60", activebackground="#1e8449")
        self._status_var.set("Stopped")

    # ── Frame polling (main thread) ────────────────────────────────────────────

    def _poll_frame(self):
        if not (self._processor and self._processor.is_running()):
            return

        try:
            frame = self._frame_queue.get_nowait()
            self._last_frame = frame
            self._display_frame(frame)
            self._frame_count += 1

            if self._frame_count % ANALYTICS_UPDATE_EVERY == 0:
                self._update_analytics()
        except queue.Empty:
            pass

        # Schedule next poll
        self.after(15, self._poll_frame)

    def _display_frame(self, frame: np.ndarray):
        """Convert OpenCV BGR frame → Tk image and display."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Fit to a comfortable display size
        h, w = rgb.shape[:2]
        max_w, max_h = 640, 480
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)))
        img = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._video_label.configure(image=img)
        self._video_label.image = img   # keep reference

    # ── Analytics ─────────────────────────────────────────────────────────────

    def _update_analytics(self):
        """Refresh bar chart and stats table."""
        counts = self._tracker.counts
        total  = max(self._tracker.total, 1)

        # Update table
        for emo, lbl in self._stat_labels.items():
            n   = counts[emo]
            pct = n / total * 100
            lbl.config(text=f"{n:,}  ({pct:.1f}%)")

        # Update bar chart
        ax = self._ax
        ax.clear()
        ax.set_facecolor("#16213e")
        emotions = EMOTION_LABELS
        values   = [counts[e] for e in emotions]
        colors   = [EMOTION_COLORS_RGB[e] for e in emotions]

        bars = ax.bar(emotions, values, color=colors, edgecolor="#ffffff22", linewidth=0.6)

        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    str(val),
                    ha="center", va="bottom",
                    color="white", fontsize=7,
                )

        ax.set_ylabel("Count", color="#90caf9", fontsize=8)
        ax.set_title("Emotion Frequencies", color="#e0e0ff", fontsize=9, pad=4)
        ax.tick_params(axis="x", colors="#90caf9", labelsize=7, rotation=30)
        ax.tick_params(axis="y", colors="#90caf9", labelsize=7)
        ax.spines[:].set_color("#334466")
        self._fig.tight_layout(pad=1.2)
        self._canvas_mpl.draw()

    # ── Screenshot ────────────────────────────────────────────────────────────

    def _save_screenshot(self):
        if self._last_frame is None:
            messagebox.showinfo("No Frame", "No frame to save. Start detection first.")
            return
        os.makedirs("screenshots", exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join("screenshots", f"fer_{ts}.png")
        cv2.imwrite(path, self._last_frame)
        messagebox.showinfo("Screenshot Saved", f"Saved to:\n{os.path.abspath(path)}")

    # ── Clear stats ───────────────────────────────────────────────────────────

    def _clear_stats(self):
        with self._tracker._lock:
            self._tracker.counts = {e: 0 for e in EMOTION_LABELS}
            self._tracker._history.clear()
        self._frame_count = 0
        self._update_analytics()

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def _on_close(self):
        self._stop_detection()
        self.after(300, self.destroy)


# ────────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Real-time Facial Emotion Recognition GUI")
    p.add_argument(
        "--model",
        default=os.path.join(os.path.dirname(__file__), "emotion_model.h5"),
        help="Path to trained emotion model (default: emotion_model.h5 next to this script).",
    )
    p.add_argument(
        "--camera",
        type=int, default=0,
        help="Webcam device index (default: 0).",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # GPU growth to avoid OOM on shared systems
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    app = FERApp(model_path=args.model, camera_id=args.camera)
    app.mainloop()


if __name__ == "__main__":
    main()
