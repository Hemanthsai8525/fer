# Facial Emotion Recognition (FER) - Real-Time AI

A real-time Facial Emotion Recognition desktop application that uses a deep learning model
trained on the FER2013 dataset to detect and classify human emotions from a live webcam feed.
Built with TensorFlow/Keras, OpenCV, and Tkinter.

The model is a fine-tuned ResNet50 (ImageNet pretrained) trained on 28,709 FER2013 face
images across 7 emotion classes.

Achieved Results: Phase 1: 50.61% -> Phase 2: 65.55% validation accuracy (loss: 0.9857)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Model Training](#model-training)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Emotion Labels](#emotion-labels)
- [Known Limitations](#known-limitations)
- [Tech Stack](#tech-stack)

---

## Project Overview

This project detects 7 human emotions in real time from webcam video using a two-stage
deep learning pipeline:

1. Face Detection - Locates faces in each video frame using OpenCV's DNN-based Caffe SSD
   detector (with Haar cascade fallback).
2. Emotion Classification - Crops each detected face and runs it through a fine-tuned
   ResNet50 CNN trained on FER2013, which outputs a probability distribution across 7 emotions.

The GUI (built with Tkinter) displays the live annotated video feed alongside a real-time
bar chart and cumulative statistics panel.

---

## Features

| Feature               | Details                                              |
|-----------------------|------------------------------------------------------|
| Live webcam feed      | Real-time video capture via OpenCV                   |
| Deep face detection   | OpenCV DNN Caffe SSD (+ Haar cascade fallback)       |
| Emotion classification| ResNet50 fine-tuned on FER2013 (7 classes, 65.55%)   |
| Multi-face support    | Every detected face gets its own label + confidence  |
| Analytics panel       | Live bar chart + cumulative stats table              |
| Screenshot saving     | Save annotated frame with one click                  |
| Start / Stop toggle   | Control detection at any time                        |
| Clear stats           | Reset all emotion counts mid-session                 |
| GPU support           | TensorFlow automatically uses GPU if available       |
| Model-agnostic        | Auto-detects input size and channels from any .h5    |

---

## Architecture

### Face Detection Pipeline

```
Webcam Frame (BGR)
       |
       v
+---------------------------+
| OpenCV DNN (Caffe SSD)    |  <- Primary: res10_300x300_ssd.caffemodel
| conf_threshold = 0.5      |
+---------------------------+
       | (fallback if DNN files missing)
       v
+---------------------------+
| Haar Cascade Classifier   |  <- haarcascade_frontalface_default.xml
+---------------------------+
       |
       v
  List of face bounding boxes (x, y, w, h)
```

### Emotion Classification Pipeline

```
Face Bounding Box -> Crop from BGR frame
       |
       v
  Resize to 96x96
       |
       v
  BGR -> RGB  (matches flow_from_directory color_mode='rgb')
       |
       v
  resnet.preprocess_input()  <- subtracts ImageNet BGR means
       |                         result range: ~[-124, 151]
       v
+----------------------------------+
|  ResNet50 Backbone               |  <- Pre-trained on ImageNet
|  (top 80 layers fine-tuned)      |
|  Global Average Pooling (2048-d) |
|  BN -> Dense(512, ReLU) -> Drop  |
|  BN -> Dense(256, ReLU) -> Drop  |
|  Dense(7, Softmax)               |
+----------------------------------+
       |
       v
  [angry, disgust, fear, happy, neutral, sad, surprise]
   probabilities -> argmax -> emotion label + confidence
```

---

## Dataset

FER2013 - Facial Expression Recognition 2013

| Property   | Value                                              |
|------------|----------------------------------------------------|
| Source     | Kaggle / originally from ICML 2013 Challenge       |
| Images     | ~35,887 grayscale face images                      |
| Resolution | 48x48 pixels (upscaled to 96x96 for training)      |
| Classes    | 7 emotions                                         |
| Split      | 28,709 train / 7,178 test (confirmed)              |

### Class Distribution

| Emotion  | Train Samples | Class Weight               |
|----------|--------------|----------------------------|
| Happy    | ~8,989       | 0.5684 (most common)       |
| Neutral  | ~6,198       | 0.8260                     |
| Sad      | ~6,077       | 0.8491                     |
| Fear     | ~5,121       | 1.0010                     |
| Angry    | ~4,953       | 1.0266                     |
| Surprise | ~4,002       | 1.2934                     |
| Disgust  | ~547         | 9.4066 (heavily imbalanced)|

The dataset is heavily imbalanced. Class weights were used during training to compensate
(sklearn compute_class_weight='balanced'), giving rarer emotions (like Disgust)
proportionally more gradient.

---

## Model Training

Training was done on Google Colab with T4 GPU using a two-phase transfer learning strategy.

### Phase 1 - Warm-up (Backbone Frozen)

- Epochs: up to 30 (early stopping with patience=10)
- Learning Rate: 1e-3
- Trained: Classification head only (backbone frozen)
- Goal: Adapt the head to FER domain before touching backbone weights
- Achieved val accuracy: 50.61%

### Phase 2 - Fine-Tuning (Top Layers Unfrozen)

- Epochs: up to 70 (early stopping with patience=15)
- Learning Rate: 1e-5 (very small to avoid catastrophic forgetting)
- Unfrozen layers: Top 80 backbone layers (BatchNorm kept frozen)
- Goal: Gently nudge pretrained ImageNet weights toward FER features
- Achieved val accuracy: 65.55% (loss: 0.9857)

### Key Training Decisions

Why resnet.preprocess_input instead of /255?
ResNet50 was trained on ImageNet with BGR mean subtraction (not simple normalisation).
The correct transform subtracts [103.939, 116.779, 123.68] from BGR channels, producing
pixel values in the range ~[-124, 151]. Using /255 would give the backbone completely
wrong inputs.

Why keep BatchNorm frozen during fine-tuning?
BN running statistics were calibrated on millions of ImageNet images. Unfreezing them
on the small FER2013 dataset causes training collapse.

Why class weights?
Disgust gets weight 9.41x vs Happy's 0.57x. Without balancing, the model ignores rare
classes entirely.

Why 80 unfrozen layers?
ResNet50 has more layers than EfficientNetB0. Unfreezing 80 top layers exposes the
high-level residual blocks to FER-specific fine-tuning while keeping early edge-detection
layers frozen.

Data Augmentation (training only):
    rotation_range=20, width/height_shift=0.15, shear=0.15,
    zoom=0.20, brightness=[0.7, 1.3], horizontal_flip=True

---

## Project Structure

```
fer_project/
|
|-- realtime_fer.py              # Main application - run this
|-- emotion_model (1).h5         # Trained ResNet50 model (258.9 MB)
|
|-- deploy.prototxt              # DNN face detector network config (Caffe SSD)
|-- res10_300x300_ssd.caffemodel # DNN face detector weights (10.2 MB)
|
|-- train.py                     # Local training script (run on your machine)
|-- train_colab.py               # Google Colab training script (GPU recommended)
|-- requirements.txt             # Python dependencies
|-- screenshots/                 # Saved screenshots go here
```

---

## Installation

### Prerequisites

- Python 3.8 to 3.12
- Webcam connected

### Steps

```bash
# 1. Navigate to the project folder
cd fer_project

# 2. (Recommended) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS

# 3. Install dependencies
pip install -r requirements.txt
```

### requirements.txt

```
tensorflow>=2.10.0
keras>=2.10.0
opencv-python>=4.7.0
numpy>=1.23.0
pandas>=1.5.0
matplotlib>=3.6.0
Pillow>=9.3.0
scikit-learn>=1.1.0
tqdm>=4.64.0
```

---

## Usage

### Run with the trained model

```bash
python realtime_fer.py --model "emotion_model (1).h5"
```

### Command-line arguments

| Argument      | Default           | Description                              |
|---------------|-------------------|------------------------------------------|
| --model       | emotion_model.h5  | Path to the .h5 model file               |
| --camera      | 0                 | Webcam device index (try 1 for external) |

### Examples

```bash
# Default camera
python realtime_fer.py --model "emotion_model (1).h5"

# External/second webcam
python realtime_fer.py --model "emotion_model (1).h5" --camera 1
```

### GUI Controls

| Button           | Action                                              |
|------------------|-----------------------------------------------------|
| Start Detection  | Activates webcam and begins emotion detection       |
| Stop Detection   | Pauses detection (webcam turns off)                 |
| Save Screenshot  | Saves current annotated frame to screenshots/       |
| Clear Stats      | Resets all emotion counts and the bar chart         |
| Quit             | Stops everything and closes the app                 |

---

## How It Works

### Application Flow

```
main()
  |
  +-- Load emotion_model (1).h5  <- TF/Keras
  +-- Load DNN face detector      <- OpenCV Caffe SSD
  +-- Launch FERApp (Tkinter GUI)
          |
          +-- [User clicks Start Detection]
          |         |
          |         +-- VideoProcessor thread (daemon)
          |                  |
          |                  +-- cv2.VideoCapture(camera_id)
          |                  +-- Loop:
          |                       +-- Read frame
          |                       +-- Detect faces (DNN or Haar)
          |                       +-- For each face:
          |                       |    +-- Crop + resize to 96x96
          |                       |    +-- BGR->RGB, apply preprocess_input
          |                       |    +-- model.predict() -> emotion
          |                       +-- Draw bounding boxes + labels
          |                       +-- Push annotated frame to Queue
          |
          +-- Tkinter main thread polls Queue every 15ms
                   +-- Displays frame in Label widget
                   +-- Every 30 frames -> refresh analytics chart
```

### Threading Model

| Thread      | Role                                                         |
|-------------|--------------------------------------------------------------|
| Main thread | Tkinter GUI event loop - polls frame queue every 15ms        |
| Daemon thread | Video capture + face detection + model inference           |

The queue has a max size of 2 frames to keep latency low.

### Auto-detection of Model Input Format

The script automatically reads model.input_shape at startup to determine:
- Image size (e.g. 96x96 for the ResNet50 model)
- Channels (3 = RGB, 1 = Grayscale)

This makes it compatible with any .h5 model without manual code changes.

---

## Emotion Labels

Labels are ordered alphabetically (matching Keras flow_from_directory auto-detection):

| Index | Emotion  | Color      |
|-------|----------|------------|
| 0     | Angry    | Red        |
| 1     | Disgust  | Dark Green |
| 2     | Fear     | Purple     |
| 3     | Happy    | Cyan       |
| 4     | Neutral  | Gray       |
| 5     | Sad      | Orange     |
| 6     | Surprise | Gold       |

Note: Label order is critical. Keras flow_from_directory sorts class folders
alphabetically. If the order in code does not match training, emotions will be
mislabelled (e.g. "Neutral" shows up as "Sad").

---

## Known Limitations

- FER2013 is a noisy dataset. Even human annotators agree ~65% of the time, so the
  model has an inherent accuracy ceiling.
- Disgust is the hardest class with very few training samples (~440), often confused
  with Angry.
- Lighting sensitive. Poor lighting or extreme angles may cause missed or wrong detections.
- Single frame inference with no temporal smoothing. Predictions can flicker. Consider
  averaging over N frames for smoother output.
- Webcam quality matters. Low-resolution cameras will reduce detection confidence.

---

## Tech Stack

| Component             | Technology                                  | Purpose                            |
|-----------------------|---------------------------------------------|------------------------------------|
| Deep learning         | TensorFlow / Keras                          | Model loading and inference        |
| Backbone model        | ResNet50 (ImageNet pretrained, 24.8M params)| Feature extraction                 |
| Preprocessing         | keras.applications.resnet.preprocess_input  | BGR mean subtraction               |
| Face detector         | OpenCV DNN (Caffe SSD)                      | Real-time face localisation        |
| Face detector fallback| OpenCV Haar Cascade                         | Offline backup detector            |
| Image processing      | OpenCV, NumPy                               | Frame capture and preprocessing    |
| GUI framework         | Tkinter (Python stdlib)                     | Desktop application window         |
| Charts                | Matplotlib (Agg backend)                    | Embedded analytics bar chart       |
| Image display         | Pillow (PIL)                                | OpenCV frame to Tkinter image      |
| Training platform     | Google Colab (T4 GPU)                       | Model training                     |
| Dataset               | FER2013                                     | 28,709 train / 7,178 test images   |

---

## License

This project is for educational and research purposes. The FER2013 dataset is subject
to its own usage terms from the original Kaggle competition.
