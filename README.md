# Gender Detection using CNN

A deep learning project that detects human faces and predicts gender (`man` / `woman`) from uploaded images and real-time webcam streams.

This project demonstrates the full ML lifecycle:

- data loading and preprocessing
- CNN model training in TensorFlow/Keras
- model export (`gender_detection.keras`)
- real-time inference with OpenCV + cvlib
- interactive deployment using Streamlit

## Project Overview

The system takes an image or live webcam frame, detects face regions, preprocesses each face to a fixed input size (`96x96`), runs CNN inference, and overlays the predicted class with confidence.

### Why this project is useful

- Automates a repetitive visual classification task
- Demonstrates an end-to-end computer vision pipeline
- Useful as a portfolio project for ML/CV interviews
- Easy to run and present using a browser-based Streamlit app

## Problem Statement

Manual visual classification of face attributes is:

- slow
- inconsistent
- not scalable for continuous image/video streams

This project addresses that by providing a repeatable and real-time face attribute classification pipeline powered by CNN.

## End-to-End Solution Flow

```text
Input (Image/Webcam)
  -> Face Detection (cvlib)
  -> Face Crop (OpenCV)
  -> Preprocessing (resize + normalize + tensor conversion)
  -> CNN Prediction (TensorFlow/Keras model)
  -> Output Rendering (label + confidence on frame/image)
```

## System Architecture

### 1. Training Layer

- `train.py`
- Loads dataset from class folders
- Trains CNN model
- Saves trained artifact as `gender_detection.keras`

### 2. Inference Layer

- `gender_detection.py` for OpenCV webcam script mode
- `gender_detection_app.py` for Streamlit UI mode
- Both load the same trained model for prediction

### 3. Data Layer

- `gender_dataset_face/` with class-wise image folders (`man`, `woman`)

## Core Features

### User-facing features

- Image upload based detection
- Webcam real-time detection
- Face bounding boxes with class labels and confidence

### Technical features

- CNN-based binary image classifier
- cvlib-powered face detection
- Real-time frame-by-frame inference loop
- Data augmentation during training
- Configurable training with environment variables (`EPOCHS`, `GENDER_DATASET_DIR`)

## Tech Stack

- **Python**: primary programming language
- **TensorFlow / Keras**: CNN modeling, training, serialization
- **CNN**: deep feature extraction from face images
- **OpenCV (`cv2`)**: image/video processing, drawing, webcam I/O
- **cvlib**: simple and effective face detection API
- **Streamlit**: rapid UI development and local deployment
- **NumPy**: numerical array/tensor manipulation
- **scikit-learn**: train/validation splitting
- **Matplotlib**: training loss/accuracy plotting

## Project Structure

```text
gender-detection-streamlit-main/
|- gender_detection_app.py      # Streamlit app (image + webcam mode)
|- gender_detection.py          # OpenCV webcam-based inference script
|- train.py                     # Training pipeline for CNN model
|- gender_detection.keras       # Trained model artifact
|- gender_dataset_face/         # Dataset root with class folders
|- plot.png                     # Training curves output
`- README.md                    # Documentation
```

## Module Breakdown

## `gender_detection_app.py`

- Loads trained model once
- Provides mode selection: `Image Upload` or `Webcam`
- Detects faces via `cv.detect_face(...)`
- Preprocesses each detected face and predicts class
- Displays annotated output in Streamlit

## `gender_detection.py`

- Pure OpenCV-based live inference script
- Captures webcam frames
- Runs face detection + gender prediction per face
- Renders output continuously until quit key (`q`)

## `train.py`

- Loads and shuffles dataset images
- Extracts labels from folder names
- Resizes images to `96x96`, normalizes to `[0,1]`
- Splits into train/test sets (`80/20`)
- Builds and trains CNN with augmentation
- Saves trained model and learning curves

## `gender_detection.keras`

- Serialized trained CNN model used for inference
- Keeps inference consistent across app and script modes

## Dataset and Data Handling

### Expected dataset format

```text
gender_dataset_face/
|- man/
|  |- face_001.jpg
|  |- face_002.jpg
|  `- ...
`- woman/
   |- face_001.jpg
   |- face_002.jpg
   `- ...
```

### Data processing steps

- Recursive file loading
- Invalid/unreadable image filtering
- Resize to model input (`96x96`)
- Normalize pixel values (`/255.0`)
- Label encoding (`woman=1`, `man=0`)
- One-hot conversion for training

## Integrations

### Streamlit integration

- UI controls via `st.selectbox`, `st.file_uploader`
- Real-time output rendering with `st.image`

### OpenCV integration

- Webcam capture using `cv2.VideoCapture(0)`
- Rendering via `cv2.imshow` in script mode

### cvlib face detection

- Face coordinates + confidence from `cv.detect_face(...)`
- ROI extraction before CNN inference

## ML / AI Logic

### Why CNN

CNNs are the standard choice for image tasks because they learn spatial patterns (edges, textures, shapes) automatically from pixel data.

### Model architecture (from `train.py`)

- Input: `96x96x3`
- Conv blocks with filters: `32 -> 64 -> 64 -> 128 -> 128`
- ReLU activations + Batch Normalization
- MaxPooling + Dropout for generalization
- Dense layer (`1024`) + output layer (`2`)
- Output interpreted as class confidences

### Training setup

- Optimizer: `Adam`
- Loss: `binary_crossentropy`
- Metric: `accuracy`
- Augmentation: rotation, shift, shear, zoom, horizontal flip

## Real-Time Detection Flow

For each webcam frame:

1. detect all faces
2. crop each face ROI
3. skip tiny crops (noise handling)
4. preprocess and run model prediction
5. draw rectangle + label + confidence
6. render frame continuously

## Installation and Local Run

## Prerequisites

- Python 3.10
- pip

## Setup

```bash
# Clone repository
git clone <repo-url>
cd gender-detection-streamlit-main

# Install required dependencies (example)
py -3.10 -m pip install streamlit tensorflow==2.18.0 opencv-python cvlib numpy scikit-learn matplotlib pillow
```

## Run Streamlit app

```bash
py -3.10 -m streamlit run gender_detection_app.py
```

## Train model

```bash
py -3.10 train.py
```

Optional environment variables:

- `GENDER_DATASET_DIR`: custom dataset path
- `EPOCHS`: number of epochs for training

## Engineering Decisions

- **CNN over traditional ML**: better representation learning for image data
- **OpenCV**: efficient frame and image operations
- **cvlib**: fast integration for face detection
- **Streamlit**: minimal overhead for demo-ready UI
- **Tradeoff**: project prioritizes simplicity and explainability over heavy production optimization

## Future Improvements

- Add age prediction as a multi-task output
- Improve multi-face tracking and visualization
- Add configurable confidence thresholds in UI
- Use transfer learning (MobileNet/EfficientNet) for higher accuracy
- Add cloud deployment (Streamlit Cloud/Docker)
- Add model/version monitoring and inference logs
