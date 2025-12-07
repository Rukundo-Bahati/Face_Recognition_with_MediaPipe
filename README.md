# Face Recognition System

A real-time face recognition system built with OpenCV, MediaPipe, and LBPH (Local Binary Patterns Histograms) algorithm. This project allows you to capture face images, train a recognition model, and perform live face recognition through your webcam.

## Overview

This system uses a three-stage pipeline:
1. **Capture** - Collect face images for training
2. **Train** - Build a face recognition model from captured images
3. **Predict** - Recognize faces in real-time using your webcam

## Features

- Face detection using MediaPipe's robust face detection model
- LBPH face recognition for accurate identification
- Automatic face cropping with intelligent padding
- Real-time webcam-based recognition
- Support for multiple people
- Confidence scoring for predictions
- Simple command-line interface

## How It Works

### 1. Face Detection (MediaPipe)
The system uses MediaPipe's Face Detection solution to locate faces in images and video frames. MediaPipe provides:
- Fast and accurate face detection
- Normalized bounding box coordinates
- Works well in various lighting conditions

### 2. Face Recognition (LBPH)
The Local Binary Patterns Histograms (LBPH) algorithm is used for face recognition:
- Converts faces to grayscale
- Extracts local texture patterns
- Creates histograms for comparison
- Provides confidence scores (lower = better match)
- Works well with limited training data

### 3. Pipeline Flow

```
Capture Phase:
Camera → MediaPipe Detection → Face Crop → Save to data/{label}/

Training Phase:
Load Images → Convert to Grayscale → Resize → Train LBPH Model → Save Model

Prediction Phase:
Camera → MediaPipe Detection → Face Crop → LBPH Recognition → Display Result
```

## Project Structure

```
.
├── capture.py           # Capture face images for training
├── train.py            # Train the LBPH face recognition model
├── predict.py          # Real-time face recognition
├── requirements.txt    # Python dependencies
├── data/              # Training images organized by person
│   ├── Bahati/        # Example: Person 1's images
│   └── Nelson/        # Example: Person 2's images
└── models/            # Trained model files
    ├── lbph_model.xml      # LBPH recognizer model
    └── label_map.json      # Maps label IDs to names
```

## Installation

### Prerequisites
- Python 3.7 or higher
- Webcam
- Linux/macOS/Windows

### Setup

1. Clone or download this repository

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note:** If you encounter issues with `cv2.face` module, install the contrib version:
```bash
pip install opencv-contrib-python
```

## Usage

### Step 1: Capture Face Images

Run the capture script to collect training images:

```bash
python capture.py
```

You'll be prompted to:
- Enter a label (person's name)
- Specify how many images to capture (recommended: 50-100)

**Tips:**
- Position your face clearly in front of the camera
- Vary your expressions slightly
- Try different angles (slight left/right, up/down)
- Ensure good lighting
- The script will automatically detect and crop your face

### Step 2: Train the Model

After capturing images for all people, train the recognition model:

```bash
python train.py
```

This will:
- Load all images from the `data/` directory
- Process and prepare them for training
- Train the LBPH face recognizer
- Save the model to `models/lbph_model.xml`
- Create a label mapping in `models/label_map.json`

**Note:** You need at least 2 images across different labels to train successfully.

### Step 3: Run Face Recognition

Start real-time face recognition:

```bash
python predict.py
```

The system will:
- Open your webcam
- Detect faces in real-time
- Recognize and label detected faces
- Display confidence scores (lower is better)
- Press 'q' to quit

## Understanding Confidence Scores

The LBPH algorithm returns a confidence score for each prediction:
- **Lower scores** = Better match (more confident)
- **0-50**: Very confident match
- **50-100**: Good match
- **100+**: Uncertain match

You may want to set a threshold (e.g., reject predictions > 100) for production use.

## Adding New People

To add a new person to the system:

1. Run `capture.py` with the new person's name
2. Re-run `train.py` to update the model
3. The new person will be recognized in `predict.py`

## Technical Details

### Dependencies
- **opencv-python**: Computer vision library for image processing and LBPH
- **mediapipe**: Google's ML solution for face detection
- **numpy**: Numerical operations

### Model Parameters
- **Image size**: 160x160 pixels (grayscale)
- **Face padding**: 20% of face bounding box
- **Detection confidence**: 0.6 (capture), 0.5 (predict)
- **MediaPipe model**: Model 1 (optimized for faces within 5 meters)

### Customization

You can adjust parameters in the scripts:

**capture.py:**
- `min_detection_confidence`: Adjust face detection sensitivity
- Padding percentage: Change face crop margins

**train.py:**
- `IMG_SIZE`: Modify training image dimensions
- LBPH parameters: Add radius, neighbors, grid_x, grid_y to `LBPHFaceRecognizer_create()`

**predict.py:**
- Confidence threshold: Add logic to reject low-confidence predictions
- Display settings: Customize rectangle colors and text

## Troubleshooting

**No face detected during capture:**
- Ensure good lighting
- Move closer to the camera
- Check if your webcam is working
- Lower `min_detection_confidence`

**Poor recognition accuracy:**
- Capture more training images (100+ recommended)
- Ensure varied expressions and angles during capture
- Improve lighting conditions
- Re-train the model

**Model not found error:**
- Run `train.py` before `predict.py`
- Check that `models/` directory contains the model files

**Webcam not opening:**
- Check webcam permissions
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` or another index
- Ensure no other application is using the webcam

## Limitations

- Works best with frontal face views
- Performance degrades with extreme angles or occlusions
- Requires consistent lighting between training and prediction
- LBPH is sensitive to significant appearance changes (glasses, facial hair, etc.)
- Not suitable for large-scale recognition (100+ people)


