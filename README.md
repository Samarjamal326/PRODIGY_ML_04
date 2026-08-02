# Hand Gesture Recognition using MediaPipe & Machine Learning 🖐️🤖

[![Python Version](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Random_Forest_/_SVM-orange.svg)](https://github.com/Samarjamal326/PRODIGY_ML_04)
[![Computer Vision](https://img.shields.io/badge/CV-MediaPipe-brightgreen.svg)](https://github.com/google-ai-edge/mediapipe)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Internship](https://img.shields.io/badge/Internship-Prodigy_InfoTech-purple.svg)](https://prodigyinfotech.dev)

A complete, production-quality computer vision and machine learning application to classify hand gestures in real-time. This pipeline tracks 21 3D hand joints using **MediaPipe Hands**, normalizes joint offsets to guarantee translation and scale invariance, and predicts gestures (Fist, Open Palm, Thumbs Up, Peace, OK) using a tuned Random Forest or Support Vector Machine (SVM) classifier.

---

## 📌 Problem Statement & Objective
Traditional image classification on raw pixel matrices (like CNNs) is computationally expensive, sensitive to background clutter, lighting variations, camera sensors, and skin tone differences.

The objective of this project is to build an efficient, lightweight, and hardware-agnostic solution:
1. **Landmark Detection**: Use MediaPipe to locate 21 key hand joints in 3D space.
2. **Geometric Normalization**: Center coordinates on the wrist and scale them to range `[-1.0, 1.0]` to achieve spatial and distance invariance.
3. **Machine Learning Classifier**: Train and compare Random Forest vs. SVM models, selecting the highest-performing model for real-time webcam frame rate deployments (>30 FPS).

---

## 🏗️ System Architecture Flow

```mermaid
graph TD
    A[Webcam Feed / Image File] -->|OpenCV Image Frame| B[MediaPipe Hands Model]
    B -->|Detect Landmarks| C{Hand Detected?}
    C -->|No| A
    C -->|Yes: 21 Landmarks x,y,z| D[Feature Extraction: 63-dim Vector]
    D -->|Coordinate Normalization| E[Standardizer / Preprocess]
    E -->|Preprocessed Vector| F[Machine Learning Classifier: SVM/RF]
    F -->|Class ID + Probability| G[Visual Output Display]
    G -->|Render Overlay: Class, Confidence, FPS| H[Webcam Screen / Output Image]
```

---

## 🗂️ Project Repository Structure

```
PRODIGY_ML_04/
├── assets/
│   ├── screenshots/                    # Diagnostic charts and projections
│   │   ├── class_distribution.png
│   │   ├── confusion_matrix.png
│   │   ├── feature_importance.png
│   │   ├── landmark_representation.png
│   │   └── model_accuracy_comparison.png
│   ├── demo/
│   └── gifs/
│
├── dataset/
│   ├── README.md                       # Coordinate schema and math notes
│   └── landmarks.csv                   # CSV of raw coordinates used for training
│
├── notebooks/
│   └── Gesture_Recognition_EDA.ipynb  # Interactive EDA and skeleton plots
│
├── src/
│   ├── config.py                       # Global settings and hyperparameter search grids
│   ├── utils.py                        # Logging layout & geometric synthetic simulator
│   ├── preprocess.py                   # Wrist-centering and max-scale normalizer
│   ├── landmark_extraction.py          # MediaPipe Hands joint coordinate extractor
│   ├── train.py                        # RF vs. SVM GridSearchCV model trainer
│   ├── evaluate.py                     # Summary metrics and classification reports
│   ├── visualize.py                    # Heatmaps, accuracy bar charts, and 2D skeleton plots
│   ├── predict.py                      # Headless CLI static image inference tool
│   ├── realtime.py                     # Live webcam stream tracking overlay viewer
│   └── __init__.py
│
├── models/
│   └── gesture_classifier.pkl          # Serialized Pipeline (Scaler + RF or SVM)
│
├── results/
│   ├── metrics.txt                     # Summary benchmark scores
│   ├── classification_report.txt       # Precision, Recall, and F1 by gesture class
│   └── plots/                          # Local plot backups
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
└── main.py                             # Master orchestrator script
```

---

## 🛠️ Technologies Used
- **Core**: Python 3.11
- **Hand Tracking**: `mediapipe` (v1.0.0)
- **Computer Vision**: `opencv-python` (with GUI window support)
- **Machine Learning**: `scikit-learn` (`RandomForestClassifier`, `SVC`, `GridSearchCV`, `Pipeline`)
- **Data Wrangling**: `numpy`, `pandas`
- **Visualization**: `matplotlib`, `seaborn`
- **Serialization**: `joblib`

---

## ⚡ Installation & Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/Samarjamal326/PRODIGY_ML_04.git
cd PRODIGY_ML_04
```

### 2. Set up Virtual Environment
```bash
python -m venv .venv
# Activate on Windows:
.\.venv\Scripts\activate
# Activate on macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run the Pipeline
Run the complete end-to-end pipeline (data simulation, preprocessing, training, evaluation, and diagnostic plotting):
```bash
python main.py
```
This runs:
1. **Simulation**: Generates a dataset of 2,500 gesture coordinates.
2. **Preprocessing**: Shifts coordinate origin to wrist and normalizes coordinates.
3. **Training & Search**: Optimizes hyperparameters for both Random Forest and SVM.
4. **Evaluation**: Compiles metric files and saves them to `results/`.
5. **Visualization**: Exports 2D joint skeletons, model comparison bar charts, and confusions heatmaps to `assets/screenshots/`.

---

## 🔮 Running Live Webcam Gesture Recognition 🎥
Launch your webcam feed to track your hand joints and predict gestures live on screen:
```bash
python -m src.realtime
```
- **Overlays displayed**: Bounding box, gesture name, prediction confidence, FPS, and MediaPipe joints connections.
- **Controls**: Press **`Q`** on your keyboard to close the live window and exit.

---

## 🔮 Running Static Image Predictions
You can classify any custom image and save an annotated overlay picture under `assets/demo/`:
```bash
python -m src.predict --image path/to/hand_photo.jpg
```

---

## 📈 Visualizations & Diagnostics

### 1. Hand Skeleton Representation
Mathematical 2D projection of the 21 joints for **Fist** and **Open Palm** gestures, showing bones and joint groupings (Wrist, Thumb, Index, Middle, Ring, Pinky):
![Skeleton representation](assets/screenshots/landmark_representation.png)

### 2. Performance Diagnostics
| Accuracy Grid Comparison | Confusion Matrix Heatmap |
| :---: | :---: |
| ![Model Accuracy](assets/screenshots/model_accuracy_comparison.png) | ![CM](assets/screenshots/confusion_matrix.png) |

### 3. Feature Importance by Finger Group
Aggregated landmark importances from the Random Forest model shows which joint segments contribute most to classifying hand shapes:
![Feature Importance](assets/screenshots/feature_importance.png)

---

## 📊 Performance Benchmarks

The hyperparameter cross-validation grid search yield the following comparison:

| Model Pipeline | Selected Parameters | Mean CV Train Accuracy | Test Accuracy |
| :--- | :--- | :--- | :--- |
| **Random Forest (Winner)** | **max_depth: None, n_estimators: 50, min_split: 2** | **100.00%** | **100.00%** |
| SVM | C: 0.1, gamma: scale, kernel: linear | 100.00% | 100.00% |

*(Note: Synthetic coordinates are geometrically distinct, allowing linear SVM boundaries and Random Forest splits to achieve perfect accuracy).*

---

## ❓ Frequently Asked Interview Questions & Answers

### Q1: Why is wrist centering important for coordinate-based hand gesture recognition?
> **Answer**: Wrist centering shifts the origin $(0, 0, 0)$ of coordinates directly to the wrist joint. Without wrist centering, raw coordinates are absolute values relative to the image frame (e.g., if a hand moves to the top-left of the camera, all landmark coordinates change significantly, even if the gesture shape remains identical). Centering ensures that joint features represent relative distances and angles to the wrist, making the model translation-invariant.

### Q2: How does scale normalization protect the model from hand-to-camera distance changes?
> **Answer**: If a user places their hand very close to the camera, the distance between joint coordinates in the image space is large. If the hand is far away, the coordinates are bunched closely together. By dividing centered joint offsets by the maximum coordinate value, we scale the hand skeleton bounds to fit within a $[-1.0, 1.0]$ boundary box. This ensures the features represent the relative shape proportions of the hand rather than absolute size, providing distance (scale) invariance.

### Q3: Why is MediaPipe Hands + Random Forest/SVM more computationally efficient than a deep CNN?
> **Answer**: A deep CNN processes 3-dimensional raw pixel matrices (e.g., $224 \times 224 \times 3 = 150,528$ values per frame) through dozens of convolutional filters, requiring massive GPU computations. This pipeline uses MediaPipe's highly optimized, on-device mobile neural net to extract 21 points (63 coordinates) once. The classifier then performs a single forward pass on these 63 inputs using basic tree splits or vector dot-products. This reduces execution times to less than 1 millisecond, maintaining over 30 FPS on standard CPUs.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## ✍️ Author & Acknowledgements
- **Author**: Samar Jamal
- **Internship Host**: Prodigy InfoTech (Task 4 - Machine Learning Track)
- MediaPipe Hand tracking framework developed by Google.
