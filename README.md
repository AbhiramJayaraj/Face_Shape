# Face Analyzer

A real-time face analysis system built using Python, OpenCV, and MediaPipe.
This project detects facial landmarks through webcam input and performs intelligent face analysis such as face shape detection, symmetry calculation, smile detection, blink detection, and attention tracking.

---

## 🚀 Project Overview

Face Analyzer is a real-time computer vision project designed to demonstrate advanced facial analysis using Python and lightweight libraries.

The system captures live video from a webcam and analyzes facial geometry to generate multiple insights including face shape, symmetry score, confidence level, and expression detection.

The goal of this project is to showcase how real-time facial analysis works efficiently without heavy deep-learning frameworks.

---

## 🧠 Concept & Approach

### Real-time Vision

The system continuously processes webcam frames and extracts facial landmarks using MediaPipe Face Landmarker.

### Geometry-based Analysis

Facial features are calculated using mathematical ratios, angles, and distances between key landmarks instead of heavy models.

### Stable Output

Temporal smoothing ensures stable and non-flickering results even when the face moves.

### Lightweight & Fast

No large frameworks required. Runs smoothly on a standard laptop.

---

## ✨ Key Features

### 🎯 Face Shape Detection

Detects face shape based on:

* Face length vs width ratio
* Jaw width
* Forehead width
* Jaw angle

Face shapes detected:

* Oval
* Round
* Square
* Heart

---

### 📐 Face Symmetry Analysis

Calculates left/right facial balance using eye and landmark alignment to generate a symmetry score.

---

### ⭐ Attractiveness Score

A computed score based on:

* Face symmetry
* Detection confidence
* Facial alignment

Displayed in real time.

---

### 😊 Expression Detection

Detects facial expressions using MediaPipe blendshapes:

* Smile detection
* Eyebrow raise detection
* Blink detection

---

### 👁 Attention Tracking

Determines whether the user is:

* Looking at camera
* Distracted

Based on eye alignment and pose balance.

---

### 📏 Distance Detection

Estimates distance from camera:

* Far
* Medium
* Close

Calculated using face area ratio.

---

### 🧮 Facial Measurements

Displays real-time measurements:

* Forehead width
* Jaw width
* Face ratio
* Confidence score
* Symmetry score

---

## 🛠 Technologies Used

* Python
* OpenCV
* MediaPipe Face Landmarker
* NumPy

---

## 📂 Project Structure

```
Face-Analyzer/
│── main.py
│── face_landmarker.task
│── README.md
```

---

## ⚙️ Installation & Setup

### Install dependencies

pip install opencv-python mediapipe numpy

### Download model

Download **face_landmarker.task** and place it inside the project folder.

### Run the program

python main.py

---

## 💻 Requirements

* Python 3.8+
* Webcam
* Windows/Linux/Mac

---

## 🎯 Applications

* Face analysis systems
* Computer vision projects
* Research demonstrations
* Smart monitoring systems
* AR/VR face tracking

---
