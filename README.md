# Real-Time 3D Head Pose Estimation

This project estimates a person's head direction in real time using a webcam.

It uses facial landmarks and computer vision techniques to detect whether the user is looking center, left, right, up, or down.

## Features

- Real-time webcam input
- Face landmark detection using MediaPipe
- Head direction estimation
- Yaw, pitch, and roll calculation
- Direction label displayed on screen
- Recalibration option
- Clean OpenCV visualization

## Tech Stack

- Python
- OpenCV
- MediaPipe
- NumPy

## Installation

Create a conda environment:

```bash
conda create -n headpose python=3.10 -y
conda activate headpose