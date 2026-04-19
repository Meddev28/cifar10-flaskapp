
## 🚀 Quick Start

### Prerequisites
- Docker Desktop (for Docker method)
- OR Python 3.10+ (for local method)

### 30-Second Start (Docker)
```bash

# 1. Unzip the file
cifar10-classifier.zip

# 2. Load the image into Docker
docker load -i cifar10-classifier.tar

# 3. Run the container
docker run -p 5000:5000 cifar10-classifier

# 4. Open browser to http://localhost:5000


# 🎯 CIFAR-10 Image Classifier

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3-lightgrey.svg)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![Accuracy](https://img.shields.io/badge/Accuracy-90.75%25-brightgreen.svg)]()

A deep learning web application that classifies images into 10 categories using an 8-layer Convolutional Neural Network trained on the CIFAR-10 dataset.

![CIFAR-10 Classifier Demo](screenshots/demo.png)

## 📋 Table of Contents
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Quick Start](#quick-start)
- [Installation Options](#installation-options)
  - [Option 1: Docker (Recommended)](#option-1-docker-recommended)
  - [Option 2: Local Installation](#option-2-local-installation)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)
- [API Endpoints](#api-endpoints)
- [Performance](#performance)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## ✨ Features

- 🖼️ **Drag & Drop Upload** - Easy image upload interface
- 🔮 **Real-time Predictions** - Instant classification results
- 📊 **Confidence Scores** - Probability distribution for all 10 classes
- 🎨 **Modern UI** - Professional glassmorphism design
- 📱 **Responsive** - Works on desktop and mobile
- 🐳 **Docker Support** - Easy deployment and sharing

## 🏗️ Model Architecture

| Layer Type | Details | Output Shape |
|------------|---------|--------------|
| Conv2D | 32 filters, 3x3 | 32x32x32 |
| Conv2D | 32 filters, 3x3 | 32x32x32 |
| MaxPooling2D | 2x2 | 16x16x32 |
| Conv2D | 64 filters, 3x3 | 16x16x64 |
| Conv2D | 64 filters, 3x3 | 16x16x64 |
| MaxPooling2D | 2x2 | 8x8x64 |
| Conv2D | 128 filters, 3x3 | 8x8x128 |
| Conv2D | 128 filters, 3x3 | 8x8x128 |
| MaxPooling2D | 2x2 | 4x4x128 |
| Conv2D | 256 filters, 3x3 | 4x4x256 |
| Conv2D | 256 filters, 3x3 | 4x4x256 |
| MaxPooling2D | 2x2 | 2x2x256 |
| Flatten | - | 1024 |
| Dense | 10 units, Softmax | 10 |

**Regularization:** Batch Normalization, Dropout (0.2-0.5), L2 Weight Decay


