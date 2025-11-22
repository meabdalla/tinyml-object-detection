# TinyML Object Detection (TensorFlow Lite)

## 📄 Overview
This project demonstrates how to train a lightweight Convolutional Neural Network (CNN) using **TensorFlow** and convert it to **TensorFlow Lite** for deployment on microcontrollers (ESP32, STM32, Arduino Nano 33 BLE).

**Goal:** Classify images (e.g., CIFAR-10 or custom dataset) with minimal memory footprint (<100KB).

## 🛠️ Tech Stack
- **Training:** Python, TensorFlow/Keras
- **Optimization:** Post-training quantization (int8)
- **Deployment:** TensorFlow Lite for Microcontrollers (TFLM)

## 🚀 How to Run
1. Install dependencies:
   ```bash
   pip install tensorflow numpy matplotlib
   ```
2. Run the training script:
   ```bash
   python train_model.py
   ```
3. The script will generate a `model.tflite` and a C header file `model_data.h` ready for embedded use.

## 📊 Model Architecture
- **Input:** 32x32 Grayscale
- **Layers:** Conv2D -> MaxPooling -> Conv2D -> Flatten -> Dense
- **Output:** 10 Classes (Softmax)

## 📜 License
MIT License
