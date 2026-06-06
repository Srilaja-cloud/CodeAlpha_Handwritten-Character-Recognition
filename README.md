# Handwritten Character Recognition using CNN

## 📌 Project Overview

This project implements a Handwritten Character Recognition system using a Convolutional Neural Network (CNN) and the MNIST dataset. The model is trained to recognize handwritten digits from 0 to 9 with high accuracy.

## 🎯 Objective

To develop a deep learning model capable of accurately classifying handwritten digits using image processing and neural network techniques.

## 🛠 Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Matplotlib
* Google Colab

## 📂 Dataset

The project uses the MNIST dataset, which contains:

* 60,000 training images
* 10,000 testing images
* 28 × 28 grayscale images of handwritten digits (0–9)

## 🔄 Project Workflow

1. Load the MNIST dataset
2. Normalize pixel values
3. Reshape images for CNN input
4. Build the CNN architecture
5. Train the model
6. Evaluate model performance
7. Predict handwritten digits
8. Save the trained model

## 🧠 Model Architecture

* Conv2D (32 filters, 3×3 kernel, ReLU)
* MaxPooling2D
* Conv2D (64 filters, 3×3 kernel, ReLU)
* MaxPooling2D
* Flatten Layer
* Dense Layer (128 neurons, ReLU)
* Output Layer (10 neurons, Softmax)

## 📊 Results

The model achieved approximately **98–99% test accuracy** on the MNIST dataset.

## ▶️ How to Run

1. Open the notebook in Google Colab.
2. Run all cells sequentially.
3. The model will be trained and evaluated automatically.
4. View prediction results and accuracy metrics.

## 📁 Files Included

* Handwritten_Character_Recognition.ipynb
* README.md

## ✅ Conclusion

This project demonstrates the effectiveness of Convolutional Neural Networks (CNNs) in image classification tasks. The trained model successfully recognizes handwritten digits with high accuracy and can serve as a foundation for more advanced character recognition systems.
