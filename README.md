# Hand Gesture Recognition using CNN

## 📌 Project Overview

This project implements a **Hand Gesture Recognition System** using a
**Convolutional Neural Network (CNN)**.

The model is trained to identify and classify different hand gestures
from image data. This project was completed as part of **SkillCraft
Technology Task 04**.

## 🎯 Objective

The objective of this project is to develop a machine learning model
that can accurately recognize different hand gestures from images,
enabling intuitive human-computer interaction and gesture-based
control systems.

## 📂 Dataset

The project uses the **LeapGestRecog** hand gesture dataset.

The dataset contains 10 different hand gesture classes:

1. Palm
2. L
3. Fist
4. Fist Moved
5. Thumb
6. Index
7. OK
8. Palm Moved
9. C
10. Down

For this implementation, **500 images from each gesture class** were
used, resulting in:

- Total images: **5,000**
- Training images: **4,000**
- Testing images: **1,000**

The complete dataset is not included in this repository because of its
large size.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

## 🔄 Data Preprocessing

The images were processed using the following steps:

1. Images were loaded using OpenCV.
2. Images were resized to **64 × 64 pixels**.
3. Images were converted from BGR to RGB.
4. Pixel values were normalized to the range **0–1**.
5. The dataset was divided into training and testing sets using an
   80:20 split.

## 🧠 CNN Architecture

The CNN model consists of:

- Input layer
- 3 Convolutional layers
- 3 Max Pooling layers
- Flatten layer
- Dense layer with 128 neurons
- Dropout layer
- Output layer with 10 classes

The model uses:

- **Optimizer:** Adam
- **Loss Function:** Sparse Categorical Crossentropy
- **Activation Function:** ReLU
- **Output Activation:** Softmax
- **Epochs:** 10
- **Batch Size:** 32

## 📊 Model Performance

The trained CNN achieved:

### **100% Test Accuracy**

Performance on the test set:

| Metric | Result |
|--------|--------|
| Test Accuracy | 100% |
| Test Images | 1,000 |
| Number of Classes | 10 |

The classification report achieved **1.00 precision, recall, and F1-score
for all 10 gesture classes** on this test split.

## 📈 Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The project also generates:

- Training vs Validation Accuracy graph
- Training vs Validation Loss graph
- Confusion Matrix
- Sample prediction images

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/akshara599/hand-gesture-recognition.git