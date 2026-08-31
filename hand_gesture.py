import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import tensorflow as tf
from tensorflow.keras import layers, models


# ============================================================
# 1. DATASET PATH
# ============================================================

dataset_path = "leapGestRecog"

gesture_classes = [
    "01_palm",
    "02_l",
    "03_fist",
    "04_fist_moved",
    "05_thumb",
    "06_index",
    "07_ok",
    "08_palm_moved",
    "09_c",
    "10_down"
]


# ============================================================
# 2. SETTINGS
# ============================================================

IMG_SIZE = 64
MAX_IMAGES_PER_CLASS = 500


print("======================================")
print("HAND GESTURE RECOGNITION")
print("======================================")

print("\nGesture Classes:")

for i, gesture in enumerate(gesture_classes):
    print(f"{i} -> {gesture}")


# ============================================================
# 3. LOAD DATASET
# ============================================================

X = []
y = []

print("\n======================================")
print("LOADING IMAGES")
print("======================================")

for label, gesture in enumerate(gesture_classes):

    count = 0

    for subject in sorted(os.listdir(dataset_path)):

        subject_path = os.path.join(
            dataset_path,
            subject
        )

        if not os.path.isdir(subject_path):
            continue

        gesture_path = os.path.join(
            subject_path,
            gesture
        )

        if not os.path.exists(gesture_path):
            continue

        for filename in os.listdir(gesture_path):

            if count >= MAX_IMAGES_PER_CLASS:
                break

            image_path = os.path.join(
                gesture_path,
                filename
            )

            image = cv2.imread(image_path)

            if image is None:
                continue

            # Resize image
            image = cv2.resize(
                image,
                (IMG_SIZE, IMG_SIZE)
            )

            # Convert BGR to RGB
            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            # Normalize pixels
            image = image.astype(np.float32) / 255.0

            X.append(image)
            y.append(label)

            count += 1

        if count >= MAX_IMAGES_PER_CLASS:
            break

    print(f"{gesture}: {count} images loaded")


# ============================================================
# 4. CONVERT TO NUMPY ARRAYS
# ============================================================

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("\n======================================")
print("PREPROCESSING COMPLETED")
print("======================================")

print("X shape:", X.shape)
print("y shape:", y.shape)


# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n======================================")
print("TRAIN-TEST SPLIT")
print("======================================")

print("Training images:", len(X_train))
print("Testing images:", len(X_test))


# ============================================================
# 6. BUILD CNN MODEL
# ============================================================

print("\n======================================")
print("BUILDING CNN MODEL")
print("======================================")

model = models.Sequential([

    # Input layer
    layers.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    ),

    # Convolution Block 1
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # Convolution Block 2
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # Convolution Block 3
    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # Flatten
    layers.Flatten(),

    # Fully Connected Layer
    layers.Dense(
        128,
        activation="relu"
    ),

    # Dropout
    layers.Dropout(
        0.5
    ),

    # Output Layer
    layers.Dense(
        len(gesture_classes),
        activation="softmax"
    )
])


# ============================================================
# 7. COMPILE MODEL
# ============================================================

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ============================================================
# 8. TRAIN MODEL
# ============================================================

print("\n======================================")
print("TRAINING CNN MODEL")
print("======================================")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)


# ============================================================
# 9. EVALUATE MODEL
# ============================================================

print("\n======================================")
print("MODEL EVALUATION")
print("======================================")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


# ============================================================
# 10. MAKE PREDICTIONS
# ============================================================

print("\nMaking predictions...")

predictions = model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(
    predictions,
    axis=1
)


# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

print("\n======================================")
print("CLASSIFICATION REPORT")
print("======================================")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=gesture_classes
    )
)


# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n======================================")
print("CONFUSION MATRIX")
print("======================================")

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=gesture_classes
)

fig, ax = plt.subplots(figsize=(10, 10))

disp.plot(
    ax=ax,
    xticks_rotation=45,
    cmap="Blues"
)

plt.title(
    "Hand Gesture Recognition - Confusion Matrix"
)

plt.tight_layout()
plt.show()


# ============================================================
# 13. TRAINING ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "CNN Training and Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


# ============================================================
# 14. TRAINING LOSS GRAPH
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    "CNN Training and Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


# ============================================================
# 15. SAMPLE PREDICTIONS
# ============================================================

print("\n======================================")
print("SAMPLE PREDICTIONS")
print("======================================")

plt.figure(figsize=(15, 8))

num_images = 10

for i in range(num_images):

    plt.subplot(2, 5, i + 1)

    plt.imshow(X_test[i])

    actual = gesture_classes[y_test[i]]
    predicted = gesture_classes[y_pred[i]]

    plt.title(
        f"Actual: {actual}\nPredicted: {predicted}"
    )

    plt.axis("off")

plt.suptitle(
    "Hand Gesture Recognition - Sample Predictions"
)

plt.tight_layout()
plt.show()


# ============================================================
# 16. SAVE MODEL
# ============================================================

model.save(
    "hand_gesture_cnn.keras"
)


# ============================================================
# 17. FINAL RESULT
# ============================================================

print("\n======================================")
print("FINAL RESULT")
print("======================================")

print("Images used:", len(X))
print("Image size:", f"{IMG_SIZE} x {IMG_SIZE}")
print("Number of classes:", len(gesture_classes))
print("Model: Convolutional Neural Network (CNN)")
print(f"Accuracy: {test_accuracy * 100:.2f}%")

print("\nModel saved as:")
print("hand_gesture_cnn.keras")

print("\nTask 04 completed successfully!")