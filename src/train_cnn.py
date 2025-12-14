# =========================================
# EuroSAT CNN Training
# Ghost Emission Project
# =========================================

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------------------
# Configuration
# -----------------------------------------
DATASET_DIR = "EuroSAT"   # Dataset folder
IMG_SIZE = 64
EPOCHS = 5
BATCH_SIZE = 32

# -----------------------------------------
# Create models folder (IMPORTANT)
# -----------------------------------------
os.makedirs("models", exist_ok=True)

# -----------------------------------------
# Load Dataset
# -----------------------------------------
print("🔹 Loading dataset...")

classes = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d))
])

print("🔹 Classes:", classes)

images = []
labels = []

for label, cls in enumerate(classes):
    cls_path = os.path.join(DATASET_DIR, cls)

    for img_name in os.listdir(cls_path):
        img_path = os.path.join(cls_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        images.append(img)
        labels.append(label)

X = np.array(images, dtype="float32") / 255.0
y = np.array(labels)

print("🔹 Total images loaded:", X.shape[0])

# -----------------------------------------
# Train / Test Split
# -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------------------
# Build CNN Model
# -----------------------------------------
print("🔹 Building CNN model...")

model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(64, 64, 3)),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(len(classes), activation="softmax")
])

model.summary()

# -----------------------------------------
# Compile Model
# -----------------------------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------------------
# Train Model
# -----------------------------------------
print("🚀 Training started...")

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1
)

# -----------------------------------------
# Evaluate Model
# -----------------------------------------
test_loss, test_acc = model.evaluate(X_test, y_test)
print("✅ Test Accuracy:", test_acc)

# -----------------------------------------
# Save Model
# -----------------------------------------
model.save("models/eurosat_cnn_model.h5")
print("💾 Model saved at: models/eurosat_cnn_model.h5")
