# =========================================
# Ghost Emission Detection - Prediction
# =========================================

import cv2
import numpy as np
import os
from tensorflow import keras

# -----------------------
# Load trained model
# -----------------------
MODEL_PATH = "models/eurosat_cnn_model.h5"
model = keras.models.load_model(MODEL_PATH)

# -----------------------
# Class labels (same order as training)
# -----------------------
classes = [
    'AnnualCrop',
    'Forest',
    'HerbaceousVegetation',
    'Highway',
    'Industrial',
    'Pasture',
    'PermanentCrop',
    'Residential',
    'River',
    'SeaLake'
]

# -----------------------
# Load test image
# -----------------------
IMAGE_PATH = "test_image.png"  # put any satellite image here

img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError("Image not found!")

img = cv2.resize(img, (64, 64))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)

# -----------------------
# Prediction
# -----------------------
pred = model.predict(img)
pred_class = classes[np.argmax(pred)]

print("Predicted land-use class:", pred_class)

# -----------------------
# Ghost Emission Logic
# -----------------------
if pred_class == "Industrial":
    print("⚠️ POTENTIAL GHOST EMISSION ZONE DETECTED")
else:
    print("✅ No ghost emission detected")
