from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
from tensorflow import keras

app = FastAPI(title="Ghost Emission Detection API")

# Allow frontend to access backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = keras.models.load_model("models/eurosat_cnn_model.h5")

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

@app.get("/")
def home():
    return {"message": "Ghost Emission Detection API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    npimg = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Invalid image"}

    img = cv2.resize(img, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)[0]
    idx = int(np.argmax(preds))
    label = classes[idx]
    confidence = float(preds[idx])

    # ===============================
    # 🔥 SMART GHOST EMISSION LOGIC
    # ===============================
    high_risk = ["Industrial"]
    medium_risk = ["Highway", "Residential"]
    water_risk = ["River", "SeaLake"]

    if label in high_risk and confidence > 0.60:
        ghost_emission = True
        risk_level = "HIGH"
    elif label in medium_risk and confidence > 0.65:
        ghost_emission = True
        risk_level = "MEDIUM"
    elif label in water_risk and confidence > 0.70:
        ghost_emission = True
        risk_level = "WATER_POLLUTION_RISK"
    else:
        ghost_emission = False
        risk_level = "LOW"

    return {
        "predicted_class": label,
        "confidence": round(confidence * 100, 2),
        "ghost_emission": ghost_emission,
        "risk_level": risk_level
    }
