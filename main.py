from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal
import string

import numpy as np
import tensorflow as tf

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import UnidentifiedImageError

from preprocess import preprocess_image


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

loaded_models = {}

LABELS = {
    "digits": list("0123456789"),
    "letters": list(string.ascii_uppercase)
}


# -----------------------------
# Load models at startup
# -----------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    for mode in ["digits", "letters"]:

        path = MODEL_DIR / f"{mode}.keras"

        if path.exists():

            loaded_models[mode] = (
                tf.keras.models.load_model(
                    path,
                    compile=False
                )
            )

            print(f"Loaded {mode} model")

        else:
            print(f"Model not found: {path}")

    yield

    loaded_models.clear()


app = FastAPI(
    title="Handwritten Recognition API",
    version="1.0.0",
    lifespan=lifespan
)


# -----------------------------
# Request schema
# -----------------------------

class PredictionRequest(BaseModel):

    image: str = Field(
        min_length=1,
        max_length=1_400_000
    )

    mode: Literal["digits", "letters"] = "digits"


# -----------------------------
# Health check
# -----------------------------

@app.get("/api/health")
def health():

    return {
        "status": "running",
        "available_models": list(
            loaded_models.keys()
        )
    }


# -----------------------------
# Prediction endpoint
# -----------------------------

@app.post("/api/predict")
def predict(request: PredictionRequest):

    if request.mode not in loaded_models:

        raise HTTPException(
            status_code=503,
            detail=f"{request.mode} model is not trained"
        )

    try:

        image, preview = preprocess_image(
            request.image
        )

    except (ValueError, UnidentifiedImageError, OSError):

        raise HTTPException(
            status_code=400,
            detail="Empty or invalid image"
        )

    model = loaded_models[request.mode]

    probabilities = model(
        image,
        training=False
    ).numpy()[0]

    predicted_index = int(
        np.argmax(probabilities)
    )

    labels = LABELS[request.mode]

    prediction = labels[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    sorted_indices = np.argsort(
        probabilities
    )[::-1]

    predictions = [

        {
            "character": labels[i],
            "probability": round(
                float(probabilities[i]) * 100,
                2
            )
        }

        for i in sorted_indices
    ]

    return {

        "prediction": prediction,

        "confidence": round(
            confidence * 100,
            2
        ),

        "probabilities": predictions,

        "processed_image":
            f"data:image/png;base64,{preview}"
    }


# -----------------------------
# Serve frontend
# -----------------------------

app.mount(
    "/",
    StaticFiles(
        directory=FRONTEND_DIR,
        html=True
    ),
    name="frontend"
)