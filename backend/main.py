"""
Password Strength API
---------------------
Serves two trained models and the frontend from one FastAPI app.

  password_model.pkl -> scikit-learn DecisionTreeClassifier
  password_model.h5  -> Keras Sequential net (Normalization -> 32 -> 16 -> 3 softmax)

Both models take the same 5 features:
  length, uppercase, lowercase, digits, special
and output a class: 0 = Weak, 1 = Medium, 2 = Strong.

The .h5 model is evaluated with plain NumPy (weights read via h5py), so
TensorFlow is NOT required to run this server.

Run:  uvicorn main:app --reload      (from the backend/ folder)
"""
from __future__ import annotations

import string
from pathlib import Path
from typing import Literal

import h5py
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

FEATURES = ["length", "uppercase", "lowercase", "digits", "special"]
LABELS = {0: "Weak", 1: "Medium", 2: "Strong"}
MAX_PASSWORD_LENGTH = 128


# --------------------------------------------------------------------------- #
# Feature extraction (must match how the models were trained)
# --------------------------------------------------------------------------- #
def extract_features(password: str) -> dict[str, int]:
    return {
        "length": len(password),
        "uppercase": sum(c in string.ascii_uppercase for c in password),
        "lowercase": sum(c in string.ascii_lowercase for c in password),
        "digits": sum(c in string.digits for c in password),
        "special": sum(c in string.punctuation for c in password),
    }


# --------------------------------------------------------------------------- #
# Model wrappers
# --------------------------------------------------------------------------- #
class TreeModel:
    """scikit-learn decision tree loaded from the .pkl file."""

    def __init__(self, path: Path):
        self.model = joblib.load(path)
        self.importances = dict(zip(FEATURES, map(float, self.model.feature_importances_)))

    def predict(self, features: dict[str, int]) -> list[float]:
        row = pd.DataFrame([features], columns=FEATURES)
        return self.model.predict_proba(row)[0].tolist()


class KerasH5Model:
    """Forward pass of the saved Keras net using only NumPy."""

    def __init__(self, path: Path):
        with h5py.File(path, "r") as f:
            w = f["model_weights"]
            norm = w["normalization"]["normalization"]
            self.mean = np.array(norm["mean"], dtype=np.float32)
            self.var = np.array(norm["variance"], dtype=np.float32)
            self.layers = []
            for name in ("dense", "dense_1", "dense_2"):
                g = w[name]["sequential"][name]
                self.layers.append((np.array(g["kernel"], dtype=np.float32),
                                    np.array(g["bias"], dtype=np.float32)))

    def predict(self, features: dict[str, int]) -> list[float]:
        x = np.array([[features[k] for k in FEATURES]], dtype=np.float32)
        x = (x - self.mean) / np.maximum(np.sqrt(self.var), 1e-7)  # Normalization layer
        for i, (kernel, bias) in enumerate(self.layers):
            x = x @ kernel + bias
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)  # ReLU
        x = x - x.max(axis=1, keepdims=True)  # softmax
        e = np.exp(x)
        return (e / e.sum(axis=1, keepdims=True))[0].tolist()


tree_model = TreeModel(MODEL_DIR / "password_model.pkl")
nn_model = KerasH5Model(MODEL_DIR / "password_model.h5")

MODELS = {"decision_tree": tree_model, "neural_network": nn_model}
MODEL_NAMES = {"decision_tree": "Decision tree", "neural_network": "Neural network"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def run_model(key: str, features: dict[str, int]) -> dict:
    probs = MODELS[key].predict(features)
    idx = int(np.argmax(probs))
    return {
        "key": key,
        "name": MODEL_NAMES[key],
        "label": LABELS[idx],
        "class_id": idx,
        "confidence": round(probs[idx], 4),
        "probabilities": {LABELS[i]: round(p, 4) for i, p in enumerate(probs)},
    }


def suggestions(pw: str, f: dict[str, int]) -> list[str]:
    tips = []
    if f["length"] < 14:
        n = 14 - f["length"]
        tips.append(f"Add {n} more character{'s' if n != 1 else ''} to reach 14, "
                    "the length where the decision tree rates a password Strong.")
    if f["uppercase"] == 0:
        tips.append("Mix in an uppercase letter.")
    if f["lowercase"] == 0:
        tips.append("Mix in a lowercase letter.")
    if f["digits"] == 0:
        tips.append("Add a number.")
    if f["special"] == 0:
        tips.append("Add a symbol such as ! or #.")
    if len(pw) > 1 and len(set(pw)) <= len(pw) // 3:
        tips.append("Too many repeated characters. Vary them.")
    return tips


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
class PredictRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=MAX_PASSWORD_LENGTH)
    model: Literal["decision_tree", "neural_network", "both"] = "both"


app = FastAPI(title="Password Strength API", version="1.0.0")

# Only needed if you serve the frontend from a different origin (e.g. Live Server on :5500).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "features": FEATURES,
        "models": MODEL_NAMES,
        "decision_tree_feature_importance": tree_model.importances,
        "max_password_length": MAX_PASSWORD_LENGTH,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    # Passwords are never logged or stored. POST keeps them out of URLs and access logs.
    features = extract_features(req.password)
    keys = list(MODELS) if req.model == "both" else [req.model]
    results = [run_model(k, features) for k in keys]
    body = {
        "features": features,
        "results": results,
        "agree": len({r["label"] for r in results}) == 1,
        "suggestions": suggestions(req.password, features),
    }
    return JSONResponse(body, headers={"Cache-Control": "no-store"})


# --------------------------------------------------------------------------- #
# Frontend (served by FastAPI so everything runs on one port)
# --------------------------------------------------------------------------- #
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
