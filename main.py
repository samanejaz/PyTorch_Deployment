
import os
import json
import logging
from pathlib import Path

import torch
import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any

from model import DynamicNet, build_sequential_model


# ==================================================
# 1. Application Configuration
# ==================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")

app = FastAPI(
    title="Steel Industry Energy Consumption API",
    description="PyTorch model for predicting Usage_kWh",
    version="1.0.0"
)


# ==================================================
# 2. Load Model Checkpoint
# ==================================================

checkpoint_path = BASE_DIR / "best_model.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)


# ==================================================
# 3. Reconstruct Best Model Architecture
# ==================================================

model_type = checkpoint["model_type"]

input_dim = checkpoint["input_dim"]
output_dim = checkpoint["output_dim"]
hidden_units = checkpoint["hidden_units"]

if model_type == "DynamicNet":

    model = DynamicNet(
        input_dim=input_dim,
        hidden_units=hidden_units,
        output_dim=output_dim
    )

elif model_type == "Sequential":

    model = build_sequential_model(
        input_dim=input_dim,
        hidden_units=hidden_units,
        output_dim=output_dim
    )

else:
    raise ValueError(f"Unsupported model type: {model_type}")


model.load_state_dict(checkpoint["state_dict"])

model.to(DEVICE)
model.eval()


# ==================================================
# 4. Load Preprocessing Objects
# ==================================================

preprocessing = joblib.load(
    BASE_DIR / "preprocessing.joblib"
)

preprocessor = preprocessing["preprocessor"]
y_scaler = preprocessing["y_scaler"]

input_features = preprocessing["input_features"]

# Verify model and preprocessing dimensions

transformed_dim = len(preprocessor.get_feature_names_out())

if input_dim != transformed_dim:
    raise ValueError(
        f"Model input dimension ({input_dim}) "
        f"does not match preprocessing output "
        f"dimension ({transformed_dim})"
    )


# ==================================================
# 5. Load Feature Configuration
# ==================================================

with open(
    BASE_DIR / "feature_config.json",
    "r"
) as f:

    feature_config = json.load(f)


date_column = feature_config["date_column"]

date_features = feature_config["date_features"]


# ==================================================
# 6. Feature Engineering
# ==================================================

def feature_engineering(data):

    data = data.copy()

    data[date_column] = pd.to_datetime(
        data[date_column],
        dayfirst=True,
        errors="raise"
    )

    data["hour"] = data[date_column].dt.hour
    data["month"] = data[date_column].dt.month
    data["day"] = data[date_column].dt.day

    data["hour_sin"] = np.sin(
        2 * np.pi * data["hour"] / 24
    )

    data["hour_cos"] = np.cos(
        2 * np.pi * data["hour"] / 24
    )

    data.drop(
        columns=feature_config["dropped_columns"],
        inplace=True
    )

    return data


# ==================================================
# 7. Prediction Request Schema
# ==================================================

class PredictionRequest(BaseModel):

    records: list[dict[str, Any]]


# ==================================================
# 8. Home Endpoint
# ==================================================

@app.get("/")
def home():

    return {
        "message": "Steel Industry Energy Consumption API",
        "status": "Running"
    }


# ==================================================
# 9. Health Endpoint
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(DEVICE)
    }


# ==================================================
# 10. Prediction Endpoint
# ==================================================

@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        if not request.records:
            raise HTTPException(
                status_code=400,
                detail="At least one record is required."
            )

        # Convert JSON into DataFrame

        data = pd.DataFrame(request.records)

        # Validate required columns

        required_columns = [
            col for col in input_features
            if col not in date_features
        ]

        required_columns.append(date_column)

        missing_columns = [
            col for col in required_columns
            if col not in data.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Missing columns: {missing_columns}"
            )

        # Validate dates

        parsed_dates = pd.to_datetime(
            data[date_column],
            dayfirst=True,
            errors="coerce"
        )

        if parsed_dates.isna().any():
            raise HTTPException(
                status_code=400,
                detail="Invalid or missing date values."
            )

        data[date_column] = parsed_dates

        # Match training-time missing-value handling

        data.replace(
            [np.inf, -np.inf, "?", 0],
            np.nan,
            inplace=True
        )

        # Apply feature engineering

        data = feature_engineering(data)

        # Maintain training feature order

        data = data[input_features]

        # Apply fitted preprocessing

        X_processed = preprocessor.transform(data)

        X_processed = np.asarray(
            X_processed,
            dtype=np.float32
        )

        # Convert to PyTorch tensor

        X_tensor = torch.as_tensor(
            X_processed,
            dtype=torch.float32,
            device=DEVICE
        )

        # Generate predictions

        with torch.inference_mode():

            predictions_scaled = model(X_tensor).cpu().numpy()

        # Inverse transform into original kWh units

        predictions_kwh = y_scaler.inverse_transform(
            predictions_scaled
        )

        return {
            "predictions": [
                round(float(value), 4)
                for value in predictions_kwh.flatten()
            ],
            "unit": "kWh",
            "count": len(predictions_kwh)
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception("Prediction request failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the input data and server logs."
        )
