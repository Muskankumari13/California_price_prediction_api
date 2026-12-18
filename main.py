import io
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="California House Price Prediction API",
    description="Predict California house prices using a trained Random Forest model.",
    version="1.0.0",
)


# ==========================================
# 2. LOAD TRAINED MODEL AND FEATURES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "House_model.joblib"
FEATURES_PATH = BASE_DIR / "House_model_columns.joblib"

try:
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    print("Model and features loaded successfully!")

except FileNotFoundError as e:
    raise RuntimeError(f"Required model file not found: {e}")

except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

# Column names and order exactly as used during training:
# MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
FEATURES = list(features)

# In the California housing dataset the target is in units of $100,000
PRICE_UNIT_USD = 100_000


# ==========================================
# 3. INPUT VALIDATION SCHEMA
# ==========================================

class HouseInput(BaseModel):

    medInc: float = Field(gt=0, description="Median income of neighborhood (in $10,000s)")
    HouseAge: float = Field(gt=0, description="Median age of houses in the block")
    AvgRooms: float = Field(gt=0, description="Average number of rooms per household")
    AvgBedrms: float = Field(gt=0, description="Average number of bedrooms per household")
    Population: float = Field(gt=0, description="Population of the block")
    AvgOccup: float = Field(gt=0, description="Average number of occupants per household")
    Latitude: float = Field(gt=0, le=90, description="Latitude of the block")
    Longitude: float = Field(ge=-180, le=180, description="Longitude of the block")


# ==========================================
# 4. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():
    return {
        "message": "California House Price Prediction API",
        "status": "success",
        "endpoint": "Send POST request to /predict",
        "documentation": "/docs",
    }


# ==========================================
# 5. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health():
    return {
        "status": "success",
        "model": type(model).__name__,
        "model_loaded": model is not None,
        "features": FEATURES,
        "total_features": len(FEATURES),
    }


# ==========================================
# 6. SINGLE PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(house: HouseInput):
    try:
        row = {
            "MedInc": house.medInc,
            "HouseAge": house.HouseAge,
            "AveRooms": house.AvgRooms,
            "AveBedrms": house.AvgBedrms,
            "Population": house.Population,
            "AveOccup": house.AvgOccup,
            "Latitude": house.Latitude,
            "Longitude": house.Longitude,
        }

        # Select columns in the same order as training
        input_data = pd.DataFrame([row])[FEATURES]

        prediction = float(model.predict(input_data)[0])
        price_usd = prediction * PRICE_UNIT_USD

        return {
            "status": "success",
            "predicted_price_usd": round(price_usd, 2),
            "predicted_price_k": round(price_usd / 1000, 2),
            "currency": "USD",
            # Simple +/-10% band, not a statistical confidence interval
            "estimated_range": {
                "lower": round(price_usd * 0.9, 2),
                "upper": round(price_usd * 1.1, 2),
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ==========================================
# 7. BATCH PREDICTION FROM CSV
# ==========================================

@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Please upload a CSV file.",
        )

    contents = await file.read()

    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the CSV file.")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    missing_columns = [col for col in FEATURES if col not in df.columns]
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {', '.join(missing_columns)}",
        )

    try:
        predictions = model.predict(df[FEATURES])

        result = df.copy()
        result["predicted_price_usd"] = (predictions * PRICE_UNIT_USD).round(2)

        output = result.to_csv(index=False)
        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="predictions_{file.filename}"'
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File prediction failed: {str(e)}")