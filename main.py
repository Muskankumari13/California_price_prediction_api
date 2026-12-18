import io
from operator import index
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException , UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


# ==========================================
# 1. INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="California House Price Prediction API",
    description="Predict California house prices using a trained Random Forest model.",
    version="1.0.0"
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

    print("Model loaded successfully!")
    print("Features loaded successfully!")

except FileNotFoundError as e:
    raise RuntimeError(f"Required model file not found: {e}")

except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")


# ==========================================
# 3. INPUT VALIDATION SCHEMA
# ==========================================

class HouseInput(BaseModel):

    medInc: float = Field(
        gt=0,
        description="Median income of neighborhood"
    )

    HouseAge: float = Field(
        gt=0,
        description="Age of the house"
    )

    AvgRooms: float = Field(
        gt=0,
        description="Average number of rooms per household"
    )

    AvgBedrms: float = Field(
        gt=0,
        description="Average number of bedrooms per household"
    )

    Population: float = Field(
        gt=0,
        description="Population of the neighborhood"
    )

    AvgOccup: float = Field(
        gt=0,
        description="Average number of occupants per household"
    )

    Latitude: float = Field(
        gt=0,
        le=90,
        description="Latitude of house location"
    )

    Longitude: float = Field(
        ge=-180,
        le=180,
        description="Longitude of house location"
    )


# ==========================================
# 4. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "California House Price Prediction API",
        "status": "success",
        "endpoint": "Send POST request to /predict",
        "documentation": "/docs"
    }


# ==========================================
# 5. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "success",
        "model": "RandomForestRegressor",
        "model_loaded": model is not None,
        "features": list(features),
        "total_features": len(features)
    }


# ==========================================
# 6. HOUSE PRICE PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(house: HouseInput):

    try:

        # Convert user input into dictionary

        input_values = {
            "medinc": house.medInc,
            "houseage": house.HouseAge,
            "avgrooms": house.AvgRooms,
            "averooms": house.AvgRooms,
            "avgbedrms": house.AvgBedrms,
            "avebedrms": house.AvgBedrms,
            "population": house.Population,
            "avgoccup": house.AvgOccup,
            "aveoccup": house.AvgOccup,
            "latitude": house.Latitude,
            "longitude": house.Longitude
        }

        # Match saved training feature names

        normalized_values = {
            key: value for key, value in input_values.items()
        }

        input_data = pd.DataFrame([{
            feature: normalized_values[
                str(feature).replace("_", "").lower()
            ]
            for feature in features
        }])

        # Generate prediction

        prediction = float(model.predict(input_data)[0])

        # Convert prediction into USD
        # Assumes target was trained in thousands of USD

        price_usd = prediction * 1000

        return {
            "status": "success",
            "predicted_price_usd": round(price_usd, 2),
            "predicted_price_k": round(prediction, 2),
            "currency": "USD",

            "estimated_range": {
                "lower": round(price_usd * 0.9, 2),
                "upper": round(price_usd * 1.1, 2)
            }
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict_file")
async def predict_file(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Please upload a CSV file."
        )
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents.decode("utf-8")))
    reduried_column=[
        "medInc",
        "houseage",
        "avgrooms",
        "averooms",
        "avgbedrms",
        "avebedrms",
        "population",
        "avgoccup",
        "aveoccup",
        "latitude",
        "longitude"
    ]
    
    missing_columns = [col for col in reduried_column if col not in df.columns]
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {', '.join(missing_columns)}"
        )
    if len(df) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV file is empty."
        )
        
    try:
        predictions = model.predict(df[reduried_column])
        output=df.to_csv(index=False)
        return streaming_response(
            io.StringIO(output),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={file.filename}"}
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"File prediction failed: {str(e)}"
        )