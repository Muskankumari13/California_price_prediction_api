# California House Price Prediction API

A REST API built with **FastAPI** that predicts California house prices from neighborhood data. It serves a **Random Forest** regression model trained on the scikit-learn California Housing dataset, and supports both single predictions (JSON) and batch predictions (CSV upload).

## Model

- **Dataset:** California Housing (`sklearn.datasets.fetch_california_housing`), 20,640 records, 8 features
- **Model:** `RandomForestRegressor` (100 trees), 80/20 train/test split (`random_state=42`)
- **Test results:** R² = **0.80**, mean absolute error ≈ **$32,773** (on the held-out 20% test set)
- **Features:** `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`

## Endpoints

| Method | Path            | Description                                                   |
| ------ | --------------- | ------------------------------------------------------------- |
| GET    | `/`             | Welcome message                                               |
| GET    | `/health`       | Model status and feature list                                 |
| POST   | `/predict`      | Predict the price for one house (JSON)                        |
| POST   | `/predict_file` | Upload a CSV, get it back with a `predicted_price_usd` column |

Interactive documentation is available at `/docs` (Swagger UI).

## Run locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs.

**Live demo:** http://3.25.151.232:8000/docs (hosted on AWS EC2)

## Example request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "medInc": 8.3252,
    "HouseAge": 41,
    "AvgRooms": 6.98,
    "AvgBedrms": 1.02,
    "Population": 322,
    "AvgOccup": 2.56,
    "Latitude": 37.88,
    "Longitude": -122.23
  }'
```

Example response:

```json
{
  "status": "success",
  "predicted_price_usd": 428004.27,
  "predicted_price_k": 428,
  "currency": "USD",
  "estimated_range": {
    "lower": 385203.84,
    "upper": 470804.7
  }
}
```

`estimated_range` is a simple ±10% band around the prediction, not a statistical confidence interval.

## Batch predictions (CSV)

Upload a CSV with these exact column names: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`. The API returns the same file with an added `predicted_price_usd` column.

## Run with Docker

```bash
docker build -t house-price-api .
docker run -p 7860:7860 house-price-api
```

Then open http://localhost:7860/docs.

## Project structure

```
main.py                     FastAPI application
train.py                    Model training and evaluation
explore.py                  Data exploration
House_model.joblib          Trained model
House_model_columns.joblib  Feature names used in training
Dockerfile
requirements.txt
```

## Tech stack

Python, FastAPI, Pydantic, scikit-learn, pandas, joblib, Docker
