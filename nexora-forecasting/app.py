from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
from datetime import date
import joblib
import pandas as pd
import sentry_sdk
import os

import utils.transport
import utils.session
MODEL_VERSION = "rf-v1"

sentry_sdk.init(
    dsn=os.getenv("SENTRY_DSN"),
    environment=os.getenv("APP_ENV", "development"),
    release=f"nexora-forecasting@{MODEL_VERSION}",
    send_default_pii=False,
    enable_logs=True, 
    traces_sample_rate=1.0,
    profile_session_sample_rate=1.0,
    profile_lifecycle="trace",
)

saved = joblib.load('models/random_forest.joblib')
rf_model = saved['model']
feature_columns = saved['feature_columns']
sentry_sdk.logger.info("Model loaded: {model_version} with {n_features} features",
                       model_version=MODEL_VERSION, n_features=len(feature_columns))

app = FastAPI(title="Nexora Appointment Forecasting API")

class ForecastRequest(BaseModel):
    clinic: Literal["Lakeside", "Riverside", "Downtown Express", "Hillcrest"] = Field(example="Lakeside")
    forecast_date: date = Field(example="2026-11-24")
    is_holiday: bool = Field(example=False)
    season_flag: Literal["Flu Season", "Allergy Season", "Standard"] = Field(example="Flu Season")

@app.post("/predict") 
def predict_volume(request: ForecastRequest) -> dict:
    sentry_sdk.set_tag("clinic", request.clinic)
    sentry_sdk.set_tag("season_flag", request.season_flag)
    sentry_sdk.set_tag("model_version", MODEL_VERSION)

    data = pd.DataFrame([{
        "Clinic": request.clinic,
        "IsHoliday": int(request.is_holiday),
        "SeasonFlag": request.season_flag,
        "dow": pd.Timestamp(request.forecast_date).dayofweek,
    }])

    data = pd.get_dummies(data, columns=["Clinic", "SeasonFlag", "dow"], dtype=float)

    data = data.reindex(columns=feature_columns, fill_value=0)

    raw_pred = float(rf_model.predict(data)[0])
    pred = max(0.0, raw_pred)

    log_fields = dict(
        clinic=request.clinic,
        forecast_date=str(request.forecast_date),
        predicted=round(pred),
        attributes={
            "model_version": MODEL_VERSION,
            "season_flag": request.season_flag,
            "is_holiday": request.is_holiday,
            "raw_prediction": raw_pred,
        },
    )
    if raw_pred < 0:
        sentry_sdk.logger.warning(
            "Negative prediction clipped to 0 for {clinic} on {forecast_date}", **log_fields)
    else:
        sentry_sdk.logger.info(
            "Prediction for {clinic} on {forecast_date}: {predicted}", **log_fields)

    return {
        "clinic": request.clinic,
        "date": str(request.forecast_date),
        "predicted_appointments": round(pred),
    }
