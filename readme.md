# End-to-End Time Series Forecasting System with API

## Overview

This project is a production-ready end-to-end forecasting system built for predicting the next 8 weeks of sales for each state using historical time series data.

The system:
- Trains multiple forecasting models
- Compares model performance automatically
- Selects the best model per state
- Serves predictions through a FastAPI REST API
- Handles missing dates and missing values
- Applies time-series-safe validation
- Uses feature engineering for machine learning and deep learning models

---

# Project Architecture

```text
Data Ingestion
      ↓
Data Cleaning & Missing Date Handling
      ↓
Feature Engineering
      ↓
Train Multiple Forecasting Models
      ↓
Model Evaluation & Comparison
      ↓
Best Model Selection
      ↓
Model Serialization
      ↓
REST API Prediction Service
```

---

# Dataset

The dataset contains:
- State-wise historical sales data
- Date column
- Total sales column
- Category information

Forecasting objective:

```text
Forecast next 8 weeks of sales for each state
```

---

# Features Implemented

## Missing Value Handling
- Missing dates are automatically generated
- Missing sales values are interpolated and forward/back filled

## Feature Engineering

### Lag Features
- t-1
- t-7
- t-30

### Rolling Statistics
- Rolling Mean (7 days)
- Rolling Mean (30 days)
- Rolling Std (7 days)
- Rolling Std (30 days)

### Time Features
- Day of week
- Month
- Holiday flag

---

# Models Implemented

| Model | Type |
|---|---|
| SARIMA | Statistical Forecasting |
| Prophet | Business Forecasting |
| XGBoost | Machine Learning |
| LSTM | Deep Learning |

---

# Model Selection Strategy

Each state is trained independently.

For every state:
1. All models are trained
2. Validation predictions are generated
3. RMSE and MAE are calculated
4. The best-performing model is selected automatically

The selected model is saved for API inference.

---

# Validation Strategy

A strict time-series validation strategy is used.

- Last 8 weeks reserved for validation
- No random shuffling
- No data leakage

---

# Technologies Used

## Backend
- FastAPI
- Uvicorn

## Data Processing
- Pandas
- NumPy

## Machine Learning
- XGBoost
- Prophet
- Statsmodels
- TensorFlow / Keras

## Model Serialization
- Joblib

---

# Project Structure

```text
forecasting_service/
├── data/
├── models/
├── src/
│   ├── data_prep.py
│   ├── train.py
│   └── __init__.py
├── api.py
├── requirements.txt
└── README.md
```

---

# Installation

## Create Virtual Environment

```bash
python -m venv venv
```

## Activate Environment

### Windows
```bash
venv\Scripts\activate
```

### Linux / Mac
```bash
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Training the Models

Run:

```bash
python src/train.py
```

This will:
- preprocess data
- train all models
- evaluate all models
- select best model
- save model artifacts

---

# Running the API

Start the FastAPI server:

```bash
uvicorn api:app --reload
```

API will run at:

```text
http://127.0.0.1:8000
```

Swagger Documentation:

```text
http://127.0.0.1:8000/docs
```

---

# API Endpoints

## Health Check

### GET `/health`

Response:

```json
{
  "status": "ok"
}
```

---

## Get Available States

### GET `/states`

Response:

```json
{
  "available_states": [
    "california",
    "florida",
    "texas"
  ]
}
```

---

## Get Model Information

### GET `/model-info/{state}`

Example:

```text
/model-info/utah
```

Returns:
- best model
- RMSE
- MAE
- trained models
- artifact paths

---

## Predict Forecast

### POST `/predict`

Request:

```json
{
  "state": "utah",
  "weeks": 8
}
```

Response:

```json
{
  "state": "utah",
  "best_model": "sarima",
  "validation_rmse": 1137665.49,
  "validation_mae": 338759.90,
  "daily_forecast": [],
  "weekly_forecast": []
}
```

---

# Forecasting Flow

```text
Historical Data
      ↓
Feature Engineering
      ↓
Train Multiple Models
      ↓
Evaluate on Validation Window
      ↓
Select Best Model
      ↓
Save Model
      ↓
Serve Predictions via API
```

---

# Model Evaluation Metrics

## RMSE
Root Mean Squared Error

```text
RMSE = sqrt( (1/n) * Σ(y - ŷ)^2 )
```

## MAE
Mean Absolute Error

```text
MAE = (1/n) * Σ|y - ŷ|
```

---

# Production Features

- Per-state model training
- Automatic best-model selection
- Recursive forecasting
- REST API serving
- Model artifact persistence
- Time-series-safe validation
- Multi-model architecture
- Structured project design

---

# Future Improvements

- Docker deployment
- CI/CD pipeline
- Cloud deployment
- Automated retraining
- Hyperparameter tuning
- Real-time monitoring
- Forecast visualization dashboard

---

# Sample Output

```json
{
  "state": "utah",
  "best_model": "sarima",
  "validation_rmse": 1137665.49,
  "validation_mae": 338759.90,
  "weekly_forecast": [
    {
      "week_end": "2023-12-10",
      "predicted_sales": 575251001.99
    }
  ]
}
```

---

# Author

Gourav Sharma

Senior Full Stack Developer & AI Engineer