# 🚲 BoomBikes — Bike Rental Demand Prediction

An end-to-end machine learning project that predicts daily bike rental demand
for **BoomBikes**, a bike-sharing company, based on weather and seasonal
conditions. Includes a full training pipeline and an interactive Streamlit
web app.

## Project Structure

```
boombikes/
├── data/
│   └── BoomBikes.csv          # Raw dataset (731 days, 2018-2019)
├── models/                     # Created by train.py
│   ├── bike_model.pkl          # Trained model
│   ├── features.pkl            # Feature column order
│   └── metrics.json            # Model comparison metrics
├── images/                      # EDA chart exports (used in report)
├── train.py                     # Training pipeline
├── app.py                       # Streamlit web app
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (creates the models/ folder contents)
python train.py

# 4. Launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## Dataset

The dataset (`BoomBikes.csv`) contains 731 days of bike rental records with
features including season, year, month, weekday, holiday/working-day flags,
weather situation, temperature, humidity, and wind speed. The target
variable is `cnt` — total daily bike rentals.

## Model

Three regression models were trained and compared:

| Model              | R² Score | MAE   | RMSE  |
|--------------------|----------|-------|-------|
| Linear Regression   | 0.859    | 533.3 | 694.7 |
| Decision Tree        | 0.784    | 603.6 | 860.0 |
| **Random Forest**   | **0.900**| 445.1 | 586.0 |

**Random Forest** was selected as the final model.

## App Features

- **Home** — project overview and key dataset stats
- **Explore Data** — interactive charts (trends, seasonality, weather effects, correlations)
- **Predict Demand** — form-based input to get a live demand prediction
- **Model Insights** — model comparison and feature importance
- **About** — project methodology and team

## Tech Stack

Python · Pandas · NumPy · Scikit-Learn · Streamlit · Plotly · Joblib
