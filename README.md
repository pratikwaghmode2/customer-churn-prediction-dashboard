# Customer Churn Prediction & Analytics Dashboard 2026

An end-to-end machine learning project for telecom customer churn prediction with a Streamlit analytics dashboard.

## Highlights

- Generates a realistic telecom dataset with 7,043 customer records.
- Trains a Scikit-learn churn model using a full preprocessing pipeline.
- Saves model metrics, feature importance, and reusable model artifacts.
- Provides an interactive Streamlit dashboard for churn risk scores, drivers, and retention recommendations.

## Tech Stack

Python, Pandas, NumPy, Matplotlib, Scikit-learn, Streamlit, Joblib

## Project Structure

```text
.
+-- app.py
+-- requirements.txt
+-- src/
|   +-- data_generator.py
|   +-- train_model.py
+-- data/
|   +-- telecom_churn.csv
+-- models/
|   +-- churn_model.joblib
|   +-- metrics.json
+-- reports/
    +-- feature_importance.csv
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Project

Create the dataset:

```bash
python src/data_generator.py
```

Train the model:

```bash
python src/train_model.py
```

Launch the dashboard:

```bash
streamlit run app.py
```

## Dashboard Views

- Overview: model quality, churn distribution, risk bands, and revenue exposure.
- Risk Explorer: searchable customer-level churn probabilities.
- Business Drivers: feature importance and retention recommendations.
- Single Customer Predictor: real-time churn scoring for a custom customer profile.

## Resume Summary

**Customer Churn Prediction & Analytics Dashboard | Python, Pandas, Matplotlib, Scikit-learn, Streamlit**

- Built an end-to-end machine learning pipeline to predict telecom customer churn across 7,000+ customer records.
- Developed an interactive Streamlit dashboard to visualize churn risk scores, customer segments, and key business drivers.
- Identified top churn factors using model feature importance and translated findings into actionable retention recommendations.
