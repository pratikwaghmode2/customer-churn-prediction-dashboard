from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_generator import DATA_PATH, generate_telecom_churn_data
from src.train_model import (
    CATEGORICAL_FEATURES,
    FEATURES,
    IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    train_and_save,
)


st.set_page_config(page_title="Customer Churn Analytics", page_icon=":bar_chart:", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_telecom_churn_data().to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_artifact():
    if not MODEL_PATH.exists():
        train_and_save()
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        train_and_save()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def score_customers(df: pd.DataFrame) -> pd.DataFrame:
    artifact = load_model_artifact()
    probabilities = artifact["pipeline"].predict_proba(df[FEATURES])[:, 1]
    scored = df.copy()
    scored["ChurnRisk"] = probabilities
    scored["RiskBand"] = pd.cut(
        scored["ChurnRisk"],
        bins=[0, 0.35, 0.65, 1],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    return scored


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label=label, value=value, help=help_text)


def bar_chart(series: pd.Series, title: str, color: str = "#2563eb") -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    series.plot(kind="bar", ax=ax, color=color)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Customers")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.18)
    st.pyplot(fig)


def risk_color(value: float) -> str:
    if value >= 0.65:
        return "background-color: #fee2e2; color: #991b1b;"
    if value >= 0.35:
        return "background-color: #fef3c7; color: #92400e;"
    return "background-color: #dcfce7; color: #166534;"


df = load_data()
metrics = load_metrics()
scored_df = score_customers(df)

with st.sidebar:
    st.title("Churn Controls")
    threshold = st.slider("Retention threshold", 0.10, 0.90, 0.65, 0.05)
    segment = st.selectbox("Customer segment", ["All"] + sorted(df["Contract"].unique().tolist()))
    if st.button("Retrain model", use_container_width=True):
        train_and_save()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()

filtered_df = scored_df if segment == "All" else scored_df[scored_df["Contract"].eq(segment)]
at_risk = filtered_df[filtered_df["ChurnRisk"] >= threshold]

st.title("Customer Churn Prediction & Analytics Dashboard 2026")
st.caption("Python • Pandas • Matplotlib • Scikit-learn • Streamlit")

col1, col2, col3, col4 = st.columns(4)
with col1:
    metric_card("Customers", f"{len(filtered_df):,}")
with col2:
    metric_card("Model accuracy", f"{metrics['accuracy']:.1%}")
with col3:
    metric_card("ROC AUC", f"{metrics['roc_auc']:.1%}")
with col4:
    metric_card("High-risk customers", f"{len(at_risk):,}")

overview_tab, risk_tab, drivers_tab, predictor_tab = st.tabs(
    ["Overview", "Risk Explorer", "Business Drivers", "Single Customer Predictor"]
)

with overview_tab:
    left, right = st.columns(2)
    with left:
        churn_counts = filtered_df["Churn"].value_counts().reindex(["No", "Yes"]).fillna(0)
        bar_chart(churn_counts, "Actual Churn Distribution", "#0f766e")
    with right:
        risk_counts = filtered_df["RiskBand"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
        bar_chart(risk_counts, "Predicted Churn Risk Bands", "#dc2626")

    st.subheader("Revenue Exposure")
    exposure = at_risk["MonthlyCharges"].sum()
    retained_value = at_risk["TotalCharges"].median() if len(at_risk) else 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Monthly revenue at risk", f"${exposure:,.0f}")
    c2.metric("Median lifetime value at risk", f"${retained_value:,.0f}")
    c3.metric("Average high-risk tenure", f"{at_risk['tenure'].mean() if len(at_risk) else 0:.1f} months")

with risk_tab:
    st.subheader("Customer Risk Scores")
    search = st.text_input("Search customer ID")
    table_df = filtered_df
    if search:
        table_df = table_df[table_df["customerID"].str.contains(search, case=False, na=False)]

    display_cols = [
        "customerID",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "tenure",
        "MonthlyCharges",
        "ChurnRisk",
        "RiskBand",
        "Churn",
    ]
    st.dataframe(
        table_df[display_cols]
        .sort_values("ChurnRisk", ascending=False)
        .style.format({"ChurnRisk": "{:.1%}", "MonthlyCharges": "${:.2f}"})
        .map(risk_color, subset=["ChurnRisk"]),
        use_container_width=True,
        height=520,
    )

with drivers_tab:
    st.subheader("Top Churn Drivers")
    if not IMPORTANCE_PATH.exists():
        train_and_save()
    importance_df = pd.read_csv(IMPORTANCE_PATH).head(10)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance_df["feature"][::-1], importance_df["importance_pct"][::-1], color="#2563eb")
    ax.set_xlabel("Relative importance (%)")
    ax.grid(axis="x", alpha=0.18)
    st.pyplot(fig)

    top_three = importance_df.head(3)["feature"].tolist()
    recommendations = {
        "Contract": "Prioritize month-to-month customers with upgrade offers for annual plans.",
        "tenure": "Create onboarding checkpoints during the first months of service.",
        "InternetService": "Audit fiber service quality and pair high-speed plans with support outreach.",
        "OnlineSecurity": "Bundle online security into save offers for customers without protection.",
        "TechSupport": "Offer proactive support sessions to customers with unresolved service needs.",
        "PaymentMethod": "Encourage electronic-check users to move to automatic card or bank payments.",
        "MonthlyCharges": "Review high monthly bills and propose right-sized plans before renewal.",
    }
    for rank, driver in enumerate(top_three, start=1):
        st.info(f"{rank}. {driver}: {recommendations.get(driver, 'Monitor this segment and test targeted retention offers.')}")

with predictor_tab:
    st.subheader("Estimate Churn Risk for One Customer")
    inputs = {}
    left, right = st.columns(2)

    with left:
        for feature in NUMERIC_FEATURES:
            if feature == "SeniorCitizen":
                inputs[feature] = st.selectbox(feature, [0, 1])
            elif feature == "tenure":
                inputs[feature] = st.slider(feature, 1, 72, 12)
            elif feature == "MonthlyCharges":
                inputs[feature] = st.slider(feature, 18.0, 125.0, 74.0)
            else:
                inputs[feature] = st.slider(feature, 18.0, 9000.0, 1200.0)

    with right:
        for feature in CATEGORICAL_FEATURES:
            inputs[feature] = st.selectbox(feature, sorted(df[feature].unique().tolist()))

    candidate = pd.DataFrame([inputs])[FEATURES]
    probability = load_model_artifact()["pipeline"].predict_proba(candidate)[0, 1]
    st.progress(float(probability))
    st.metric("Predicted churn probability", f"{probability:.1%}")

    if probability >= threshold:
        st.warning("Recommended action: contact this customer with a retention offer.")
    else:
        st.success("Recommended action: keep standard engagement cadence.")
