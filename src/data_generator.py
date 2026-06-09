from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "telecom_churn.csv"


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def generate_telecom_churn_data(rows: int = 7043, seed: int = 2026) -> pd.DataFrame:
    """Create a realistic telecom churn dataset with known business drivers."""
    rng = np.random.default_rng(seed)

    senior_citizen = rng.binomial(1, 0.16, rows)
    partner = rng.choice(["Yes", "No"], rows, p=[0.48, 0.52])
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], rows, p=[0.42, 0.58]),
        rng.choice(["Yes", "No"], rows, p=[0.12, 0.88]),
    )
    tenure = np.clip(rng.gamma(shape=2.2, scale=16, size=rows).round(), 1, 72).astype(int)

    phone_service = rng.choice(["Yes", "No"], rows, p=[0.9, 0.1])
    multiple_lines = np.where(
        phone_service == "Yes",
        rng.choice(["Yes", "No"], rows, p=[0.45, 0.55]),
        "No phone service",
    )
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], rows, p=[0.35, 0.45, 0.20])

    online_security = np.where(
        internet_service == "No",
        "No internet service",
        rng.choice(["Yes", "No"], rows, p=[0.38, 0.62]),
    )
    tech_support = np.where(
        internet_service == "No",
        "No internet service",
        rng.choice(["Yes", "No"], rows, p=[0.35, 0.65]),
    )
    streaming_tv = np.where(
        internet_service == "No",
        "No internet service",
        rng.choice(["Yes", "No"], rows, p=[0.48, 0.52]),
    )

    contract = rng.choice(["Month-to-month", "One year", "Two year"], rows, p=[0.56, 0.22, 0.22])
    paperless_billing = rng.choice(["Yes", "No"], rows, p=[0.59, 0.41])
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        rows,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    base_charge = np.select(
        [internet_service == "No", internet_service == "DSL", internet_service == "Fiber optic"],
        [25, 55, 78],
    ).astype(float)
    add_ons = (
        (multiple_lines == "Yes") * 12
        + (online_security == "Yes") * 8
        + (tech_support == "Yes") * 9
        + (streaming_tv == "Yes") * 11
    )
    monthly_charges = np.clip(base_charge + add_ons + rng.normal(0, 6, rows), 18, 125).round(2)
    total_charges = np.clip(monthly_charges * tenure + rng.normal(0, 120, rows), monthly_charges, None).round(2)

    churn_logit = (
        -1.45
        + 1.25 * (contract == "Month-to-month")
        + 0.82 * (internet_service == "Fiber optic")
        + 0.62 * (payment_method == "Electronic check")
        + 0.50 * (online_security == "No")
        + 0.45 * (tech_support == "No")
        + 0.35 * (paperless_billing == "Yes")
        + 0.28 * senior_citizen
        - 0.045 * tenure
        + 0.012 * (monthly_charges - monthly_charges.mean())
        - 0.35 * (contract == "Two year")
    )
    churn_probability = sigmoid(churn_logit * 1.752)
    churn = rng.binomial(1, churn_probability)

    return pd.DataFrame(
        {
            "customerID": [f"CUST-{i:05d}" for i in range(1, rows + 1)],
            "gender": rng.choice(["Female", "Male"], rows),
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": np.where(churn == 1, "Yes", "No"),
        }
    )


def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_telecom_churn_data()
    df.to_csv(DATA_PATH, index=False)
    churn_rate = (df["Churn"].eq("Yes").mean() * 100).round(1)
    print(f"Created {DATA_PATH} with {len(df):,} rows. Churn rate: {churn_rate}%")


if __name__ == "__main__":
    main()
