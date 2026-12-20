import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="FinTech Churn Dashboard",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 FinTech Customer Churn Dashboard")

st.write(
    "Customer Churn Analysis and Prediction System"
)

# =====================================
# 2. FILE PATHS
# =====================================

folder = Path(__file__).resolve().parent

data_file = folder / "fintech_savings_dormancy.csv"

report_file = folder / "customer_churn_risk_report.csv"

model_file = folder / "churn_model.pkl"

# =====================================
# 3. LOAD DATASET
# =====================================

st.header("📊 Customer Dataset")

if data_file.exists():

    df = pd.read_csv(data_file)

    st.success("Dataset Loaded Successfully!")

else:

    st.error("Dataset File Not Found!")

    st.stop()

# =====================================
# 4. CUSTOMER OVERVIEW
# =====================================

st.header("Customer Overview")

total_customers = len(df)

churn_customers = (
    df["churn_90d"] == 1
).sum()

active_customers = (
    df["churn_90d"] == 0
).sum()

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Customers",
        total_customers
    )

with col2:

    st.metric(
        "Churn Customers",
        churn_customers
    )

with col3:

    st.metric(
        "No Churn Customers",
        active_customers
    )

# =====================================
# 5. DISPLAY CUSTOMER DATA
# =====================================

st.header("Customer Data Preview")

st.dataframe(df.head(100))

# =====================================
# 6. CHURN DISTRIBUTION
# =====================================

st.header("Churn Distribution")

churn_count = df["churn_90d"].value_counts()

st.bar_chart(churn_count)

# =====================================
# 7. REGION WISE ANALYSIS
# =====================================

st.header("Region Wise Customer Analysis")

region = st.selectbox(
    "Select Region",
    df["region"].dropna().unique()
)

region_data = df[
    df["region"] == region
]

st.write(
    "Total Customers in Selected Region:",
    len(region_data)
)

st.dataframe(region_data.head(50))

# =====================================
# 8. CUSTOMER RISK REPORT
# =====================================

st.header("Customer Churn Risk Report")

if report_file.exists():

    risk_df = pd.read_csv(report_file)

    st.success("Risk Report Loaded Successfully!")

    st.dataframe(risk_df.head(100))

    # Risk Distribution

    st.subheader("Risk Category Distribution")

    risk_counts = risk_df[
        "risk_category"
    ].value_counts()

    st.bar_chart(risk_counts)

    # High Risk Customers

    st.subheader("High Risk Customers")

    high_risk = risk_df[
        risk_df["risk_category"] == "High Risk"
    ]

    st.write(
        "Total High Risk Customers:",
        len(high_risk)
    )

    st.dataframe(high_risk.head(50))

else:

    st.warning(
        "Customer Risk Report File Not Found"
    )

# =====================================
# 9. MACHINE LEARNING PREDICTION
# =====================================

st.header("🤖 Customer Churn Prediction")

if model_file.exists():

    st.success("Machine Learning Model Found!")

    # Load Model
    package = joblib.load(model_file)

    model = package["model"]

    threshold = package["threshold"]

    model_name = package["model_name"]

    st.write("Selected Model:", model_name)

    st.write("Prediction Threshold:", threshold)

    # Customer Input Form

    st.subheader("Enter Customer Details")

    input_values = {}

    feature_columns = [
        col for col in df.columns
        if col not in ["customer_id", "churn_90d"]
    ]

    with st.form("customer_prediction_form"):

        for col in feature_columns:

            if df[col].dtype == "object":

                options = sorted(
                    df[col].dropna().unique().tolist()
                )

                input_values[col] = st.selectbox(
                    col,
                    options
                )

            else:

                median_value = df[col].median()

                if pd.isna(median_value):
                    median_value = 0

                if pd.api.types.is_integer_dtype(df[col]):

                    input_values[col] = st.number_input(
                        col,
                        value=int(median_value),
                        step=1
                    )

                else:

                    input_values[col] = st.number_input(
                        col,
                        value=float(median_value)
                    )

        predict_button = st.form_submit_button(
            "Predict Churn Risk"
        )

    if predict_button:

        input_data = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        probability = model.predict_proba(
            input_data
        )[0, 1]

        prediction = int(
            probability >= threshold
        )

        # Risk Category

        if probability >= 0.70:

            risk_category = "High Risk"

        elif probability >= 0.40:

            risk_category = "Medium Risk"

        else:

            risk_category = "Low Risk"

        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

        st.write(
            "Risk Category:",
            risk_category
        )

        if prediction == 1:

            st.error(
                "Customer is likely to churn"
            )

        else:

            st.success(
                "Customer is less likely to churn"
            )

else:

    st.warning(
        "churn_model.pkl file not found. "
        "Dashboard and Risk Analysis are available. "
        "Train and save the model to enable prediction."
    )

# =====================================
# 10. FOOTER
# =====================================

st.markdown("---")

st.write(
    "FinTech Customer Churn Prediction Project"
)