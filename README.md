# FinTech Customer Churn Prediction

A beginner-friendly Streamlit dashboard for exploring customer activity, reviewing existing churn-risk predictions, and optionally predicting whether a customer may churn within 90 days.

## Project overview

- **Goal:** Analyze customer churn and identify potentially at-risk customers.
- **Dataset:** `fintech_savings_dormancy.csv` (100,000 records, 17 columns).
- **Target:** `churn_90d` (`1` = churn, `0` = no churn).
- **Class distribution:** 5,000 churn customers and 95,000 non-churn customers.
- **Existing risk report:** `customer_churn_risk_report.csv` (20,000 records). This report contains customer ID, actual outcome, predicted probability, predicted outcome, and risk category.

## Files

```text
FinTech_Project/
├── app.py                          # Streamlit interface
├── fintech_savings_dormancy.csv    # Original input data
├── customer_churn_risk_report.csv  # Existing customer risk predictions
├── Copy_of_FINTECH.ipynb           # Analysis/training notebook
├── churn_model.pkl                 # OPTIONAL: saved fitted ML pipeline
└── README.md                       # This guide
```

