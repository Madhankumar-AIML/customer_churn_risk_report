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

**Note:** If your file is named `fintech_savings_dormancy 1.csv`, rename it to `fintech_savings_dormancy.csv` to match the original app code. The corrected dashboard may accept either name.

## Requirements

- Windows computer with Python/Anaconda installed
- Python packages: `streamlit`, `pandas`, `scikit-learn`, `joblib`
- Jupyter Notebook for model training (optional)

## Run locally with Anaconda Prompt (Windows)

1. Open **Anaconda Prompt** from the Windows Start menu.
2. Change into the project directory:

   ```cmd
   cd /d "C:\Users\kmada\OneDrive\Desktop\FinTech_Project"
   ```

3. Install the required packages (if not installed):

   ```cmd
   python -m pip install streamlit pandas scikit-learn joblib
   ```

4. Check that `app.py` and the CSV are in the folder:

   ```cmd
   dir
   ```

5. Start the application:

   ```cmd
   python -m streamlit run app.py
   ```

6. Open **http://localhost:8501** in your browser. Leave Anaconda Prompt open while using the dashboard.
7. To stop the application, return to Anaconda Prompt and press **Ctrl+C**.

## Dashboard sections

With the corrected app code, the following sections work without a saved model:

- Total customer, churn, and non-churn counts
- Churn distribution chart
- Customer data preview
- Region filter
- Customer risk report and risk-category counts (when the risk report CSV is present)

**Live individual-customer prediction requires `churn_model.pkl`.** The risk-report CSV is *not* a substitute for this trained model file.

## Save the trained model for live prediction

In Jupyter Notebook, first run the cells that define and **fit** `best_model`. It should be a complete preprocessing + classifier pipeline that accepts the original feature columns (without `customer_id` and `churn_90d`). Then execute:

```python
import joblib
from pathlib import Path

project_dir = Path(r"C:\Users\kmada\OneDrive\Desktop\FinTech_Project")
model_package = {
    "model": best_model,      # Must already be fitted
    "threshold": 0.5,         # Replace with validated threshold if available
    "model_name": "Best Churn Prediction Model",
}
joblib.dump(model_package, project_dir / "churn_model.pkl")
print("Saved:", project_dir / "churn_model.pkl")
```

If `best_model` is not defined, run your notebook's model-training cells or use the actual variable name of the fitted pipeline. **Do not save an untrained classifier or an encoder-less model if the app sends raw categorical inputs.**

Restart the Streamlit application after placing the model file in the folder. Only load `.pkl` files you created and trust.

## Common errors and fixes

| Message | Meaning | Fix |
|---|---|---|
| `FileNotFoundError: churn_model.pkl` | The app tries to load a model that is missing. | Use the corrected app with optional model loading, or train and save the model. |
| `FileNotFoundError: fintech_savings_dormancy.csv` | Dataset name or location does not match the script. | Copy or rename the CSV into the project folder. |
| `No module named streamlit` | Streamlit is not available in the active Python environment. | Run `python -m pip install streamlit`. |
| `File does not exist: app.py` | Terminal is in a different folder. | Run the `cd /d` command above, then `dir`. |
| `NameError: best_model is not defined` | Notebook variable does not exist in the current kernel. | Run model-training cells before the model-save cell. |

## Model quality and interpretation

Churn is comparatively rare (5% of the supplied dataset). For this imbalanced classification problem, compare precision, recall, F1, ROC-AUC, and PR-AUC instead of relying only on accuracy. Risk categories in the provided report mean **Low, Medium, or High** predicted risk, not guaranteed outcomes.

## Optional next steps

1. Review missing values, categorical features, and class imbalance in the notebook.
2. Compare Logistic Regression, Random Forest, and Extra Trees pipelines.
3. Evaluate probabilities and choose a suitable classification threshold.
4. Save the selected fitted pipeline in `churn_model.pkl`.
5. Add MySQL storage only after setting up and testing a database connection; this README does not assume MySQL is already connected to the dashboard.

## Tech stack

Python, pandas, scikit-learn, joblib, Streamlit, Jupyter Notebook; MySQL is optional for persistence.
