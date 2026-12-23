# HR Attrition Risk Studio

An interactive People Analytics dashboard built with **Streamlit**, **scikit-learn (Gradient Boosting)**, and **Plotly** to understand employee attrition drivers, assess individual turnover risk, scan teams in batch, and evaluate model transparency.

## Features

- **Workforce Overview:** Filter by department and overtime status with KPI cards, job role attrition rates, overtime impact, income bands, and satisfaction breakdowns.
- **Assess Employee:** Load dataset presets or any employee by ID, edit profile details, view predicted attrition risk vs. company/role averages, inspect local risk drivers, read tailored retention suggestions, and test changes in the **What-If Retention Simulator**.
- **Team Risk Scan:** Upload a CSV matching `HR.csv` columns (or run the 40-employee demo) to score groups and download a prioritized report.
- **Model Transparency:** Inspect Accuracy, Precision, Recall, F1, ROC AUC, threshold trade-offs, confusion matrix, calibration, grouped feature importance, and group fairness checks.

## Run Locally

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io
2. Click **Create app** and select this repository (`tejeshk05/hr-attrition-risk-studio`).
3. Set branch to `main` and main file path to `app.py`.
4. (Recommended) Choose **Python 3.12** under *Advanced settings*.
5. Click **Deploy**.
