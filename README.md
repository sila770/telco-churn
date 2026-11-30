# Predicting Customer Churn for a Telecom Provider

Group project for **Data Science and AI ‚Äì Assignment 2 (Option A)**, Prof. Hunter Yan.

We predict which customers of a telecom provider are likely to cancel (churn) so that a retention team can act before they leave. The project covers the full data science workflow: cleaning, exploratory analysis, feature engineering, training and comparing three classifiers, tuning the decision cutoff, checking fairness, and exporting the final model.

## Key results

| Model | CV F1 (5-fold) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.594 | 0.798 | 0.650 | 0.516 | 0.575 |
| Decision Tree (depth 5) | 0.578 | 0.789 | 0.620 | 0.527 | 0.569 |
| **Random Forest (final)** | 0.562 | **0.808** | **0.679** | 0.527 | **0.593** |

At the chosen **0.40 cutoff**, the Random Forest catches **64.7%** of churners (precision 60.8%) and flags 28.2% of customers for retention outreach.

## Repository contents

| Folder / file | What it contains |
|---|---|
| `data/` | The original Telco Customer Churn CSV from Kaggle (unmodified) |
| `notebook/Assignment_2.ipynb` | All code, from loading the data to model export, with outputs already visible |
| `model/churn_model.joblib` | The trained Random Forest (final model) |
| `requirements.txt` | Python libraries and versions needed |

## How to run

**Option 1: Google Colab (easiest, nothing to install)**
1. Open `notebook/Assignment_2.ipynb` on GitHub and click **Open in Colab**, or upload it at [colab.research.google.com](https://colab.research.google.com).
2. Upload `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` to the Colab session.
3. Click **Runtime ‚Üí Run all**.

**Option 2: Locally (Jupyter)**
```bash
git clone https://github.com/sila770/telco-churn.git
cd telco-churn
pip install -r requirements.txt
jupyter notebook notebook/Assignment_2.ipynb
```
Then run all cells.

> The model was saved with scikit-learn 1.6.1 and NumPy 2.x. Use these versions, or loading the `.joblib` file may fail.

## Using the trained model

The model expects **28 columns in a fixed order**: raw (unscaled) numbers plus 0/1 dummy columns. It is a scikit-learn `RandomForestClassifier`, so `model.feature_names_in_` lists the exact columns.

```python
import joblib
import pandas as pd

model = joblib.load("model/churn_model.joblib")

# Start every column at 0, then fill in one customer's details
customer = dict.fromkeys(model.feature_names_in_, 0)
customer.update({
    "tenure": 3,                          # months with the company
    "MonthlyCharges": 85.0,
    "TotalCharges": 255.0,                # 3 months x $85
    "AvgMonthlySpend": 85.0,              # TotalCharges / tenure
    "NumAddOns": 1,                       # number of the 6 add-on services
    "StreamingTV_Yes": 1,                 # the 1 add-on
    "PhoneService_Yes": 1,
    "InternetService_Fiber optic": 1,
    "PaperlessBilling_Yes": 1,
    "PaymentMethod_Electronic check": 1,
    # Contract: both Contract_ columns = 0 means month-to-month
    # TenureGroup: all three = 0 means the 0-12 months group
})
X_new = pd.DataFrame([customer])[model.feature_names_in_]

prob = model.predict_proba(X_new)[0, 1]
print(f"Churn probability: {prob:.1%}")
print("Flag for retention" if prob >= 0.40 else "No action")   # 0.40 = our business cutoff
# Output: Churn probability: 76.0% ‚Üí Flag for retention
```

## Dataset source documentation

| | |
|---|---|
| **Dataset** | Telco Customer Churn |
| **Source** | Kaggle, uploaded by BlastChar: https://www.kaggle.com/datasets/blastchar/telco-customer-churn |
| **Original creator** | IBM (sample dataset from IBM Cognos Analytics / Watson Analytics) |
| **Licence** | Data files ¬© Original Authors (as listed on Kaggle). Publicly available, used for educational purposes only |
| **Date accessed / downloaded** | 24 November 2026 |
| **File** | `WA_Fn-UseC_-Telco-Customer-Churn.csv` (Kaggle version 1, 977,501 bytes) |
| **Size** | 7,043 rows (customers) √ó 21 columns |
| **Target** | `Churn` (Yes = customer left in the last month). 1,869 Yes (26.5%) and 5,174 No (73.5%) |

**Columns:** demographics (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), account details (`tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`), services (`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`), the identifier `customerID`, and the target `Churn`.

**Preprocessing steps applied before modelling** (all in the notebook. The raw CSV in `data/` is untouched):
1. **Data type fix:** `TotalCharges` was stored as text and converted to numeric, so 11 blank values became missing.
2. **Missing values:** all 11 belonged to customers with `tenure = 0` (new, not yet billed), so they were filled with **0** rather than dropped.
3. **Identifier removed:** `customerID` was dropped (no predictive value).
4. **Recoding:** `SeniorCitizen` was changed from 0/1 to No/Yes, to match the other binary columns.
5. **Duplicates:** 22 rows were identical once `customerID` was removed. They were **kept**, because they are different customers.
6. **Outliers:** the 2.5 SD rule flagged only `TotalCharges` (90 customers, right-skewed). They were **kept** as genuine long-tenure customers.
7. **Category merging:** "No internet service" and "No phone service" were merged into "No".
8. **Feature engineering:**
   - `TenureGroup` bins tenure into 0‚Äì12, 13‚Äì24, 25‚Äì48 and 49+ months.
   - `NumAddOns` counts the 6 add-on services.
   - `AvgMonthlySpend` = `TotalCharges` √∑ `tenure`. It was excluded from Logistic Regression because it correlates 0.996 with `MonthlyCharges`.
9. **Encoding:** 17 categorical columns were one-hot encoded with `drop_first=True`.
10. **Split and scaling:** an 80/20 stratified train/test split (`random_state=42`). Numeric features were standardised for Logistic Regression only, with the scaler fitted on the training set. The Random Forest uses unscaled values.

## Team

| Student ID | Responsibility |
|---|---|
| BMT28053 | Project lead, report assembly, ethics declaration, submission |
| BMT28091 | Data loading, cleaning, EDA, feature engineering (notebook sections 1‚Äì4) |
| BMT28006 | Modelling, evaluation, cutoff tuning, fairness, model export (notebook sections 5‚Äì9) |
| BMT28082 | GitHub repository, README and dataset documentation, demo video |

## References

- BlastChar. (2018). *Telco customer churn* [Data set]. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825‚Äì2830.

## AI use

Claude (Anthropic) was used to explain requirements and to help write and explain code. All code was run, checked and understood by the group.
