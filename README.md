# Fraud Detection using Machine Learning

This project predicts **fraudulent financial transactions** using machine learning on transaction-level data (**6,362,620 transactions** from the PaySim / Accredian financial transactions dataset).

---

## Project Structure

```text
Fraud-Detection-ML/
├── fraud_pipeline.py                  # Shared feature engineering, model builders, evaluation, and joblib persistence
├── build_notebook_backup.py           # Trains models, saves models/fraud_model.joblib, exports results/, builds notebook
├── data/
│   ├── README.md                      # Instructions for placing data/Fraud.csv
│   └── sample.csv                     # 5-row smoke-test dataset
├── notebooks/
│   └── fraud_detection_analysis.ipynb # Executed end-to-end analysis notebook
├── tests/
│   └── test_pipeline.py               # Pytest smoke tests for feature engineering and model round-trip
├── results/                           # Metrics, reports, and evaluation charts
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Dataset

- **Size:** `6,362,620` transactions (`6,354,407` legitimate, `8,213` fraud; `0.1291%` fraud rate)
- **Source:** PaySim synthetic mobile money dataset on Kaggle ([`ealaxi/paysim1`](https://www.kaggle.com/datasets/ealaxi/paysim1)), placed locally at `data/Fraud.csv` (gitignored; see [data/README.md](data/README.md))
- **Features:** `step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`
- **Target:** `isFraud` (`1` = fraud, `0` = legitimate)
- **Fallback:** Without `data/Fraud.csv`, the pipeline automatically falls back to the 5-row [data/sample.csv](data/sample.csv) as a smoke test.

---

## Approach

1. **Data Cleaning** – Drop high-cardinality IDs (`nameOrig`, `nameDest`) and audit indicator `isFlaggedFraud`.
2. **Feature Engineering** – Create `errorBalanceOrg`, `errorBalanceDest`, `balanceChangeOrg`, `balanceChangeDest`, `amountToOldBalanceOrg`, `amountToOldBalanceDest`, and `logAmount`.
3. **Preprocessing** – Split before fitting transformers (`train_test_split`, `70/30` stratified), median-impute numeric columns, one-hot encode `type`, and standardize features for Logistic Regression.
4. **Model Training** –
   - **Logistic Regression** (`class_weight='balanced'`, standardized)
   - **Random Forest** (`n_estimators=100`, `class_weight='balanced'`)
   - **XGBoost** (`n_estimators=200`, `scale_pos_weight`)
5. **Evaluation & Persistence** – Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, threshold tuning (`0.10`–`0.90`), temporal (`step`) validation, and saving the winning pipeline to `models/fraud_model.joblib`.

---

## Benchmark Results (Full 6.36M Dataset)

Evaluated on `1,908,786` stratified test transactions (`2,464` fraud, `1,906,322` legitimate), stored in [results/metrics.json](results/metrics.json) and [results/model_comparison.csv](results/model_comparison.csv):

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | `0.9789` | `0.9963` | `0.9875` | `0.9998` | `0.9984` | 2,455 | 53 | 9 |
| **Random Forest** | `0.9996` | `0.9963` | `0.9980` | `0.9984` | `0.9967` | 2,455 | 1 | 9 |
| **Logistic Regression** | `0.0216` | `0.9586` | `0.0423` | `0.9908` | `0.5475` | 2,362 | 106,838 | 102 |

- **Threshold Tuning (XGBoost):** Raising the decision threshold from `0.50` to `0.90` reduces false positives from `53` to `10` (Precision `0.9959`) while maintaining `0.9963` Recall (`9` FN) — see [results/threshold_analysis.csv](results/threshold_analysis.csv).
- **Temporal (`step`) Validation (Random Forest):** Trained on `3,186,492` earlier transactions and tested on `3,176,128` later transactions: Precision `0.9998`, Recall `0.9991`, F1 `0.9995`, PR-AUC `1.0000` (`5,503` TP, `1` FP, `5` FN).

### Visual Results

![Precision-Recall Curve Comparison](results/precision_recall_curve.png)
![Confusion Matrix](results/confusion_matrix.png)
![Top 10 Features](results/feature_importance.png)

---

## Business Insights & Limitations

- **Top Fraud Signals (XGBoost):** `errorBalanceOrg` (`0.489`), `newbalanceOrig` (`0.377`), `amount` (`0.040`), `amountToOldBalanceOrg` (`0.030`), and `balanceChangeOrg` (`0.021`).
- **High-Risk Channels:** Fraud is concentrated in `TRANSFER` and `CASH_OUT` transactions involving large amounts and origin/destination balance discrepancies.
- **Recommended Controls:**
  - Flag high-value `TRANSFER` and `CASH_OUT` transactions with step-up authentication (MFA / hold).
  - Tune the classification threshold (e.g., `0.80`–`0.90`) to match fraud-ops review capacity.
- **Production Caveat:** Engineered balance features rely on post-transaction balance fields (`newbalanceOrig`, `newbalanceDest`), which are available in the PaySim log but must be available at scoring time—or replaced with pre-transaction / rolling-window aggregates—in real-time deployment.

---

## Tech Stack

- **Python** – `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`
- **Gradient Boosting** – `xgboost`
- **Notebooks & Testing** – `jupyter`, `nbformat`, `ipykernel`, `pytest`

---

## How to Run

1. Clone this repository and install dependencies:
   ```bash
   git clone https://github.com/saad07072/Fraud-Detection-ML.git
   cd Fraud-Detection-ML
   pip install -r requirements.txt
   ```

2. Download the full dataset (e.g., via `kagglehub` or from [Kaggle `ealaxi/paysim1`](https://www.kaggle.com/datasets/ealaxi/paysim1)) and place it at `data/Fraud.csv` *(optional — falls back to `data/sample.csv` if omitted)*.

3. Run the training pipeline, save `models/fraud_model.joblib`, and regenerate `results/` + the notebook:
   ```bash
   python build_notebook_backup.py
   ```

4. Run the smoke tests:
   ```bash
   python -m pytest -v
   ```

5. Open the executed notebook:
   ```bash
   python -m jupyter notebook notebooks/fraud_detection_analysis.ipynb
   ```

---

## Future Improvements

- Expose `models/fraud_model.joblib` behind a FastAPI/Flask scoring endpoint.
- Evaluate models using only pre-transaction features and rolling customer velocity aggregates.
- Explore sequence models (e.g., LSTM) across account transaction histories.

---

## License

This project is licensed under the **MIT License**.
