# Fraud Detection using Machine Learning

This project predicts **fraudulent financial transactions** using machine learning on transaction-level data (designed for the ~6.36M-row Accredian / PaySim financial transactions dataset).

---

## Project Structure

```text
Fraud-Detection-ML/
├── fraud_pipeline.py                 # Shared feature engineering, model builders, evaluation, and joblib persistence
├── build_notebook_backup.py          # Trains models, saves models/fraud_model.joblib, exports results/, builds notebook
├── data/
│   ├── README.md                     # Instructions for placing data/Fraud.csv
│   └── sample.csv                    # 5-row smoke-test dataset
├── notebooks/
│   └── fraud_detection_analysis.ipynb # Interactive end-to-end analysis notebook
├── tests/
│   └── test_pipeline.py              # Pytest smoke tests for feature engineering and model round-trip
├── results/                          # Metrics, reports, and evaluation charts
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Dataset

- **Full dataset (not committed):** ~6.36 million transactions (`6,354,407` legitimate, `8,213` fraud; ~0.129% fraud rate) placed locally at `data/Fraud.csv` (see [data/README.md](data/README.md)).
- **Features:** `step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`
- **Target:** `isFraud` (`1` = fraud, `0` = legitimate)
- **Fallback:** Without `data/Fraud.csv`, the pipeline automatically falls back to the 5-row `data/sample.csv` strictly as a smoke test.

---

## Approach

1. **Data Cleaning** – Drop high-cardinality IDs (`nameOrig`, `nameDest`) and audit indicator `isFlaggedFraud`.
2. **Feature Engineering** – Create `errorBalanceOrg`, `errorBalanceDest`, `balanceChangeOrg`, `balanceChangeDest`, `amountToOldBalanceOrg`, `amountToOldBalanceDest`, and `logAmount`.
3. **Preprocessing** – Split before fitting transformers (`train_test_split` with stratification), median-impute numeric columns, one-hot encode `type`, and standardize features for Logistic Regression.
4. **Model Training** –
   - Logistic Regression (`class_weight='balanced'`, standardized)
   - Random Forest (`class_weight='balanced'`)
   - XGBoost (`scale_pos_weight`)
5. **Evaluation & Persistence** – Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, threshold tuning, temporal (`step`) validation, and saving the best pipeline to `models/fraud_model.joblib`.

---

## Benchmark Summary

Results on the full **6,362,620-transaction** PaySim dataset (`8,213` fraud / `6,354,407` legitimate, `0.1291%` fraud rate) are saved in [results/metrics.json](results/metrics.json) and [results/model_comparison.csv](results/model_comparison.csv):

- **XGBoost (Selected by PR-AUC):** PR-AUC `0.9984`, ROC-AUC `0.9998`, Precision `0.9789`, Recall `0.9963`, F1 `0.9875` (`2,455` TP, `53` FP, `9` FN on `1,908,786` test rows)
- **Random Forest:** PR-AUC `0.9967`, ROC-AUC `0.9984`, Precision `0.9996`, Recall `0.9963`, F1 `0.9980` (`2,455` TP, `1` FP, `9` FN)
- **Logistic Regression:** ROC-AUC `0.9908`, PR-AUC `0.5475`, Recall `0.9586`, Precision `0.0216`
- **Temporal (`step`) Validation (Random Forest):** `3,186,492` train / `3,176,128` test rows, PR-AUC `1.0000`, F1 `0.9995` (`5,503` TP, `1` FP, `5` FN)
- **Key Fraud Signals:** `errorBalanceOrg`, `newbalanceOrig`, `oldbalanceOrg`, `amount`, and transaction types `TRANSFER` & `CASH_OUT`.

---

## Tech Stack

- **Python** – `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`
- **Gradient Boosting** – `xgboost`
- **Notebooks & Testing** – `jupyter`, `nbformat`, `ipykernel`, `pytest`

---

## How to Run

1. Clone this repo:
   ```bash
   git clone https://github.com/saad07072/Fraud-Detection-ML.git
   cd Fraud-Detection-ML
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. *(Optional)* Place the full dataset at `data/Fraud.csv` (otherwise `data/sample.csv` is used as a smoke test).

4. Run the pipeline, save `models/fraud_model.joblib`, and regenerate the notebook + `results/`:
   ```bash
   python build_notebook_backup.py
   ```

5. Run the smoke tests:
   ```bash
   python -m pytest -v
   ```

6. Open the Jupyter Notebook:
   ```bash
   python -m jupyter notebook notebooks/fraud_detection_analysis.ipynb
   ```

---

## Future Improvements

- Try sequence/deep learning models (e.g., LSTM) across customer transaction histories.
- Expose the saved `models/fraud_model.joblib` pipeline behind a FastAPI/Flask scoring API.
- Evaluate strict out-of-time splits without post-transaction balance leakage.

---

## License

This project is licensed under the **MIT License**.
