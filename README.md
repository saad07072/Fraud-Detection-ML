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

- **Full 6.36M-row dataset run (recorded in git history):**
  - **Random Forest:** ROC-AUC `0.9982` (`2,455` TP, `9` FN, `0` FP on 1,908,786 test rows)
  - **Logistic Regression (unscaled baseline):** ROC-AUC `0.9852`, Recall `0.92`, Precision `0.03`
- **Key Fraud Signals:** `errorBalanceOrg`, `newbalanceOrig`, `oldbalanceOrg`, `amount`, and transaction types `TRANSFER` & `CASH_OUT`.
- **Current `results/` directory:** Reflects the 5-row `data/sample.csv` smoke test until `data/Fraud.csv` is added locally and re-run.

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
