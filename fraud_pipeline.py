from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

NUMERIC_INPUT_COLS = [
    'amount',
    'oldbalanceOrg',
    'newbalanceOrig',
    'oldbalanceDest',
    'newbalanceDest',
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw transaction columns and add balance-mismatch and ratio features."""
    cleaned = df.drop(columns=['nameOrig', 'nameDest', 'isFlaggedFraud'], errors='ignore').copy()
    for col in NUMERIC_INPUT_COLS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce')

    cleaned['errorBalanceOrg'] = cleaned['newbalanceOrig'] + cleaned['amount'] - cleaned['oldbalanceOrg']
    cleaned['errorBalanceDest'] = cleaned['oldbalanceDest'] + cleaned['amount'] - cleaned['newbalanceDest']
    cleaned['balanceChangeOrg'] = cleaned['newbalanceOrig'] - cleaned['oldbalanceOrg']
    cleaned['balanceChangeDest'] = cleaned['newbalanceDest'] - cleaned['oldbalanceDest']
    cleaned['amountToOldBalanceOrg'] = np.divide(
        cleaned['amount'],
        cleaned['oldbalanceOrg'].replace(0, np.nan),
        out=np.zeros(len(cleaned), dtype=float),
        where=cleaned['oldbalanceOrg'] != 0,
    )
    cleaned['amountToOldBalanceDest'] = np.divide(
        cleaned['amount'],
        cleaned['oldbalanceDest'].replace(0, np.nan),
        out=np.zeros(len(cleaned), dtype=float),
        where=cleaned['oldbalanceDest'] != 0,
    )
    cleaned['logAmount'] = np.log1p(cleaned['amount'].clip(lower=0))
    return cleaned


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build preprocessing transformer for numeric and transaction-type columns."""
    cat_cols = ['type'] if 'type' in X.columns else []
    num_cols = [c for c in X.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median'))]), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ],
        remainder='drop',
    )


def build_models(X: pd.DataFrame, y_train: pd.Series) -> dict[str, Pipeline]:
    """Build candidate classification pipelines configured for class imbalance."""
    preprocessor = build_preprocessor(X)
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

    return {
        'Logistic Regression': Pipeline([
            ('preprocessor', preprocessor),
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)),
        ]),
        'Random Forest': Pipeline([
            ('preprocessor', preprocessor),
            ('model', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1)),
        ]),
        'XGBoost': Pipeline([
            ('preprocessor', preprocessor),
            ('model', XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.9,
                colsample_bytree=0.9,
                objective='binary:logistic',
                eval_metric='logloss',
                scale_pos_weight=scale_pos_weight,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
    }


def evaluate_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, str, Pipeline]:
    """Fit all candidate models, rank by PR-AUC/F1/ROC-AUC, and return comparison results."""
    rows = []
    for name, pipe in models.items():
        print(f'Training {name}...', flush=True)
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = pipe.predict(X_test)
        rows.append({
            'Model': name,
            'Precision': float(precision_score(y_test, pred, zero_division=0)),
            'Recall': float(recall_score(y_test, pred, zero_division=0)),
            'F1': float(f1_score(y_test, pred, zero_division=0)),
            'ROC-AUC': float(roc_auc_score(y_test, prob)),
            'PR-AUC': float(average_precision_score(y_test, prob)),
            'TP': int(((pred == 1) & (y_test == 1)).sum()),
            'TN': int(((pred == 0) & (y_test == 0)).sum()),
            'FP': int(((pred == 1) & (y_test == 0)).sum()),
            'FN': int(((pred == 0) & (y_test == 1)).sum()),
        })

    model_df = pd.DataFrame(rows).sort_values(['PR-AUC', 'F1', 'ROC-AUC'], ascending=False).reset_index(drop=True)
    best_name = str(model_df.iloc[0]['Model'])
    return model_df, best_name, models[best_name]


def save_model(model: Pipeline, output_path: Path) -> Path:
    """Persist a fitted scikit-learn pipeline with joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def load_model(model_path: Path) -> Pipeline:
    """Load a persisted scikit-learn pipeline from disk."""
    return joblib.load(model_path)
