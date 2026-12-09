from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_pipeline import (
    build_models,
    engineer_features,
    evaluate_models,
    load_model,
    save_model,
)


def test_engineer_features_on_sample():
    sample_path = Path(__file__).resolve().parents[1] / 'data' / 'sample.csv'
    raw = pd.read_csv(sample_path)
    raw['nameOrig'] = ['C1', 'C2', 'C3', 'C4', 'C5']
    raw['nameDest'] = ['M1', 'M2', 'M3', 'M4', 'M5']

    processed = engineer_features(raw)

    assert 'nameOrig' not in processed.columns
    assert 'nameDest' not in processed.columns
    assert 'isFlaggedFraud' not in processed.columns
    for col in (
        'errorBalanceOrg',
        'errorBalanceDest',
        'balanceChangeOrg',
        'balanceChangeDest',
        'amountToOldBalanceOrg',
        'amountToOldBalanceDest',
        'logAmount',
    ):
        assert col in processed.columns
    assert not processed.isna().any().any()
    assert np.isfinite(processed.select_dtypes(include=[np.number]).to_numpy()).all()


def test_train_evaluate_and_save_load_roundtrip(tmp_path):
    sample_path = Path(__file__).resolve().parents[1] / 'data' / 'sample.csv'
    df = engineer_features(pd.read_csv(sample_path))
    X = df.drop(columns=['isFraud'])
    y = df['isFraud'].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    models = build_models(X, y_train)
    results_df, best_name, best_model = evaluate_models(models, X_train, X_test, y_train, y_test)

    assert set(results_df['Model']) == {'Logistic Regression', 'Random Forest', 'XGBoost'}
    assert best_name in models
    assert {'Precision', 'Recall', 'F1', 'ROC-AUC', 'PR-AUC'}.issubset(results_df.columns)

    artifact = save_model(best_model, tmp_path / 'fraud_model.joblib')
    loaded = load_model(artifact)
    np.testing.assert_allclose(
        best_model.predict_proba(X_test)[:, 1],
        loaded.predict_proba(X_test)[:, 1],
    )
