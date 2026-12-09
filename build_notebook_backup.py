from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import nbformat as nbf
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

root = Path(__file__).resolve().parent
results_dir = root / 'results'
results_dir.mkdir(parents=True, exist_ok=True)
notebooks_dir = root / 'notebooks'
notebooks_dir.mkdir(parents=True, exist_ok=True)

# ---- dataset detection ----
paths = [root / 'data' / 'Fraud.csv', root / 'data' / 'sample.csv']
path = next((p for p in paths if p.exists()), paths[0])
if not path.exists():
    raise FileNotFoundError(f'No dataset found at {paths[0]} or {paths[1]}')

is_sample_dataset = path.name == 'sample.csv'
df = pd.read_csv(path)
print(f'Loaded dataset: {path.name} ({len(df):,} rows)')
if is_sample_dataset:
    print(
        'WARNING: Running on the 5-row data/sample.csv smoke-test dataset. '
        'Place the full dataset at data/Fraud.csv for meaningful metrics.'
    )

# ---- data cleanup ----
df = df.drop(columns=['nameOrig', 'nameDest', 'isFlaggedFraud'], errors='ignore')

# ---- feature engineering ----
numeric_input_cols = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
for col in numeric_input_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df['errorBalanceOrg'] = df['newbalanceOrig'] + df['amount'] - df['oldbalanceOrg']
df['errorBalanceDest'] = df['oldbalanceDest'] + df['amount'] - df['newbalanceDest']
df['balanceChangeOrg'] = df['newbalanceOrig'] - df['oldbalanceOrg']
df['balanceChangeDest'] = df['newbalanceDest'] - df['oldbalanceDest']
df['amountToOldBalanceOrg'] = np.divide(
    df['amount'],
    df['oldbalanceOrg'].replace(0, np.nan),
    out=np.zeros(len(df), dtype=float),
    where=df['oldbalanceOrg'] != 0,
)
df['amountToOldBalanceDest'] = np.divide(
    df['amount'],
    df['oldbalanceDest'].replace(0, np.nan),
    out=np.zeros(len(df), dtype=float),
    where=df['oldbalanceDest'] != 0,
)
df['logAmount'] = np.log1p(df['amount'].clip(lower=0))

# ---- dataset summary ----
summary = {
    'transactions': int(len(df)),
    'fraud_transactions': int(df['isFraud'].sum()),
    'legitimate_transactions': int((1 - df['isFraud']).sum()),
    'fraud_rate_percent': round(float(df['isFraud'].mean() * 100), 4),
    'features': int(df.drop(columns=['isFraud']).shape[1]),
    'missing_values': {k: int(v) for k, v in df.isna().sum().to_dict().items()},
    'duplicate_rows': int(df.duplicated().sum()),
    'transaction_types': {str(k): int(v) for k, v in df['type'].value_counts().to_dict().items()},
}
print(json.dumps(summary, indent=2))

# ---- train/test split ----
X = df.drop(columns=['isFraud'])
y = df['isFraud'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

cat_cols = ['type'] if 'type' in X.columns else []
num_cols = [c for c in X.columns if c not in cat_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median'))]), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
    ],
    remainder='drop',
)

pos_count = int((y_train == 1).sum())
neg_count = int((y_train == 0).sum())
scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0

models = {
    'Logistic Regression': Pipeline([
        ('preprocessor', preprocessor),
        ('scaler', StandardScaler(with_mean=False)),
        ('model', LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42, solver='liblinear')),
    ]),
    'Random Forest': Pipeline([
        ('preprocessor', preprocessor),
        ('model', RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)),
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

# ---- random-split evaluation ----
rows = []
for name, pipe in models.items():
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

model_df = pd.DataFrame(rows).sort_values(['PR-AUC', 'F1', 'ROC-AUC'], ascending=False)
model_df.to_csv(results_dir / 'model_comparison.csv', index=False)
print(model_df.to_string(index=False))

best_name = model_df.iloc[0]['Model']
best_model = models[best_name]

# ---- confusion matrix and classification report ----
best_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
report_text = classification_report(
    y_test,
    best_pred,
    labels=[0, 1],
    target_names=['legitimate', 'fraud'],
    zero_division=0,
)
(results_dir / 'classification_report.txt').write_text(
    f'Dataset: {path.name} ({len(df)} rows)\nSelected Model: {best_name}\n\n{report_text}',
    encoding='utf-8',
)
print('Best model:', best_name)
print('Confusion matrix:\n', cm)
print(report_text)

# ---- threshold analysis ----
thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
prob_best = best_model.predict_proba(X_test)[:, 1]
threshold_rows = []
for t in thresholds:
    pred_t = (prob_best >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred_t, labels=[0, 1]).ravel()
    threshold_rows.append({
        'threshold': t,
        'precision': float(precision_score(y_test, pred_t, zero_division=0)),
        'recall': float(recall_score(y_test, pred_t, zero_division=0)),
        'f1': float(f1_score(y_test, pred_t, zero_division=0)),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp),
        'true_negatives': int(tn),
    })
threshold_df = pd.DataFrame(threshold_rows)
threshold_df.to_csv(results_dir / 'threshold_analysis.csv', index=False)

# ---- plots ----
class_counts = df['isFraud'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(['Legitimate', 'Fraud'], [class_counts.get(0, 0), class_counts.get(1, 0)], color=['steelblue', 'darkorange'])
ax.set_title('Class Distribution')
ax.set_xlabel('Class')
ax.set_ylabel('Transactions')
fig.tight_layout()
fig.savefig(results_dir / 'class_distribution.png', dpi=200)
plt.close(fig)

fraud_by_type = df.groupby('type')['isFraud'].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
fraud_by_type.plot(kind='bar', color='seagreen', ax=ax)
ax.set_title('Fraud Rate by Transaction Type')
ax.set_xlabel('Transaction Type')
ax.set_ylabel('Fraud Rate')
fig.tight_layout()
fig.savefig(results_dir / 'fraud_by_type.png', dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
for label, group in df.groupby('isFraud'):
    sns.histplot(group['amount'], bins=25, alpha=0.6, label='Fraud' if label == 1 else 'Legitimate', ax=ax)
ax.set_title('Transaction Amount Distribution by Class')
ax.set_xlabel('Amount')
ax.set_ylabel('Count')
ax.legend()
fig.tight_layout()
fig.savefig(results_dir / 'amount_distribution.png', dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
for name, pipe in models.items():
    probs = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.7)
ax.set_title('ROC Curve Comparison')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(loc='lower right')
fig.tight_layout()
fig.savefig(results_dir / 'roc_curve.png', dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))
for name, pipe in models.items():
    probs = pipe.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    ax.plot(recall, precision, label=f'{name} (AP={ap:.4f})')
ax.set_title('Precision-Recall Curve Comparison')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.legend(loc='lower left')
fig.tight_layout()
fig.savefig(results_dir / 'precision_recall_curve.png', dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Legitimate', 'Fraud'],
    yticklabels=['Legitimate', 'Fraud'],
    ax=ax,
)
ax.set_xlabel('Predicted label')
ax.set_ylabel('True label')
ax.set_title(f'Confusion Matrix - {best_name}')
fig.tight_layout()
fig.savefig(results_dir / 'confusion_matrix.png', dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(threshold_df['threshold'], threshold_df['precision'], marker='o', label='Precision')
ax.plot(threshold_df['threshold'], threshold_df['recall'], marker='s', label='Recall')
ax.plot(threshold_df['threshold'], threshold_df['f1'], marker='^', label='F1')
ax.set_title(f'Threshold Analysis ({best_name})')
ax.set_xlabel('Decision Threshold')
ax.set_ylabel('Score')
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(results_dir / 'threshold_analysis.png', dpi=200)
plt.close(fig)

# Feature importance from the best model (uses coef_ magnitude for linear models)
best_estimator = best_model.named_steps['model']
feature_names = best_model.named_steps['preprocessor'].get_feature_names_out()
if hasattr(best_estimator, 'feature_importances_'):
    importances = best_estimator.feature_importances_
    fi_xlabel = 'Importance'
else:
    importances = np.abs(best_estimator.coef_[0])
    fi_xlabel = '|Coefficient| (standardized)'

fi_df = (
    pd.DataFrame({'feature': feature_names, 'importance': importances})
    .sort_values('importance', ascending=False)
    .head(10)
)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(fi_df['feature'][::-1], fi_df['importance'][::-1], color='teal')
ax.set_title(f'Top 10 Features ({best_name})')
ax.set_xlabel(fi_xlabel)
ax.set_ylabel('Feature')
fig.tight_layout()
fig.savefig(results_dir / 'feature_importance.png', dpi=200)
plt.close(fig)

# ---- time-based validation ----
if 'step' in df.columns:
    df_sorted = df.sort_values('step').reset_index(drop=True)
    median_step = df_sorted['step'].median()
    train_mask = df_sorted['step'] <= median_step
    test_mask = ~train_mask
    X_time_train = df_sorted.loc[train_mask, X.columns]
    y_time_train = df_sorted.loc[train_mask, 'isFraud'].astype(int)
    X_time_test = df_sorted.loc[test_mask, X.columns]
    y_time_test = df_sorted.loc[test_mask, 'isFraud'].astype(int)

    if (
        len(np.unique(y_time_train)) > 1
        and len(np.unique(y_time_test)) > 1
        and len(X_time_train) > 0
        and len(X_time_test) > 0
    ):
        time_model = Pipeline([
            ('preprocessor', preprocessor),
            ('model', RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)),
        ])
        time_model.fit(X_time_train, y_time_train)
        prob_t = time_model.predict_proba(X_time_test)[:, 1]
        pred_t = time_model.predict(X_time_test)
        time_metrics = {
            'model': 'Random Forest',
            'precision': float(precision_score(y_time_test, pred_t, zero_division=0)),
            'recall': float(recall_score(y_time_test, pred_t, zero_division=0)),
            'f1': float(f1_score(y_time_test, pred_t, zero_division=0)),
            'roc_auc': float(roc_auc_score(y_time_test, prob_t)),
            'pr_auc': float(average_precision_score(y_time_test, prob_t)),
            'train_size': int(len(X_time_train)),
            'test_size': int(len(X_time_test)),
            'tp': int(((pred_t == 1) & (y_time_test == 1)).sum()),
            'tn': int(((pred_t == 0) & (y_time_test == 0)).sum()),
            'fp': int(((pred_t == 1) & (y_time_test == 0)).sum()),
            'fn': int(((pred_t == 0) & (y_time_test == 1)).sum()),
        }
    else:
        time_metrics = {
            'precision': None,
            'recall': None,
            'f1': None,
            'roc_auc': None,
            'pr_auc': None,
            'train_size': int(len(X_time_train)),
            'test_size': int(len(X_time_test)),
            'note': (
                'The sample dataset contains too few temporal steps or class diversity '
                'for a stable time-based validation.'
            ),
        }
else:
    time_metrics = {'note': 'Dataset does not contain a step column for temporal validation.'}

# ---- metrics JSON ----
metrics = {
    'dataset': {
        'transactions': int(len(df)),
        'fraud_transactions': int(df['isFraud'].sum()),
        'legitimate_transactions': int((1 - df['isFraud']).sum()),
        'fraud_rate_percent': round(float(df['isFraud'].mean() * 100), 4),
        'features': int(X.shape[1]),
        'source_file': path.name,
        'is_sample_dataset': is_sample_dataset,
    },
    'models': {row['Model'].lower().replace(' ', '_'): row for row in rows},
    'selected_model': best_name,
    'threshold_analysis': threshold_df.to_dict(orient='records'),
    'time_based_validation': time_metrics,
}
(results_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')


# ---- structured notebook generation ----
def build_notebook() -> nbf.NotebookNode:
    """Create a modular, section-by-section Jupyter notebook for fraud detection."""
    cells = [
        nbf.v4.new_markdown_cell(
            "# Fraud Detection Using Machine Learning\n\n"
            "End-to-end fraud detection workflow covering exploratory data analysis, "
            "domain feature engineering, class-imbalance modeling, threshold tuning, "
            "and temporal validation.\n\n"
            "> **Note:** Place the full dataset at `data/Fraud.csv` for full-scale training "
            "(~6.36M transactions). Without it, the notebook falls back to `data/sample.csv` "
            "(5 rows) strictly as a smoke test."
        ),
        nbf.v4.new_markdown_cell("## 1. Setup & Imports"),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.ensemble import RandomForestClassifier\n"
            "from sklearn.metrics import (\n"
            "    precision_score, recall_score, f1_score, roc_auc_score,\n"
            "    average_precision_score, confusion_matrix, classification_report,\n"
            "    roc_curve, precision_recall_curve,\n"
            ")\n"
            "from sklearn.compose import ColumnTransformer\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.impute import SimpleImputer\n"
            "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n"
            "from xgboost import XGBClassifier\n\n"
            "sns.set_theme(style='whitegrid')\n"
            "cwd = Path.cwd().resolve()\n"
            "root = cwd if (cwd / 'data').exists() else cwd.parent\n"
            "results_dir = root / 'results'\n"
            "results_dir.mkdir(parents=True, exist_ok=True)\n"
            "print('Project root:', root)"
        ),
        nbf.v4.new_markdown_cell("## 2. Data Loading & Quality Checks"),
        nbf.v4.new_code_cell(
            "data_path = next((p for p in [root / 'data' / 'Fraud.csv', root / 'data' / 'sample.csv'] if p.exists()), None)\n"
            "if data_path is None:\n"
            "    raise FileNotFoundError('Expected data/Fraud.csv or data/sample.csv')\n\n"
            "is_sample = data_path.name == 'sample.csv'\n"
            "df = pd.read_csv(data_path)\n"
            "print(f'Loaded {data_path.name} with shape {df.shape}')\n"
            "if is_sample:\n"
            "    print('WARNING: Using 5-row sample.csv smoke test. Add data/Fraud.csv for real evaluation.')\n\n"
            "print('\\nMissing values:\\n', df.isna().sum())\n"
            "print('\\nDuplicate rows:', int(df.duplicated().sum()))\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell("## 3. Exploratory Data Analysis (Class Imbalance & Transaction Types)"),
        nbf.v4.new_code_cell(
            "print('Class counts:\\n', df['isFraud'].value_counts())\n"
            "print(f'Fraud rate: {df[\"isFraud\"].mean() * 100:.4f}%')\n"
            "print('\\nTransaction types:\\n', df['type'].value_counts())\n\n"
            "fig, axes = plt.subplots(1, 3, figsize=(16, 4))\n\n"
            "class_counts = df['isFraud'].value_counts().sort_index()\n"
            "axes[0].bar(['Legitimate', 'Fraud'], [class_counts.get(0, 0), class_counts.get(1, 0)], color=['steelblue', 'darkorange'])\n"
            "axes[0].set_title('Class Distribution')\n"
            "axes[0].set_ylabel('Transactions')\n\n"
            "df.groupby('type')['isFraud'].mean().sort_values(ascending=False).plot(kind='bar', color='seagreen', ax=axes[1])\n"
            "axes[1].set_title('Fraud Rate by Transaction Type')\n"
            "axes[1].set_ylabel('Fraud Rate')\n\n"
            "for label, grp in df.groupby('isFraud'):\n"
            "    sns.histplot(grp['amount'], bins=25, alpha=0.6, label='Fraud' if label == 1 else 'Legitimate', ax=axes[2])\n"
            "axes[2].set_title('Amount Distribution by Class')\n"
            "axes[2].legend()\n\n"
            "fig.tight_layout()\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Data Cleaning & Domain Feature Engineering\n\n"
            "We drop high-cardinality account IDs (`nameOrig`, `nameDest`) and the rule-based audit column "
            "`isFlaggedFraud`, then engineer balance-mismatch and amount-ratio features."
        ),
        nbf.v4.new_code_cell(
            "df = df.drop(columns=['nameOrig', 'nameDest', 'isFlaggedFraud'], errors='ignore')\n\n"
            "for col in ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']:\n"
            "    df[col] = pd.to_numeric(df[col], errors='coerce')\n\n"
            "df['errorBalanceOrg'] = df['newbalanceOrig'] + df['amount'] - df['oldbalanceOrg']\n"
            "df['errorBalanceDest'] = df['oldbalanceDest'] + df['amount'] - df['newbalanceDest']\n"
            "df['balanceChangeOrg'] = df['newbalanceOrig'] - df['oldbalanceOrg']\n"
            "df['balanceChangeDest'] = df['newbalanceDest'] - df['oldbalanceDest']\n"
            "df['amountToOldBalanceOrg'] = np.divide(\n"
            "    df['amount'], df['oldbalanceOrg'].replace(0, np.nan),\n"
            "    out=np.zeros(len(df), dtype=float), where=df['oldbalanceOrg'] != 0,\n"
            ")\n"
            "df['amountToOldBalanceDest'] = np.divide(\n"
            "    df['amount'], df['oldbalanceDest'].replace(0, np.nan),\n"
            "    out=np.zeros(len(df), dtype=float), where=df['oldbalanceDest'] != 0,\n"
            ")\n"
            "df['logAmount'] = np.log1p(df['amount'].clip(lower=0))\n"
            "print('Engineered feature count:', df.shape[1] - 1)\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Train-Test Split & Preprocessing Pipelines\n\n"
            "We split before fitting any preprocessing transformers to prevent data leakage. "
            "Numeric features are median-imputed (and standardized for Logistic Regression), while `type` is one-hot encoded."
        ),
        nbf.v4.new_code_cell(
            "X = df.drop(columns=['isFraud'])\n"
            "y = df['isFraud'].astype(int)\n\n"
            "X_train, X_test, y_train, y_test = train_test_split(\n"
            "    X, y, test_size=0.3, random_state=42, stratify=y\n"
            ")\n\n"
            "cat_cols = ['type'] if 'type' in X.columns else []\n"
            "num_cols = [c for c in X.columns if c not in cat_cols]\n\n"
            "preprocessor = ColumnTransformer(\n"
            "    transformers=[\n"
            "        ('num', Pipeline([('imputer', SimpleImputer(strategy='median'))]), num_cols),\n"
            "        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),\n"
            "    ],\n"
            "    remainder='drop',\n"
            ")\n\n"
            "pos_count = int((y_train == 1).sum())\n"
            "neg_count = int((y_train == 0).sum())\n"
            "scale_pos_weight = (neg_count / pos_count) if pos_count > 0 else 1.0\n\n"
            "models = {\n"
            "    'Logistic Regression': Pipeline([\n"
            "        ('preprocessor', preprocessor),\n"
            "        ('scaler', StandardScaler(with_mean=False)),\n"
            "        ('model', LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42, solver='liblinear')),\n"
            "    ]),\n"
            "    'Random Forest': Pipeline([\n"
            "        ('preprocessor', preprocessor),\n"
            "        ('model', RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)),\n"
            "    ]),\n"
            "    'XGBoost': Pipeline([\n"
            "        ('preprocessor', preprocessor),\n"
            "        ('model', XGBClassifier(\n"
            "            n_estimators=200, max_depth=4, learning_rate=0.1,\n"
            "            subsample=0.9, colsample_bytree=0.9,\n"
            "            objective='binary:logistic', eval_metric='logloss',\n"
            "            scale_pos_weight=scale_pos_weight, random_state=42, n_jobs=-1,\n"
            "        )),\n"
            "    ]),\n"
            "}\n"
            "print(f'Train size: {len(X_train):,} | Test size: {len(X_test):,}')"
        ),
        nbf.v4.new_markdown_cell("## 6. Model Training & Comparison"),
        nbf.v4.new_code_cell(
            "rows = []\n"
            "for name, pipe in models.items():\n"
            "    pipe.fit(X_train, y_train)\n"
            "    prob = pipe.predict_proba(X_test)[:, 1]\n"
            "    pred = pipe.predict(X_test)\n"
            "    rows.append({\n"
            "        'Model': name,\n"
            "        'Precision': precision_score(y_test, pred, zero_division=0),\n"
            "        'Recall': recall_score(y_test, pred, zero_division=0),\n"
            "        'F1': f1_score(y_test, pred, zero_division=0),\n"
            "        'ROC-AUC': roc_auc_score(y_test, prob),\n"
            "        'PR-AUC': average_precision_score(y_test, prob),\n"
            "        'TP': int(((pred == 1) & (y_test == 1)).sum()),\n"
            "        'TN': int(((pred == 0) & (y_test == 0)).sum()),\n"
            "        'FP': int(((pred == 1) & (y_test == 0)).sum()),\n"
            "        'FN': int(((pred == 0) & (y_test == 1)).sum()),\n"
            "    })\n\n"
            "results_df = pd.DataFrame(rows).sort_values(['PR-AUC', 'F1', 'ROC-AUC'], ascending=False)\n"
            "best_name = results_df.iloc[0]['Model']\n"
            "best_model = models[best_name]\n"
            "print('Selected best model:', best_name)\n"
            "results_df"
        ),
        nbf.v4.new_markdown_cell("## 7. ROC, Precision-Recall & Confusion Matrix"),
        nbf.v4.new_code_cell(
            "best_prob = best_model.predict_proba(X_test)[:, 1]\n"
            "best_pred = best_model.predict(X_test)\n"
            "cm = confusion_matrix(y_test, best_pred, labels=[0, 1])\n"
            "print(classification_report(y_test, best_pred, labels=[0, 1], target_names=['legitimate', 'fraud'], zero_division=0))\n\n"
            "fig, axes = plt.subplots(1, 3, figsize=(18, 5))\n\n"
            "for name, pipe in models.items():\n"
            "    probs = pipe.predict_proba(X_test)[:, 1]\n"
            "    fpr, tpr, _ = roc_curve(y_test, probs)\n"
            "    axes[0].plot(fpr, tpr, label=f'{name} (AUC={roc_auc_score(y_test, probs):.4f})')\n"
            "axes[0].plot([0, 1], [0, 1], 'k--', lw=1)\n"
            "axes[0].set_title('ROC Curve')\n"
            "axes[0].set_xlabel('False Positive Rate')\n"
            "axes[0].set_ylabel('True Positive Rate')\n"
            "axes[0].legend(loc='lower right')\n\n"
            "for name, pipe in models.items():\n"
            "    probs = pipe.predict_proba(X_test)[:, 1]\n"
            "    p, r, _ = precision_recall_curve(y_test, probs)\n"
            "    axes[1].plot(r, p, label=f'{name} (AP={average_precision_score(y_test, probs):.4f})')\n"
            "axes[1].set_title('Precision-Recall Curve')\n"
            "axes[1].set_xlabel('Recall')\n"
            "axes[1].set_ylabel('Precision')\n"
            "axes[1].legend(loc='lower left')\n\n"
            "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Legitimate', 'Fraud'], yticklabels=['Legitimate', 'Fraud'], ax=axes[2])\n"
            "axes[2].set_title(f'Confusion Matrix ({best_name})')\n"
            "axes[2].set_xlabel('Predicted')\n"
            "axes[2].set_ylabel('Actual')\n\n"
            "fig.tight_layout()\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell("## 8. Threshold Optimization"),
        nbf.v4.new_code_cell(
            "thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]\n"
            "threshold_rows = []\n"
            "for t in thresholds:\n"
            "    pred_t = (best_prob >= t).astype(int)\n"
            "    tn, fp, fn, tp = confusion_matrix(y_test, pred_t, labels=[0, 1]).ravel()\n"
            "    threshold_rows.append({\n"
            "        'threshold': t,\n"
            "        'precision': precision_score(y_test, pred_t, zero_division=0),\n"
            "        'recall': recall_score(y_test, pred_t, zero_division=0),\n"
            "        'f1': f1_score(y_test, pred_t, zero_division=0),\n"
            "        'false_positives': int(fp),\n"
            "        'false_negatives': int(fn),\n"
            "    })\n\n"
            "threshold_df = pd.DataFrame(threshold_rows)\n"
            "fig, ax = plt.subplots(figsize=(8, 4))\n"
            "ax.plot(threshold_df['threshold'], threshold_df['precision'], marker='o', label='Precision')\n"
            "ax.plot(threshold_df['threshold'], threshold_df['recall'], marker='s', label='Recall')\n"
            "ax.plot(threshold_df['threshold'], threshold_df['f1'], marker='^', label='F1')\n"
            "ax.set_title(f'Threshold Analysis ({best_name})')\n"
            "ax.set_xlabel('Decision Threshold')\n"
            "ax.set_ylabel('Score')\n"
            "ax.legend()\n"
            "fig.tight_layout()\n"
            "plt.show()\n"
            "threshold_df"
        ),
        nbf.v4.new_markdown_cell("## 9. Feature Importance & Temporal (`step`) Validation"),
        nbf.v4.new_code_cell(
            "best_est = best_model.named_steps['model']\n"
            "feat_names = best_model.named_steps['preprocessor'].get_feature_names_out()\n"
            "importances = best_est.feature_importances_ if hasattr(best_est, 'feature_importances_') else np.abs(best_est.coef_[0])\n"
            "fi_df = pd.DataFrame({'feature': feat_names, 'importance': importances}).sort_values('importance', ascending=False).head(10)\n\n"
            "fig, ax = plt.subplots(figsize=(8, 4))\n"
            "ax.barh(fi_df['feature'][::-1], fi_df['importance'][::-1], color='teal')\n"
            "ax.set_title(f'Top 10 Features ({best_name})')\n"
            "ax.set_xlabel('Importance / |Coefficient|')\n"
            "fig.tight_layout()\n"
            "plt.show()\n\n"
            "if 'step' in df.columns:\n"
            "    df_sorted = df.sort_values('step').reset_index(drop=True)\n"
            "    median_step = df_sorted['step'].median()\n"
            "    train_mask = df_sorted['step'] <= median_step\n"
            "    X_t_train, y_t_train = df_sorted.loc[train_mask, X.columns], df_sorted.loc[train_mask, 'isFraud'].astype(int)\n"
            "    X_t_test, y_t_test = df_sorted.loc[~train_mask, X.columns], df_sorted.loc[~train_mask, 'isFraud'].astype(int)\n"
            "    if y_t_train.nunique() > 1 and y_t_test.nunique() > 1:\n"
            "        t_model = Pipeline([('preprocessor', preprocessor), ('model', RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1))])\n"
            "        t_model.fit(X_t_train, y_t_train)\n"
            "        t_prob = t_model.predict_proba(X_t_test)[:, 1]\n"
            "        t_pred = t_model.predict(X_t_test)\n"
            "        print('Time-based ROC-AUC:', roc_auc_score(y_t_test, t_prob), 'PR-AUC:', average_precision_score(y_t_test, t_prob))\n"
            "    else:\n"
            "        print('Skipping time-based validation: insufficient temporal/class coverage in current dataset.')"
        ),
        nbf.v4.new_markdown_cell(
            "## 10. Business Insights, Limitations & Conclusion\n\n"
            "### Key Findings\n"
            "- Fraud is concentrated in `TRANSFER` and `CASH_OUT` transactions.\n"
            "- Balance mismatch features (`errorBalanceOrg`, `errorBalanceDest`) and large transaction amounts are primary fraud signals.\n"
            "- Threshold tuning allows tuning the false-positive vs. missed-fraud tradeoff to match operational review capacity.\n\n"
            "### Limitations\n"
            "- Post-transaction balance fields (`newbalanceOrig`, `newbalanceDest`) must be available at scoring time for these engineered features to apply in production.\n"
            "- Running without `data/Fraud.csv` falls back to the 5-row `data/sample.csv` smoke test, whose metrics are not statistically meaningful."
        ),
    ]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata['kernelspec'] = {
        'display_name': 'Python 3',
        'language': 'python',
        'name': 'python3',
    }
    return nb


notebook_path = notebooks_dir / 'fraud_detection_analysis.ipynb'
with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(build_notebook(), f)
print(f'Notebook saved at {notebook_path}')
