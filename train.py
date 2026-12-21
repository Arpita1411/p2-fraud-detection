import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             classification_report, RocCurveDisplay)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

path = sys.argv[1] if len(sys.argv) > 1 else "paysim_sample.csv"
df = pd.read_csv(path)
print(df.shape)
print(df["isFraud"].value_counts(normalize=True))

df = df.sort_values("step").reset_index(drop=True)
# Per-account behaviour features (computed with groupby ops, fast on millions of rows)
g = df.groupby("nameOrig")
df["tx_count_so_far"] = g.cumcount() + 1
df["time_since_last"] = g["step"].diff().fillna(0)
df["rolling_tx_count"] = df["tx_count_so_far"].clip(upper=3)
risk_map = {"TRANSFER": 0.8, "CASH_OUT": 0.9, "PAYMENT": 0.1, "DEBIT": 0.2, "CASH_IN": 0.1}
df["type_risk"] = df["type"].map(risk_map)   # renamed: PaySim 'type' is a transaction type, not merchant category

FEATURES = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
            "newbalanceDest", "rolling_tx_count", "time_since_last", "type_risk"]
X, y = df[FEATURES], df["isFraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, y_train)   # train only

xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                    eval_metric="logloss", n_jobs=-1, random_state=42)
xgb.fit(X_res, y_res)

y_prob = xgb.predict_proba(X_test)[:, 1]
print("AUC-ROC:", round(roc_auc_score(y_test, y_prob), 4))
print("PR-AUC :", round(average_precision_score(y_test, y_prob), 4))  # better metric for rare fraud
print(classification_report(y_test, (y_prob > 0.5).astype(int)))

RocCurveDisplay.from_predictions(y_test, y_prob)
plt.title("XGBoost Fraud Detection - ROC Curve")
plt.savefig("roc_curve.png", dpi=150); plt.close()

sample = X_test.iloc[:500]
shap_vals = shap.TreeExplainer(xgb).shap_values(sample)
shap.summary_plot(shap_vals, sample, feature_names=FEATURES, show=False)
plt.tight_layout(); plt.savefig("shap_summary.png", dpi=150)
print("saved roc_curve.png, shap_summary.png")
