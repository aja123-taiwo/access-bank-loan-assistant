# Train, Save, Baseline Comaprison & Error Analysis

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import(
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import feature_cols, target_col, audit_and_clean_loans

def train_and_evaluate(
    csv_path: str = r"C:\Users\USER\Desktop\access_bank_loans.csv",
    model_path: str = "access_bank_risk_classifier.pkl"

) -> dict:
    df, _ = audit_and_clean_loans(csv_path)
    X = df[feature_cols]
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    dummy = DummyClassifier(strategy="most_frequent", random_state=42).fit(X_train, y_train)
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
    ]).fit(X_train, y_train)
    rf_pipe = Pipeline([
        ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)),
    ]).fit(X_train, y_train)
    
    joblib.dump(lr_pipeline, model_path)
    
    y_prob_lr = lr_pipeline.predict_proba(X_test)[:, 1]
    y_pred_lr = lr_pipeline.predict(X_test)
    
    errors = X_test.copy()
    errors["actual"] = y_test
    errors["predicted"] = y_pred_lr
    errors["prob"] = y_prob_lr
    
    false_negatives = errors[(errors["actual"] == 1) & (errors["predicted"] ==0)]
    false_positives = errors[(errors["actual"] == 0) & (errors["predicted"] == 1)].sort_values(
        "prob", ascending=False
    )
    
    return {
        "dummy_report": classification_report(
            y_test, dummy.predict(X_test), zero_division=0
        ),
        "lr_roc_auc": roc_auc_score(y_test, y_prob_lr),
        "lr_pr_auc": average_precision_score(y_test, y_prob_lr),
        "lr_confusion_matrix": confusion_matrix(y_test, y_pred_lr).tolist(),
        "lr_report": classification_report(y_test, y_pred_lr, zero_division=0),
        "rf_roc_auc": roc_auc_score(y_test, rf_pipe.predict_proba(X_test)[:, 1]),
        "false_negatives": int(len(false_negatives)),
        "false_positives_top5": false_positives.head(5),
        "saved_model_path": model_path,
    }


if __name__ == "__main__":
    results = train_and_evaluate()
    print(f"Saved model: {results['saved_model_path']}")
    print(f"LR ROC AUC:  {results['lr_roc_auc']:.4f}")
    print(f"LR PR AUC:   {results['lr_pr_auc']:.4f}")
    print(f"RF ROC AUC:  {results['rf_roc_auc']:.4f}")
    print(f"False negatives: {results['false_negatives']}")
    print("LR Confusion Matrix:\n", results["lr_confusion_matrix"])
    print("Dummy Report:\n", results["dummy_report"])
    print("LR Report:\n", results["lr_report"])
