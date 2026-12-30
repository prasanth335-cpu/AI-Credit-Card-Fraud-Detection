"""Train, compare and save a fraud detection model.

Usage:
    python src/train.py                           # synthetic data
    python src/train.py --data data/creditcard.csv  # any numeric CSV with a 'Class' column
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generate_data import generate

ROOT = Path(__file__).resolve().parents[1]


def best_threshold(y, prob):
    """Probability cut-off that gives the highest F1 score."""
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.argmax(f1[:-1])])


def train(df, out_dir):
    X, y = df.drop(columns="Class"), df["Class"]
    # 60% train, 20% validation (model and threshold choice), 20% test (final score)
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=42),
    }
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        scores[name] = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])

    name = max(scores, key=scores.get)
    model = models[name]
    threshold = best_threshold(y_val, model.predict_proba(X_val)[:, 1])
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= threshold).astype(int)

    metrics = {
        "model": name,
        "validation_pr_auc": {k: round(v, 4) for k, v in scores.items()},
        "threshold": round(threshold, 4),
        "test_precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "test_recall": round(recall_score(y_test, pred), 4),
        "test_f1": round(f1_score(y_test, pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, prob), 4),
        "test_pr_auc": round(average_precision_score(y_test, prob), 4),
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "features": list(X.columns),
                 "example": X.median().round(2).to_dict()}, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                           display_labels=["Genuine", "Fraud"]).plot(cmap="Blues")
    plt.title(f"{name} (test set)")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close()
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="CSV file with a 'Class' column (1 = fraud)")
    args = parser.parse_args()
    data = pd.read_csv(args.data) if args.data else generate()
    print(json.dumps(train(data, ROOT / "models"), indent=2))
