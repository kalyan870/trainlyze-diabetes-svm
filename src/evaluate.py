"""Evaluate the saved model on the held-out test set and save metrics/plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from joblib import load
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, classification_report,
                             precision_recall_curve, average_precision_score)

try:
    from .train import FEATURES, TARGET
except ImportError:
    from train import FEATURES, TARGET


def evaluate(model_path: str | Path, test_path: str | Path, results_dir: str | Path) -> dict:
    model, test = load(model_path), pd.read_csv(test_path)
    X, y = test[FEATURES], test[TARGET].astype(int)
    predicted = model.predict(X)
    decision_scores = model.decision_function(X)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "f1_score": float(f1_score(y, predicted, zero_division=0)),
        "confusion_matrix_labels_0_1": matrix.tolist(),
        "classification_report": classification_report(y, predicted, output_dict=True, zero_division=0),
        "average_precision": float(average_precision_score(y, decision_scores)),
    }
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Predicted 0", "Predicted 1"],
                yticklabels=["Actual 0", "Actual 1"], ax=ax)
    ax.set_title("Diabetes SVM — Held-out Test Confusion Matrix")
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground truth")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    report = metrics["classification_report"]
    report_frame = pd.DataFrame({label: report[label] for label in ("0", "1")}).T
    report_frame = report_frame[["precision", "recall", "f1-score"]]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.heatmap(report_frame, annot=True, fmt=".2f", vmin=0, vmax=1,
                cmap="YlGnBu", cbar_kws={"label": "Score"}, ax=ax)
    ax.set_title("Classification Report: Held-out Test Set")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Outcome class")
    fig.tight_layout()
    fig.savefig(results_dir / "classification_report.png", dpi=160)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y, decision_scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"Linear SVM (AP={metrics['average_precision']:.3f})")
    ax.axhline(float(y.mean()), color="gray", linestyle="--", label="Positive prevalence")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
           title="Precision-Recall Curve: Held-out Test Set")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    print(json.dumps(evaluate(project / "models/diabetes_svm_pipeline.joblib",
                              project / "results/test_split.csv", project / "results"), indent=2))
