"""Train and persist a leakage-safe, tuned linear SVM pipeline."""

from __future__ import annotations

import json
from urllib.request import urlopen
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .preprocessing import ClinicalZeroToNaN


FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"


def build_pipeline() -> Pipeline:
    """Create a pipeline that learns imputation and scaling only from training folds."""
    return Pipeline([
        ("invalid_zero_to_missing", ClinicalZeroToNaN()),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="linear")),
    ])


def train(data_path: str | Path, model_path: str | Path, results_dir: str | Path,
          random_state: int = 42) -> dict:
    data_path = Path(data_path)
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=30) as response:
            data_path.write_bytes(response.read())
        print(f"Downloaded the PIMA source dataset to {data_path}")
    # The original PIMA CSV is headerless; assign names without altering its raw file.
    data = pd.read_csv(data_path, header=None, names=FEATURES + [TARGET])
    X, y = data[FEATURES], data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    search = GridSearchCV(
        build_pipeline(),
        {"svc__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1", cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state),
        # A single worker keeps this small search reliable across Windows/Jupyter.
        n_jobs=1, refit=True,
    )
    search.fit(X_train, y_train)
    model_path, results_dir = Path(model_path), Path(results_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    dump(search.best_estimator_, model_path)
    details = {
        "random_state": random_state,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_class_counts": y_train.value_counts().sort_index().to_dict(),
        "test_class_counts": y_test.value_counts().sort_index().to_dict(),
        "best_params": search.best_params_,
        "best_cv_f1": float(search.best_score_),
        "train_accuracy": float(accuracy_score(y_train, search.predict(X_train))),
        "test_accuracy": float(accuracy_score(y_test, search.predict(X_test))),
    }
    (results_dir / "training_summary.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    # Save the fixed holdout split for evaluation so every stage reports the same test set.
    pd.concat([X_test, y_test.rename(TARGET)], axis=1).to_csv(results_dir / "test_split.csv", index=False)
    pd.concat([X_train, y_train.rename(TARGET)], axis=1).to_csv(results_dir / "train_split.csv", index=False)
    return details


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    print(json.dumps(train(project / "data/raw/pima-indians-diabetes.csv",
                           project / "models/diabetes_svm_pipeline.joblib",
                           project / "results"), indent=2))
