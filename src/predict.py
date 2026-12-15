"""Load the exported pipeline and predict from raw patient measurements."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np
from joblib import load

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]


def predict_patient(measurements: dict, model_path: str | Path | None = None) -> dict:
    """Return the model's class and decision score; this is not medical advice.

    ``measurements`` must contain the eight named raw features. Unknown or missing
    fields are rejected. The returned margin is not a calibrated probability.
    """
    missing = set(FEATURES) - set(measurements)
    extra = set(measurements) - set(FEATURES)
    if missing or extra:
        raise ValueError(f"Invalid feature keys; missing={sorted(missing)}, extra={sorted(extra)}")
    row = pd.DataFrame([{name: measurements[name] for name in FEATURES}], columns=FEATURES)
    try:
        row = row.apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("Patient measurements must all be numeric.") from exc
    if row.isna().any().any() or not np.isfinite(row.to_numpy(dtype=float)).all():
        raise ValueError("Patient measurements must be finite and non-missing; use 0 only for an unavailable clinical reading.")
    model_file = Path(model_path) if model_path else Path(__file__).resolve().parents[1] / "models/diabetes_svm_pipeline.joblib"
    model = load(model_file)
    prediction = int(model.predict(row)[0])
    margin = float(model.decision_function(row)[0])
    return {"prediction": prediction, "label": "diabetes-positive class" if prediction else "diabetes-negative class",
            "decision_margin": margin}
