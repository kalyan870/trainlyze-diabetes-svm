"""Input validation and artifact-loading checks for the public prediction API."""

import unittest
from pathlib import Path

from src.predict import FEATURES, predict_patient


PROJECT = Path(__file__).resolve().parents[1]
VALID_PATIENT = {
    "Pregnancies": 2,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 25,
    "Insulin": 80,
    "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.45,
    "Age": 35,
}


class PredictPatientTests(unittest.TestCase):
    def test_valid_eight_feature_input_and_saved_pipeline(self):
        result = predict_patient(VALID_PATIENT)
        self.assertIn(result["prediction"], (0, 1))
        self.assertIn("decision_margin", result)
        self.assertTrue((PROJECT / "models/diabetes_svm_pipeline.joblib").is_file())

    def test_missing_feature_is_rejected(self):
        patient = dict(VALID_PATIENT)
        patient.pop(FEATURES[0])
        with self.assertRaisesRegex(ValueError, "missing"):
            predict_patient(patient)

    def test_extra_feature_is_rejected(self):
        patient = {**VALID_PATIENT, "unexpected": 1}
        with self.assertRaisesRegex(ValueError, "extra"):
            predict_patient(patient)

    def test_non_numeric_feature_is_rejected(self):
        patient = {**VALID_PATIENT, "Glucose": "unknown"}
        with self.assertRaisesRegex(ValueError, "numeric"):
            predict_patient(patient)

    def test_missing_value_is_rejected(self):
        patient = {**VALID_PATIENT, "BMI": None}
        with self.assertRaisesRegex(ValueError, "finite and non-missing"):
            predict_patient(patient)

    def test_infinite_value_is_rejected(self):
        patient = {**VALID_PATIENT, "BMI": float("inf")}
        with self.assertRaisesRegex(ValueError, "finite and non-missing"):
            predict_patient(patient)


if __name__ == "__main__":
    unittest.main()
