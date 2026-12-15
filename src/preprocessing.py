"""Preprocessing helpers for the Trainlyze PIMA diabetes project."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


CLINICAL_ZERO_FEATURES = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")


class ClinicalZeroToNaN(BaseEstimator, TransformerMixin):
    """Treat impossible zero readings as missing while preserving other zeros.

    The PIMA data legitimately contains zero pregnancies and zero outcome labels.
    Only the five clinical measurements listed in ``CLINICAL_ZERO_FEATURES`` are
    converted. The transformer accepts/returns DataFrames or NumPy arrays.
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns) if isinstance(X, pd.DataFrame) else None
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            result = X.copy()
            for name in CLINICAL_ZERO_FEATURES:
                if name in result.columns:
                    result[name] = result[name].mask(result[name].eq(0), np.nan)
            return result
        result = np.asarray(X, dtype=float).copy()
        if self.feature_names_in_ is None:
            raise ValueError("Pass a DataFrame with named clinical features.")
        for name in CLINICAL_ZERO_FEATURES:
            if name in self.feature_names_in_:
                i = self.feature_names_in_.index(name)
                result[result[:, i] == 0, i] = np.nan
        return result
