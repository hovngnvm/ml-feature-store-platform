"""Standalone Model Ensemble Module for Real-Time Fraud Detection.

Eradicates __main__ serialization monkey-patching anti-patterns.
"""

from typing import Any
import numpy as np
import pandas as pd


class FraudModelEnsemble:
    """Production Model Ensemble combining XGBoost & LightGBM with Weighted Blending & Dynamic Thresholding."""

    def __init__(
        self,
        xgb_model: Any,
        lgb_model: Any,
        feature_names: list[str],
        xgb_weight: float = 0.5,
        lgb_weight: float = 0.5,
        optimal_threshold: float = 0.5,
        threshold_metrics: dict[str, Any] | None = None,
    ) -> None:
        total_weight = xgb_weight + lgb_weight
        if abs(total_weight - 1.0) > 1e-6:
            raise ValueError(f"Ensemble weights must sum to 1.0 (got xgb={xgb_weight}, lgb={lgb_weight})")

        self.xgb_model = xgb_model
        self.lgb_model = lgb_model
        self._estimator_type = "classifier"
        self.classes_ = np.array([0, 1])
        self.feature_names = feature_names
        self.xgb_weight = xgb_weight
        self.lgb_weight = lgb_weight
        self.optimal_threshold = optimal_threshold
        self.threshold_metrics: dict[str, Any] = threshold_metrics or {}

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Returns 2D array of class probabilities [[p0, p1], ...]."""
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_names]
        p1_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p1_lgb = self.lgb_model.predict_proba(X)[:, 1]
        p1_ensemble = (self.xgb_weight * p1_xgb) + (self.lgb_weight * p1_lgb)
        p0_ensemble = 1.0 - p1_ensemble
        return np.column_stack((p0_ensemble, p1_ensemble))

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float | None = None) -> np.ndarray:
        """Returns binary predictions based on decision threshold (defaults to optimal_threshold)."""
        if threshold is None:
            threshold = self.optimal_threshold
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)


def derive_transaction_features(
    amount: Any,
    avg_amount_30d: Any,
    max_amount_30d: Any,
) -> tuple[Any, Any]:
    """Computes standard derived features: (amount_ratio_30d, is_amount_gt_30d_max) for scalars or Series."""
    if isinstance(amount, (pd.Series, np.ndarray)):
        ratio_30d = amount / (avg_amount_30d + 1.0)
        is_gt_max = (amount > max_amount_30d).astype(float)
        return ratio_30d, is_gt_max
    ratio_30d = float(amount) / (float(avg_amount_30d) + 1.0)
    is_gt_max = 1.0 if float(amount) > float(max_amount_30d) else 0.0
    return ratio_30d, is_gt_max
