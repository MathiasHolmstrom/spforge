from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from sklearn.base import BaseEstimator


class ContextualExpectedPerformanceAdjuster(BaseEstimator):
    """Adjust rating-based expected performance using numeric context features."""

    def __init__(
        self,
        feature_coefficients: dict[str, float] | None = None,
        intercept: float = 0.0,
        min_prediction: float = 0.0,
        max_prediction: float = 1.0,
    ):
        self.feature_coefficients = feature_coefficients
        self.intercept = intercept
        self.min_prediction = min_prediction
        self.max_prediction = max_prediction

    def adjust(
        self,
        base_prediction: float,
        context: Mapping[str, Any] | None = None,
        side: str | None = None,
    ) -> float:
        _ = side
        prediction = float(base_prediction) + float(self.intercept)
        coefficients = self.feature_coefficients or {}

        if coefficients and context is None:
            raise ValueError("context must be provided when feature_coefficients are configured")

        for feature, coefficient in coefficients.items():
            if feature not in context:
                raise ValueError(f"context feature '{feature}' is missing")
            prediction += float(coefficient) * self._coerce_context_value(feature, context[feature])

        return float(min(max(prediction, float(self.min_prediction)), float(self.max_prediction)))

    @staticmethod
    def _coerce_context_value(feature: str, value: Any) -> float:
        if value is None:
            raise ValueError(f"context feature '{feature}' is None")
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        coerced = float(value)
        if not math.isfinite(coerced):
            raise ValueError(f"context feature '{feature}' must be finite")
        return coerced

    def set_params(self, **params):
        coefficient_updates: dict[str, float] = {}
        direct_params: dict[str, Any] = {}

        for key, value in params.items():
            if key.startswith("coefficient__"):
                feature = key.removeprefix("coefficient__")
                if not feature:
                    raise ValueError("coefficient__ parameter must include a feature name")
                coefficient_updates[feature] = float(value)
            else:
                direct_params[key] = value

        super().set_params(**direct_params)

        if coefficient_updates:
            coefficients = dict(self.feature_coefficients or {})
            coefficients.update(coefficient_updates)
            self.feature_coefficients = coefficients

        return self
