"""Ordered classes from one binary discrete hazard ``P(Y = c | Y >= c)``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMModel
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from spforge.saved_state import RestoresInitParameters

# The class enters the binary estimator as one more input. It is not a runtime
# feature: a lookup export enumerates it into one output per class.
HAZARD_CLASS_FEATURE = "__hazard_class"
# With a declared ceiling, the classes left before the row's last class
# (min(ceiling, n - 1) - class) is a second expanded input: a hazard that rises
# as the ceiling nears is diagonal in (class, ceiling feature), which trees fit
# poorly on the two raw inputs.
HAZARD_CLASSES_LEFT_FEATURE = "__hazard_classes_left"


def upper_class_range(
    values: np.ndarray,
    *,
    offset: int,
    class_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's class range when its highest class is ``ceil(value) + offset``."""
    upper = np.ceil(np.asarray(values, dtype=np.float64)).astype(np.int64) + int(offset)
    end = np.clip(upper + 1, 1, class_count)
    return np.zeros(len(end), dtype=np.int64), end


def hazard_range_log_probabilities(
    hazard_logits: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> np.ndarray:
    """Log class probabilities on each row's ``[start, end)`` from hazard logits.

    ``hazard_logits[:, c]`` is the logit of ``P(Y = c | Y >= c)`` for every class
    but the last. A row stops at ``end - 1`` with the remaining mass, so its
    distribution is exact on its range; every class in range keeps positive mass.
    """
    rows, count = hazard_logits.shape[0], hazard_logits.shape[1] + 1
    log_hazard = -np.logaddexp(0.0, -hazard_logits)
    log_continue = -np.logaddexp(0.0, hazard_logits)
    classes = np.arange(count)[None, :]
    inside = (classes >= start[:, None]) & (classes < end[:, None])
    # Mass reaching class c: the continue terms of classes start..c-1.
    continuing = np.where(inside[:, :-1], log_continue, 0.0)
    reached = np.concatenate([np.zeros((rows, 1)), np.cumsum(continuing, axis=1)], axis=1)
    stops = np.concatenate([log_hazard, np.zeros((rows, 1))], axis=1)
    stops = np.where(classes == (end - 1)[:, None], 0.0, stops)
    return np.where(inside, reached + stops, -np.inf)


class DiscreteHazardClassifier(RestoresInitParameters, ClassifierMixin, BaseEstimator):
    """Ordered-class distribution from one binary estimator over (features, class c).

    Every training row is expanded over the classes of its range ``[start, end)``
    up to its own outcome (the last class needs no hazard): the binary label is
    ``Y == c``. ``P(c) = h(c) * prod_{j < c} (1 - h(j))`` is positive on the whole
    range and sums to one by construction. One estimator shares strength across
    neighbouring classes instead of fitting one score per class, and a per-row
    ceiling (``upper_class_feature``) truncates the range exactly: the last
    class takes the remaining mass.

    ``estimator`` is any sklearn binary classifier (default: LightGBM).
    ``monotone_constraints`` give the direction each input moves the
    distribution: +1 lowers every hazard, so every tail probability rises with
    it. They require an estimator with a ``monotone_constraints`` parameter.
    """

    def __init__(
        self,
        estimator: Any = None,
        class_values: Sequence[int] = (),
        *,
        upper_class_feature: str | None = None,
        upper_class_offset: int = 0,
        monotone_constraints: Sequence[int] | None = None,
        # Off by default: boosting starts from each class's own empirical hazard
        # logit, fitted from the expanded training rows (sample weighted), instead
        # of one global base, so the trees model departures from a per-class base
        # rather than spending splits on the class itself. The bases are refit on
        # every fit, stored as ``class_base_logits_`` and added to the estimator's
        # raw score in prediction. Requires a LightGBM estimator (``init_score``).
        class_base_hazard: bool = False,
        # Off by default (requires class_base_hazard): each value of this declared
        # input (a categorical state) gets its own per-class base hazard logits,
        # fitted from the training rows of that value, so the trees model
        # departures from the state's own class shape instead of learning every
        # state-by-class interaction. A value unseen in training, or a class no
        # row of the value reaches, keeps the pooled class base. Stored as
        # ``class_base_group_values_`` and ``class_base_group_shifts_`` (each
        # value's bases minus the pooled ones), refit on every fit.
        class_base_feature: str | None = None,
        # Off by default: each value of this declared categorical input fits its own
        # binary estimator on its own expanded rows (with class_base_hazard, from its
        # own per-class bases), so an input's effect on the hazard is learned per
        # state instead of shared across states. Rows of a value unseen in training
        # use the estimator of all rows. Stored as ``group_estimators_`` (value ->
        # estimator), refit on every fit.
        group_estimator_feature: str | None = None,
    ) -> None:
        self.estimator = estimator
        self.class_values = class_values
        self.upper_class_feature = upper_class_feature
        self.upper_class_offset = upper_class_offset
        self.monotone_constraints = monotone_constraints
        self.class_base_hazard = class_base_hazard
        self.class_base_feature = class_base_feature
        self.group_estimator_feature = group_estimator_feature

    @property
    def booster_(self):
        """The fitted LightGBM booster, for lookup exports of the hazard."""
        return self.estimator_.booster_

    @property
    def hazard_class_feature(self) -> str:
        return HAZARD_CLASS_FEATURE

    @property
    def hazard_classes_left(self) -> tuple[str, str, int] | None:
        """(expanded input, ceiling feature, offset) when a ceiling is declared."""
        if self.upper_class_feature is None:
            return None
        return HAZARD_CLASSES_LEFT_FEATURE, self.upper_class_feature, int(self.upper_class_offset)

    def _expansion_count(self) -> int:
        return 2 if self.upper_class_feature is not None else 1

    def _ceilings(self, frame: pd.DataFrame) -> np.ndarray | None:
        if self.upper_class_feature is None:
            return None
        values = frame[self.upper_class_feature].to_numpy(dtype=np.float64)
        return np.ceil(values).astype(np.int64) + int(self.upper_class_offset)

    def _class_count(self) -> int:
        values = np.asarray(self.class_values, dtype=np.int64)
        if (
            values.ndim != 1
            or values.size < 2
            or not np.array_equal(values, np.arange(values.size))
        ):
            raise ValueError("DiscreteHazardClassifier class_values must be 0..n-1 with n >= 2")
        return int(values.size)

    def _frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X
        elif hasattr(X, "to_pandas"):
            frame = X.to_pandas()
        else:
            raise TypeError("DiscreteHazardClassifier requires a named pandas/polars frame")
        if {HAZARD_CLASS_FEATURE, HAZARD_CLASSES_LEFT_FEATURE} & set(frame.columns):
            raise ValueError("Hazard expansion inputs are reserved names")
        return frame

    def _ranges(self, frame: pd.DataFrame, class_range) -> tuple[np.ndarray, np.ndarray]:
        count = self._class_count()
        rows = len(frame)
        if class_range is None and self.upper_class_feature is not None:
            return upper_class_range(
                frame[self.upper_class_feature].to_numpy(dtype=np.float64),
                offset=self.upper_class_offset,
                class_count=count,
            )
        if class_range is None:
            return np.zeros(rows, dtype=np.int64), np.full(rows, count, dtype=np.int64)
        if self.upper_class_feature is not None:
            raise ValueError(
                "A declared upper class feature and an explicit class_range cannot both apply"
            )
        start, end = (np.asarray(bound, dtype=np.int64) for bound in class_range)
        if start.shape != (rows,) or end.shape != (rows,):
            raise ValueError("class_range must hold one start and one end per row")
        if np.any((start < 0) | (end > count) | (start >= end)):
            raise ValueError("class_range must satisfy 0 <= start < end <= class count")
        return start, end

    def _expanded(self, frame: pd.DataFrame, start: np.ndarray, stop: np.ndarray):
        # Classes start..stop-1 of every row.
        widths = np.maximum(stop - start, 0)
        rows = np.repeat(np.arange(len(frame)), widths)
        offsets = np.arange(widths.sum()) - np.repeat(np.cumsum(widths) - widths, widths)
        classes = np.repeat(start, widths) + offsets
        expanded = frame.iloc[rows].reset_index(drop=True)
        expanded[HAZARD_CLASS_FEATURE] = classes.astype(np.float32)
        ceilings = self._ceilings(frame)
        if ceilings is not None:
            last = np.clip(ceilings, 0, self._class_count() - 1)
            expanded[HAZARD_CLASSES_LEFT_FEATURE] = (last[rows] - classes).astype(np.float32)
        return expanded, rows, classes

    def _binary_estimator(self, n_features: int):
        estimator = (
            clone(self.estimator) if self.estimator is not None else LGBMClassifier(verbosity=-1)
        )
        if isinstance(estimator, LGBMModel):
            estimator.set_params(objective="binary")
        if self.monotone_constraints is None:
            return estimator
        directions = list(self.monotone_constraints)
        if len(directions) != n_features or any(value not in (-1, 0, 1) for value in directions):
            raise ValueError("monotone_constraints must give -1, 0 or 1 for every input feature")
        # Raising the distribution lowers every hazard; the expansion inputs are free.
        constraints = [-value for value in directions] + [0] * self._expansion_count()
        if isinstance(estimator, LGBMModel):
            estimator.set_params(
                monotone_constraints=constraints, monotone_constraints_method="advanced"
            )
        elif "monotone_constraints" in estimator.get_params():
            estimator.set_params(monotone_constraints=constraints)
        else:
            raise ValueError(
                "monotone_constraints require an estimator with a monotone_constraints parameter"
            )
        return estimator

    def _class_base_logits(
        self, classes: np.ndarray, label: np.ndarray, weight: np.ndarray | None
    ) -> np.ndarray:
        """Each hazard class's weighted empirical hazard logit; 0 for a class no row reaches."""
        count = self._class_count() - 1
        weight = np.ones(len(label), dtype=np.float64) if weight is None else weight
        total = np.bincount(classes, weights=weight, minlength=count)[:count]
        stops = np.bincount(classes, weights=weight * label, minlength=count)[:count]
        rows = np.bincount(classes, minlength=count)[:count]
        logits = np.zeros(count, dtype=np.float64)
        seen = total > 0
        # Structural bound: a class whose rows all stop (or all continue) keeps a
        # finite logit, half a row's weight from the boundary.
        half_row = 0.5 * total[seen] / rows[seen]
        rate = np.clip(stops[seen], half_row, total[seen] - half_row) / total[seen]
        logits[seen] = np.log(rate) - np.log1p(-rate)
        return logits

    def _class_base_group_shift(self, frame: pd.DataFrame) -> np.ndarray:
        """Each row's per-class shift from the pooled class base to its state's base."""
        values = frame[getattr(self, "class_base_feature", None)].astype("float64").to_numpy()
        shifts = np.zeros((len(frame), self._class_count() - 1), dtype=np.float64)
        for value, shift in zip(
            self.class_base_group_values_, self.class_base_group_shifts_, strict=True
        ):
            shifts[values == value] = shift
        return shifts

    def _fit_class_base_groups(self, frame, classes, label, rows, weight) -> None:
        values = frame[getattr(self, "class_base_feature", None)].astype("float64").to_numpy()
        count = self._class_count() - 1
        groups = np.unique(values[np.isfinite(values)])
        shifts = np.zeros((len(groups), count), dtype=np.float64)
        for index, value in enumerate(groups):
            member = values[rows] == value
            reached = np.bincount(classes[member], minlength=count)[:count] > 0
            logits = self._class_base_logits(
                classes[member], label[member], None if weight is None else weight[member]
            )
            shifts[index] = np.where(reached, logits - self.class_base_logits_, 0.0)
        self.class_base_group_values_ = groups
        self.class_base_group_shifts_ = shifts

    def _fit_from_class_base(self, frame, expanded, label, classes, rows, sample_weight):
        if not isinstance(self.estimator_, LGBMModel):
            raise ValueError("class_base_hazard requires a LightGBM estimator (init_score)")
        weight = (
            None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)[rows]
        )
        self.class_base_logits_ = self._class_base_logits(classes, label, weight)
        fit_params = {"init_score": self.class_base_logits_[classes]}
        if getattr(self, "class_base_feature", None):
            self._fit_class_base_groups(frame, classes, label, rows, weight)
            fit_params["init_score"] = (
                fit_params["init_score"] + self._class_base_group_shift(frame)[rows, classes]
            )
        if weight is not None:
            fit_params["sample_weight"] = weight
        self.estimator_.fit(expanded, label, **fit_params)
        self._fit_group_estimators(frame, expanded, label, rows, fit_params)
        self.classes_ = np.arange(self._class_count(), dtype=np.int64)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def _row_groups(self, frame: pd.DataFrame) -> np.ndarray | None:
        feature = getattr(self, "group_estimator_feature", None)
        if not feature:
            return None
        return frame[feature].astype("float64").to_numpy()

    def _fit_group_estimators(self, frame, expanded, label, rows, fit_params) -> None:
        values = self._row_groups(frame)
        self.group_estimators_ = {}
        if values is None:
            return
        expanded_values = values[rows]
        for value in np.unique(values[np.isfinite(values)]):
            member = expanded_values == value
            if np.unique(label[member]).size != 2:
                continue
            estimator = self._binary_estimator(frame.shape[1])
            params = {key: np.asarray(item)[member] for key, item in fit_params.items()}
            estimator.fit(expanded.loc[member].reset_index(drop=True), label[member], **params)
            self.group_estimators_[float(value)] = estimator

    def fit(self, X, y, sample_weight=None, class_range=None):
        if getattr(self, "class_base_feature", None) and not getattr(
            self, "class_base_hazard", False
        ):
            raise ValueError("class_base_feature requires class_base_hazard")
        group_feature = getattr(self, "group_estimator_feature", None)
        if (
            group_feature
            and group_feature != getattr(self, "class_base_feature", None)
            and getattr(self, "class_base_hazard", False)
        ):
            raise ValueError(
                "group_estimator_feature with class_base_hazard must equal class_base_feature"
            )
        frame = self._frame(X)
        target = np.asarray(y, dtype=np.int64)
        if target.shape != (len(frame),):
            raise ValueError("DiscreteHazardClassifier target must contain one class per row")
        start, end = self._ranges(frame, class_range)
        if np.any((target < start) | (target >= end)):
            raise ValueError("DiscreteHazardClassifier target lies outside its row's class range")
        # Hazards of the classes before the outcome and of the outcome itself,
        # except a range's last class, which ends every row that reaches it.
        expanded, rows, classes = self._expanded(frame, start, np.minimum(target + 1, end - 1))
        label = (classes == target[rows]).astype(np.int8)
        if np.unique(label).size != 2:
            raise ValueError("DiscreteHazardClassifier needs both stopping and continuing classes")
        self.estimator_ = self._binary_estimator(frame.shape[1])
        if getattr(self, "class_base_hazard", False):
            return self._fit_from_class_base(frame, expanded, label, classes, rows, sample_weight)
        fit_params = (
            {}
            if sample_weight is None
            else {"sample_weight": np.asarray(sample_weight, dtype=np.float64)[rows]}
        )
        self.estimator_.fit(expanded, label, **fit_params)
        self._fit_group_estimators(frame, expanded, label, rows, fit_params)
        self.classes_ = np.arange(self._class_count(), dtype=np.int64)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    @staticmethod
    def _estimator_logits(estimator, expanded: pd.DataFrame) -> np.ndarray:
        if isinstance(estimator, LGBMModel):
            return np.asarray(estimator.predict(expanded, raw_score=True), dtype=np.float64)
        if hasattr(estimator, "decision_function"):
            return np.asarray(estimator.decision_function(expanded), dtype=np.float64)
        positive = list(estimator.classes_).index(1)
        probability = np.clip(estimator.predict_proba(expanded)[:, positive], 1e-15, 1 - 1e-15)
        return np.log(probability) - np.log1p(-probability)

    def _hazard_logits(
        self, expanded: pd.DataFrame, groups: np.ndarray | None = None
    ) -> np.ndarray:
        logits = self._estimator_logits(self.estimator_, expanded)
        group_estimators = getattr(self, "group_estimators_", None) or {}
        if groups is None or not group_estimators:
            return logits
        for value, estimator in group_estimators.items():
            member = groups == value
            if member.any():
                logits[member] = self._estimator_logits(
                    estimator, expanded.loc[member].reset_index(drop=True)
                )
        return logits

    def predict_range_log_proba(self, X, class_range=None) -> np.ndarray:
        """Natural-log class probabilities on each row's range, ``-inf`` elsewhere."""
        frame = self._frame(X)
        start, end = self._ranges(frame, class_range)
        count = self._class_count()
        logits = np.zeros((len(frame), count - 1), dtype=np.float64)
        expanded, rows, classes = self._expanded(frame, start, end - 1)
        if len(expanded):
            groups = self._row_groups(frame)
            logits[rows, classes] = self._hazard_logits(
                expanded, None if groups is None else groups[rows]
            )
            if getattr(self, "class_base_hazard", False):
                # The booster's raw score starts from its class's base logit.
                logits[rows, classes] += self.class_base_logits_[classes]
            if getattr(self, "class_base_feature", None):
                # Each row's state shifts its class bases (fitted with class_base_hazard).
                logits[rows, classes] += self._class_base_group_shift(frame)[rows, classes]
        return hazard_range_log_probabilities(logits, start, end)

    def predict_log_proba(self, X) -> np.ndarray:
        return self.predict_range_log_proba(X)

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
