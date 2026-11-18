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
        # Off by default (requires class_base_hazard): each hazard class's logit
        # also gets an offset fitted out of fold inside this fit. The training rows
        # are cut at chronological cutoffs over this date column (the dates after
        # the first ``class_offset_min_train_fraction`` of them, split into
        # ``class_offset_folds`` folds); a hazard fitted on the rows before each
        # cutoff scores the fold's at-risk classes, and each class's offset is the
        # maximum-likelihood shift of those held-out hazard logits. A boosted
        # hazard is calibrated on its training rows but held out its noisy low
        # logits inflate the hazards through the link, so it runs short; the
        # offsets measure that from data. They are refit on every fit, kept as
        # ``class_offset_logits_`` and added to ``class_base_logits_``. The date
        # column is fit-only context: prediction ignores it.
        class_offset_date_column: str | None = None,
        class_offset_folds: int = 3,
        class_offset_min_train_fraction: float = 0.5,
        # With class_offset_date_column: one offset shared by every class (the
        # held-out level of the hazard) instead of one per class (its shape too).
        class_offset_shared: bool = False,
    ) -> None:
        self.estimator = estimator
        self.class_values = class_values
        self.upper_class_feature = upper_class_feature
        self.upper_class_offset = upper_class_offset
        self.monotone_constraints = monotone_constraints
        self.class_base_hazard = class_base_hazard
        self.class_offset_date_column = class_offset_date_column
        self.class_offset_folds = class_offset_folds
        self.class_offset_min_train_fraction = class_offset_min_train_fraction
        self.class_offset_shared = class_offset_shared

    @property
    def booster_(self):
        """The fitted LightGBM booster, for lookup exports of the hazard."""
        return self.estimator_.booster_

    @property
    def context_features(self) -> list[str]:
        if getattr(self, "class_offset_date_column", None):
            return [self.class_offset_date_column]
        return []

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
        if getattr(self, "class_offset_date_column", None):
            date_columns = self._class_offset_date_columns(frame)
            if date_columns:
                frame = frame.drop(columns=date_columns)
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

    def _fit_from_class_base(self, frame, expanded, label, classes, rows, sample_weight):
        if not isinstance(self.estimator_, LGBMModel):
            raise ValueError("class_base_hazard requires a LightGBM estimator (init_score)")
        weight = (
            None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)[rows]
        )
        self.class_base_logits_ = self._class_base_logits(classes, label, weight)
        fit_params = {"init_score": self.class_base_logits_[classes]}
        if weight is not None:
            fit_params["sample_weight"] = weight
        self.estimator_.fit(expanded, label, **fit_params)
        self.classes_ = np.arange(self._class_count(), dtype=np.int64)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def fit(self, X, y, sample_weight=None, class_range=None):
        if getattr(self, "class_offset_date_column", None):
            return self._fit_with_class_offsets(X, y, sample_weight, class_range)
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
        if sample_weight is None:
            self.estimator_.fit(expanded, label)
        else:
            self.estimator_.fit(
                expanded, label, sample_weight=np.asarray(sample_weight, dtype=np.float64)[rows]
            )
        self.classes_ = np.arange(self._class_count(), dtype=np.int64)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def _class_offset_date_columns(self, frame: pd.DataFrame) -> list[str]:
        name = self.class_offset_date_column
        return [
            column for column in frame.columns if column == name or column.endswith(f"__{name}")
        ]

    def _fit_with_class_offsets(self, X, y, sample_weight, class_range):
        if not getattr(self, "class_base_hazard", False):
            raise ValueError("class_offset_date_column requires class_base_hazard")
        if isinstance(X, pd.DataFrame):
            source = X
        elif hasattr(X, "to_pandas"):
            source = X.to_pandas()
        else:
            raise TypeError("DiscreteHazardClassifier requires a named pandas/polars frame")
        date_columns = self._class_offset_date_columns(source)
        if len(date_columns) != 1:
            raise ValueError(
                f"Could not uniquely resolve class_offset_date_column "
                f"{self.class_offset_date_column!r}; matches={date_columns}"
            )
        dates = pd.to_datetime(source[date_columns[0]], utc=True).to_numpy()
        frame = source.drop(columns=date_columns).reset_index(drop=True)
        target = np.asarray(y, dtype=np.int64)
        weight = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        bounds = None if class_range is None else tuple(np.asarray(b) for b in class_range)
        if int(self.class_offset_folds) < 1:
            raise ValueError("class_offset_folds must be at least 1")
        if not 0.0 < float(self.class_offset_min_train_fraction) < 1.0:
            raise ValueError("class_offset_min_train_fraction must be within (0, 1)")
        unique_dates = np.unique(dates)
        first = max(
            1, int(np.floor(len(unique_dates) * float(self.class_offset_min_train_fraction)))
        )
        folds = [
            fold
            for fold in np.array_split(unique_dates[first:], int(self.class_offset_folds))
            if len(fold)
        ]
        if not folds:
            raise ValueError("Insufficient chronological support for hazard class offsets")

        def fitted(mask):
            # The same hazard without offsets, fitted on the masked rows.
            return (
                clone(self)
                .set_params(class_offset_date_column=None)
                .fit(
                    frame.loc[mask],
                    target[mask],
                    None if weight is None else weight[mask],
                    None if bounds is None else (bounds[0][mask], bounds[1][mask]),
                )
            )

        held_classes, held_logits, held_labels, held_weights = [], [], [], []
        for fold in folds:
            train = dates < fold[0]
            held = np.isin(dates, fold)
            inner = fitted(train)
            held_frame = frame.loc[held].reset_index(drop=True)
            start, end = inner._ranges(
                held_frame, None if bounds is None else (bounds[0][held], bounds[1][held])
            )
            held_target = target[held]
            expanded, rows, classes = inner._expanded(
                held_frame, start, np.minimum(held_target + 1, end - 1)
            )
            held_classes.append(classes)
            held_logits.append(inner._hazard_logits(expanded) + inner.class_base_logits_[classes])
            held_labels.append((classes == held_target[rows]).astype(np.float64))
            held_weights.append(
                np.ones(len(rows), dtype=np.float64) if weight is None else weight[held][rows]
            )
        offsets = self._class_offsets(
            np.concatenate(held_classes),
            np.concatenate(held_logits),
            np.concatenate(held_labels),
            np.concatenate(held_weights),
        )
        final = fitted(np.ones(len(frame), dtype=bool))
        for name, value in vars(final).items():
            if name.endswith("_") and not name.startswith("_"):
                setattr(self, name, value)
        self.class_offset_logits_ = offsets
        self.class_base_logits_ = final.class_base_logits_ + offsets
        return self

    def _class_offsets(self, classes, logits, labels, weights) -> np.ndarray:
        """Each class's maximum-likelihood shift of its held-out hazard logits; 0 unseen."""
        count = self._class_count() - 1
        if getattr(self, "class_offset_shared", False):
            # One group: the maximum-likelihood shift of every held-out hazard logit.
            shared = self._group_offsets(np.zeros_like(classes), 1, logits, labels, weights)
            return np.full(count, shared[0], dtype=np.float64)
        return self._group_offsets(classes, count, logits, labels, weights)

    @staticmethod
    def _group_offsets(classes, count, logits, labels, weights) -> np.ndarray:
        total = np.bincount(classes, weights=weights, minlength=count)[:count]
        stops = np.bincount(classes, weights=weights * labels, minlength=count)[:count]
        rows = np.bincount(classes, minlength=count)[:count]
        seen = total > 0
        # Structural bound, as the class bases: a class whose held-out rows all
        # stop (or all continue) keeps a finite offset, half a row from the boundary.
        half_row = np.zeros(count)
        half_row[seen] = 0.5 * total[seen] / rows[seen]
        stops = np.clip(stops, half_row, total - half_row)
        offsets = np.zeros(count, dtype=np.float64)
        for _ in range(100):
            hazard = 1.0 / (1.0 + np.exp(-(logits + offsets[classes])))
            gradient = (
                np.bincount(classes, weights=weights * hazard, minlength=count)[:count] - stops
            )
            curvature = np.bincount(
                classes, weights=weights * hazard * (1.0 - hazard), minlength=count
            )[:count]
            # Numerical safeguard only: a Newton step of at most one logit unit.
            step = np.where(seen, np.clip(gradient / np.maximum(curvature, 1e-300), -1.0, 1.0), 0.0)
            offsets -= step
            if np.max(np.abs(step)) < 1e-10:
                break
        return offsets

    def _hazard_logits(self, expanded: pd.DataFrame) -> np.ndarray:
        if isinstance(self.estimator_, LGBMModel):
            return np.asarray(self.estimator_.predict(expanded, raw_score=True), dtype=np.float64)
        if hasattr(self.estimator_, "decision_function"):
            return np.asarray(self.estimator_.decision_function(expanded), dtype=np.float64)
        positive = list(self.estimator_.classes_).index(1)
        probability = np.clip(
            self.estimator_.predict_proba(expanded)[:, positive], 1e-15, 1 - 1e-15
        )
        return np.log(probability) - np.log1p(-probability)

    def predict_range_log_proba(self, X, class_range=None) -> np.ndarray:
        """Natural-log class probabilities on each row's range, ``-inf`` elsewhere."""
        frame = self._frame(X)
        start, end = self._ranges(frame, class_range)
        count = self._class_count()
        logits = np.zeros((len(frame), count - 1), dtype=np.float64)
        expanded, rows, classes = self._expanded(frame, start, end - 1)
        if len(expanded):
            logits[rows, classes] = self._hazard_logits(expanded)
            if getattr(self, "class_base_hazard", False):
                # The booster's raw score starts from its class's base logit.
                logits[rows, classes] += self.class_base_logits_[classes]
        return hazard_range_log_probabilities(logits, start, end)

    def predict_log_proba(self, X) -> np.ndarray:
        return self.predict_range_log_proba(X)

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
