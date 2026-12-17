import contextlib
import copy

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.typing import IntoFrameT
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import nbinom, poisson
from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler

from spforge.data_structures import ColumnNames
from spforge.feature_generator._rolling_window import RollingWindowTransformer


def neg_binom_log_likelihood(r, actual_points, predicted_points):
    if r <= 0:
        return np.inf

    term1 = gammaln(actual_points + r)
    term2 = gammaln(r)
    term3 = gammaln(actual_points + 1)
    term4 = r * np.log(r / (r + predicted_points))
    term5 = actual_points * np.log(predicted_points / (r + predicted_points))

    if np.any(np.isnan(term4)) or np.any(np.isnan(term5)):
        raise ValueError("NaN detected in log-likelihood terms")

    log_likelihood = term1 - term2 - term3 + term4 + term5

    if np.isnan(np.sum(log_likelihood)):
        print(f"NaN detected in log-likelihood for r={r}")
        raise ValueError("NaN detected in log-likelihood terms")

    return -np.sum(log_likelihood)


class NegativeBinomialEstimator(BaseEstimator):
    def __init__(
        self,
        point_estimate_pred_column: str,
        max_value: int,
        min_value: int = 0,
        predicted_r_iterations: int = 6,
        predict_granularity: list[str] | None = None,
        r_specific_granularity: list[str] | None = None,
        r_rolling_mean_window: int = 40,
        predicted_r_weight: float = 1.0,
        column_names: ColumnNames | None = None,
        max_value_is_upper_tail: bool = False,
        exact_group_reductions: bool = False,
    ):
        """``exact_group_reductions``: group means are correctly rounded and independent of row order, and
        groups are ordered by their keys (``spforge.utils``), so the same rows fit the same ``r``.
        Default False (the dataframe engine's own reductions and group order)."""
        self.exact_group_reductions = exact_group_reductions
        self.point_estimate_pred_column = point_estimate_pred_column
        self.max_value = max_value
        self.min_value = min_value
        self.predicted_r_iterations = predicted_r_iterations
        self.predict_granularity = predict_granularity
        self.r_specific_granularity = r_specific_granularity
        self.r_rolling_mean_window = r_rolling_mean_window
        self.predicted_r_weight = predicted_r_weight
        self.column_names = column_names
        self.max_value_is_upper_tail = max_value_is_upper_tail

        if self.r_specific_granularity and not self.column_names:
            raise ValueError("r_specific_granularity is set but column names is not provided.")
        if self.r_specific_granularity:
            self._rolling_mean: RollingWindowTransformer = RollingWindowTransformer(
                aggregation="mean",
                features=[point_estimate_pred_column],
                window=self.r_rolling_mean_window,
                granularity=self.r_specific_granularity,
                are_estimator_features=False,
                update_column=self.column_names.update_match_id,
                min_periods=5,
                unique_constraint=[
                    self.column_names.match_id,
                    *self.r_specific_granularity,
                ],
                exact_group_reductions=exact_group_reductions,
            )
            self._rolling_var: RollingWindowTransformer = RollingWindowTransformer(
                aggregation="var",
                features=[point_estimate_pred_column],
                window=self.r_rolling_mean_window,
                granularity=self.r_specific_granularity,
                are_estimator_features=False,
                update_column=self.column_names.update_match_id,
                min_periods=5,
                unique_constraint=[
                    self.column_names.match_id,
                    *self.r_specific_granularity,
                ],
                exact_group_reductions=exact_group_reductions,
            )
        else:
            self._rolling_mean = None
            self._rolling_var = None

        self._multipliers = list(range(2, 2 + predicted_r_iterations * 2, 2))
        self._target_scaler = StandardScaler()
        self._best_multiplier = None
        self._mean_r = None
        self._scores = []
        self._r_estimates = {}
        self.target = "__target"
        self._historical_game_ids = []
        self._historical_r_features = None
        self.classes_ = np.arange(min_value, max_value + 1)

        super().__init__()

    @property
    def context_features(self) -> list[str]:
        """Return only columns consumed by distribution fitting or prediction."""
        context = list(self.predict_granularity or [])

        if self.predict_granularity and self.column_names:
            context.append(self.column_names.start_date)

        if self.r_specific_granularity:
            context.extend(self.r_specific_granularity)
            context.extend(
                [
                    self.column_names.match_id,
                    self.column_names.start_date,
                    self.column_names.team_id,
                    self.column_names.update_match_id,
                ]
            )

        seen = set()
        deduped = []
        for c in context:
            if c not in seen:
                seen.add(c)
                deduped.append(c)

        return deduped

    @nw.narwhalify
    def fit(self, X: IntoFrameT, y, sample_weight: np.ndarray | None = None):
        """
        Fit the negative binomial distribution predictor.

        :param X: DataFrame (any DataFrame type - pandas, polars, or Narwhals). Cannot be numpy array.
        :param y: Target Series
        :param sample_weight: Optional sample weights (unused for distribution predictors)
        """
        _ = sample_weight
        y_values = (
            y.to_list() if hasattr(y, "to_list") else (y.values if hasattr(y, "values") else y)
        )
        df = X.with_columns(
            nw.new_series(name=self.target, values=y_values, backend=nw.get_native_namespace(X))
        )

        if self.point_estimate_pred_column not in df.columns:
            raise ValueError(
                f"point_estimate_pred_column '{self.point_estimate_pred_column}' not found in X.columns: {df.columns}"
            )

        self._train_internal(df)

        return self

    @nw.narwhalify
    def _train_internal(self, df: IntoFrameT) -> None:
        self._historical_r_features = None
        if self.column_names and (self.predict_granularity or self.r_specific_granularity):
            date_column = self.column_names.start_date
            if df.schema[date_column] not in (nw.Date, nw.Datetime):
                df = df.with_columns(nw.col(date_column).str.to_datetime())
        positive_predicted_rows = df.filter(nw.col(self.point_estimate_pred_column) > 0)
        if self.predict_granularity:
            group_columns = list(self.predict_granularity)
            if self.r_specific_granularity:
                context_columns = [
                    *self.r_specific_granularity,
                    self.column_names.team_id,
                    self.column_names.update_match_id,
                    self.column_names.player_id,
                ]
                for column in context_columns:
                    if (
                        column
                        and column in positive_predicted_rows.columns
                        and column not in group_columns
                    ):
                        group_columns.append(column)
            if getattr(self, "exact_group_reductions", False):
                exact_rows = self._exact_group_means(
                    positive_predicted_rows,
                    group_columns,
                    [self.point_estimate_pred_column, self.target],
                    self.column_names.start_date,
                )
            positive_predicted_rows = positive_predicted_rows.group_by(group_columns).agg(
                [
                    nw.col([self.point_estimate_pred_column, self.target]).mean(),
                    nw.col(self.column_names.start_date).median(),
                ]
            )
            if getattr(self, "exact_group_reductions", False):
                positive_predicted_rows = exact_rows
        result = minimize(
            neg_binom_log_likelihood,
            x0=np.array([1.0]),
            args=(
                positive_predicted_rows[self.target].to_numpy(),
                positive_predicted_rows[self.point_estimate_pred_column].to_numpy(),
            ),
            method="L-BFGS-B",
            bounds=[(0.01, None)],
        )
        self._mean_r = float(result.x[0])
        if self.r_specific_granularity:
            gran_grp = self._grp_to_r_granularity(positive_predicted_rows, is_train=True)
            column_names_lag = copy.deepcopy(self.column_names)
            if self.column_names.player_id not in self.r_specific_granularity:
                column_names_lag.player_id = None
            gran_grp = nw.from_native(
                self._rolling_mean.fit_transform(gran_grp, column_names=column_names_lag)
            )
            gran_grp = nw.from_native(
                self._rolling_var.fit_transform(gran_grp, column_names=column_names_lag)
            )
            # Historical predictions reuse these pre-event inputs, never refit
            # the post-final-event rolling state on a query/subset/reordering.
            self._historical_r_features = nw.to_native(
                gran_grp.select(
                    list(
                        dict.fromkeys(
                            [
                                self.column_names.match_id,
                                *self.r_specific_granularity,
                                self.column_names.team_id,
                                self.column_names.update_match_id,
                                self.column_names.start_date,
                                self._rolling_mean.features_out[0],
                                self._rolling_var.features_out[0],
                            ]
                        )
                    )
                ).unique()
            )

            def define_quantile_bins(
                df: IntoFrameT, column: str, quantiles: list[float]
            ) -> list[float]:
                return [df[column].quantile(q, interpolation="nearest") for q in quantiles]

            mu_bins = define_quantile_bins(
                gran_grp, self._rolling_mean.features_out[0], [0.2, 0.4, 0.6, 0.8]
            )

            for mu_idx, mu_bin in enumerate(mu_bins):
                mu_group = gran_grp.filter(nw.col(self._rolling_mean.features_out[0]) >= mu_bin)
                if mu_idx < len(mu_bins) - 1:
                    next_mu_bin = mu_bins[mu_idx + 1]
                    mu_group = mu_group.filter(
                        nw.col(self._rolling_mean.features_out[0]) < next_mu_bin
                    )

                var_bins = define_quantile_bins(
                    mu_group, self._rolling_var.features_out[0], [0.2, 0.4, 0.6, 0.8]
                )

                for var_idx, var_bin in enumerate(var_bins):
                    final_group = mu_group.filter(
                        nw.col(self._rolling_var.features_out[0]) >= var_bin
                    )
                    if var_idx < len(var_bins) - 1:
                        next_var_bin = var_bins[var_idx + 1]
                        final_group = final_group.filter(
                            nw.col(self._rolling_var.features_out[0]) < next_var_bin
                        )
                    with contextlib.suppress(Exception):
                        result = minimize(
                            neg_binom_log_likelihood,
                            x0=np.array([1.0]),
                            args=(
                                final_group[self.target].to_numpy(),
                                final_group[self.point_estimate_pred_column].to_numpy(),
                            ),
                            method="L-BFGS-B",
                            bounds=[(0.01, None)],
                        )
                    self._r_estimates[(mu_bin, var_bin)] = float(result.x[0])

            self._historical_game_ids = gran_grp[self.column_names.match_id].unique().to_list()

    @nw.narwhalify
    def predict_proba(self, X: IntoFrameT) -> np.ndarray:
        """
        Predict probability distributions.

        :param X: DataFrame (any DataFrame type - pandas, polars, or Narwhals). Cannot be numpy array.
        :return: Array of probability distributions (n_samples, n_classes)
        """
        if isinstance(X.to_native() if hasattr(X, "to_native") else X, np.ndarray):
            raise TypeError(
                "X must be a DataFrame (pandas, polars, or Narwhals), not a numpy array"
            )

        if self.point_estimate_pred_column not in X.columns:
            raise ValueError(
                f"point_estimate_pred_column '{self.point_estimate_pred_column}' not found in X.columns: {X.columns}"
            )

        if self._mean_r is None:
            raise ValueError("NegativeBinomialPredictor has not been fitted yet. Call fit() first.")

        df = X

        prob_df = self._predict_internal(df)

        prob_col = "__target_probabilities"
        prob_series = prob_df[prob_col].to_list()
        probabilities = np.array([np.array(p) for p in prob_series])

        return probabilities

    @nw.narwhalify
    def predict(self, X: IntoFrameT) -> np.ndarray:
        """
        Predict point estimates (mode of distribution).

        :param X: DataFrame (any DataFrame type - pandas, polars, or Narwhals). Cannot be numpy array.
        :return: Array of predicted values
        """
        if isinstance(X.to_native() if hasattr(X, "to_native") else X, np.ndarray):
            raise TypeError(
                "X must be a DataFrame (pandas, polars, or Narwhals), not a numpy array"
            )
        probabilities = self.predict_proba(X)
        return np.argmax(probabilities, axis=1) + self.min_value

    @nw.narwhalify
    def _predict_internal(self, df: IntoFrameT) -> IntoFrameT:
        """Internal prediction logic using Narwhals DataFrames"""
        input_cols = df.columns
        if self.r_specific_granularity:
            group_keys = list(
                dict.fromkeys(
                    [
                        self.column_names.match_id,
                        *self.r_specific_granularity,
                        self.column_names.team_id,
                        self.column_names.update_match_id,
                    ]
                )
            )
            gran_grp = self._grp_to_r_granularity(df, is_train=False)
            historical_gran_group = gran_grp.filter(
                nw.col(self.column_names.match_id).is_in(self._historical_game_ids)
            )
            future_gran_group = gran_grp.filter(
                ~nw.col(self.column_names.match_id).is_in(self._historical_game_ids)
            )
            if len(historical_gran_group) > 0:
                if self._historical_r_features is None:
                    raise RuntimeError(
                        "Missing fitted historical dispersion features; refit the estimator"
                    )
                keys = list(dict.fromkeys([*group_keys, self.column_names.start_date]))
                history = nw.from_native(self._historical_r_features).with_columns(
                    nw.lit(True).alias("__known_r_context")
                )
                historical_gran_group = historical_gran_group.join(history, on=keys, how="left")
                if len(historical_gran_group.filter(nw.col("__known_r_context").is_null())):
                    raise ValueError(
                        "Historical dispersion query does not match its fitted event context"
                    )
                historical_gran_group = historical_gran_group.drop("__known_r_context")
            if len(future_gran_group) > 0:
                future_gran_group = nw.from_native(
                    self._rolling_mean.future_transform(future_gran_group)
                )
                future_gran_group = nw.from_native(
                    self._rolling_var.future_transform(future_gran_group)
                )

            if len(historical_gran_group) > 0 and len(future_gran_group) > 0:
                gran_grp = nw.concat([historical_gran_group, future_gran_group]).unique(
                    group_keys,
                    maintain_order=True,
                )
            elif len(historical_gran_group) == 0:
                gran_grp = future_gran_group
            else:
                gran_grp = historical_gran_group

            gran_grp = self._add_predicted_r(gran_grp)
            pre_join_df_row_count = len(df)
            pred_df = df.join(
                gran_grp.select(
                    [
                        *group_keys,
                        "__predicted_r",
                    ]
                ),
                on=group_keys,
                how="left",
            )
            pred_df = pred_df.with_columns(
                (
                    nw.col("__predicted_r") * self.predicted_r_weight
                    + nw.lit(self._mean_r) * (1 - self.predicted_r_weight)
                ).alias("__predicted_r")
            )

            if len(pred_df) != pre_join_df_row_count:
                raise ValueError(
                    "prediction join changed the row count: duplicate rows per key in the input"
                )
            prob_col = "__target_probabilities"
            df = self._add_probabilities(df=pred_df).select([*input_cols, prob_col])
            if len(df) != pre_join_df_row_count:
                raise ValueError(
                    "prediction join changed the row count: duplicate rows per key in the input"
                )
            return df

        else:
            df = self._add_predicted_r(df)
            prob_col = "__target_probabilities"
            return self._add_probabilities(df=df).select([*input_cols, prob_col])

    def _exact_group_means(
        self, df: IntoFrameT, keys: list[str], means: list[str], median: str
    ) -> IntoFrameT:
        """Per ``keys`` group: each of ``means``' exact mean and ``median``'s median, groups ordered by their keys
        (``exact_group_reductions``)."""
        medians = df.group_by(keys).agg(nw.col(median).median())
        from spforge.utils import exact_group_agg  # noqa: PLC0415

        return (
            exact_group_agg(df, keys, dict.fromkeys(means, "mean"))
            .join(medians, on=keys, how="left")
            .sort(keys)
        )

    def _grp_to_r_granularity(self, df: IntoFrameT, is_train: bool) -> IntoFrameT:
        aggregation = (
            [
                nw.col([self.point_estimate_pred_column, self.target]).mean(),
                nw.col(self.column_names.start_date).median(),
            ]
            if is_train
            else [
                nw.col(self.point_estimate_pred_column).mean(),
                nw.col(self.column_names.start_date).median(),
            ]
        )

        if df.schema[self.column_names.start_date] not in (nw.Date, nw.Datetime):
            df = df.with_columns(nw.col(self.column_names.start_date).str.to_datetime())
        if getattr(self, "exact_group_reductions", False):
            keys = list(
                dict.fromkeys(
                    [
                        self.column_names.match_id,
                        *self.r_specific_granularity,
                        self.column_names.team_id,
                        self.column_names.update_match_id,
                    ]
                )
            )
            means = [self.point_estimate_pred_column, *([self.target] if is_train else [])]
            return self._exact_group_means(df, keys, means, self.column_names.start_date).sort(
                [self.column_names.start_date, *keys]
            )
        return (
            df.group_by(
                list(
                    set(
                        [
                            self.column_names.match_id,
                            *self.r_specific_granularity,
                            self.column_names.team_id,
                            self.column_names.update_match_id,
                        ]
                    )
                )
            )
            .agg(aggregation)
            .sort(self.column_names.start_date)
        )

    def _add_predicted_r(self, df: IntoFrameT) -> IntoFrameT:
        df = df.with_columns(nw.lit(self._mean_r).alias("__predicted_r"))
        for (mu_bin, var_bin), predicted_r in self._r_estimates.items():
            next_higher_mu_bins = [m[0] for m in self._r_estimates if m[0] > mu_bin]
            next_higher_var_bins = [
                m[1] for m in self._r_estimates if m[1] > var_bin and m[0] == mu_bin
            ]

            next_higher_mu_bin = 9999 if len(next_higher_mu_bins) == 0 else min(next_higher_mu_bins)
            if len(next_higher_var_bins) == 0:
                next_higher_var_bin = 9999
            else:
                next_higher_var_bin = min(next_higher_var_bins)

            df = df.with_columns(
                nw.when(
                    (nw.col(self._rolling_mean.features_out[0]) < next_higher_mu_bin)
                    & (nw.col(self._rolling_var.features_out[0]) < next_higher_var_bin)
                    & (nw.col(self._rolling_mean.features_out[0]) >= mu_bin)
                    & (nw.col(self._rolling_var.features_out[0]) >= var_bin)
                )
                .then(nw.lit(predicted_r))
                .otherwise(nw.col("__predicted_r"))
                .alias("__predicted_r")
            )
        return df

    def _add_probabilities(self, df: IntoFrameT) -> IntoFrameT:
        all_outcome_probs = []

        if self.predict_granularity:
            if self.column_names and self.column_names.projected_participation_weight:
                df = (
                    df.with_columns(
                        (
                            nw.col(self.column_names.projected_participation_weight)
                            * nw.col("__predicted_r")
                        ).alias("raw_weighted__predicted_r")
                    )
                    .with_columns(
                        nw.col(self.column_names.projected_participation_weight)
                        .over(self.predict_granularity)
                        .alias("sum_projected_participation_weight")
                    )
                    .with_columns(
                        (
                            nw.col("raw_weighted__predicted_r")
                            / nw.col("sum_projected_participation_weight")
                        ).alias("__predicted_r")
                    )
                )

            pred_grp = df.group_by(self.predict_granularity).agg(
                [
                    nw.col("__predicted_r").mean().alias("__predicted_r"),
                    nw.col(self.point_estimate_pred_column)
                    .median()
                    .alias(self.point_estimate_pred_column),
                ]
            )
            if getattr(self, "exact_group_reductions", False):
                pred_grp = self._exact_group_means(
                    df, self.predict_granularity, ["__predicted_r"], self.point_estimate_pred_column
                )

        else:
            pred_grp = df

        pred_grp = pred_grp.with_columns(
            (
                nw.col("__predicted_r")
                / (nw.col("__predicted_r") + nw.col(self.point_estimate_pred_column))
            ).alias("__predicted_p")
        )
        EPS = 1e-12
        POISSON_EPS = 0.01
        exact_max = self.max_value if self.max_value_is_upper_tail else self.max_value + 1
        point_range = np.arange(self.min_value, exact_max, dtype=np.int64)
        for row in pred_grp.iter_rows(named=True):
            r = float(row["__predicted_r"])
            mu = float(row[self.point_estimate_pred_column])

            if not np.isfinite(mu) or mu < 0:
                mu = 0.0
            if not np.isfinite(r) or r <= 0:
                r = 0.01

            use_poisson = (mu * mu / r) < (POISSON_EPS * max(mu, EPS))

            if use_poisson:
                probs = poisson.pmf(point_range, mu)
                if self.max_value_is_upper_tail:
                    probs = np.append(probs, poisson.sf(self.max_value - 1, mu))
            else:
                p = r / (r + mu)
                p = min(max(p, EPS), 1.0 - EPS)
                probs = nbinom.pmf(point_range, r, p)
                if self.max_value_is_upper_tail:
                    probs = np.append(probs, nbinom.sf(self.max_value - 1, r, p))

            probs = np.asarray(probs, dtype=float)
            probs[~np.isfinite(probs)] = 0.0
            s = probs.sum()
            if s <= 0 or not np.isfinite(s):
                prob = np.zeros(self.max_value - self.min_value + 1, dtype=float)
                prob[0] = 1.0
            else:
                prob = probs / s

            all_outcome_probs.append(prob)

        prob_col = "__target_probabilities"
        pred_grp = pred_grp.with_columns(
            nw.new_series(
                name=prob_col,
                values=all_outcome_probs,
                backend=nw.get_native_namespace(df),
            )
        )

        if self.predict_granularity:
            return df.join(
                pred_grp.select([*self.predict_granularity, prob_col]),
                on=self.predict_granularity,
                how="left",
            )
        return pred_grp
