# Feature-generator instructions

- `fit_transform()` must retain the historical state required by
  `future_transform()` without changing the input row count.
- Shift historical features so the current match cannot leak into its own
  predictors.
- Preserve declared join keys and uniqueness constraints, including opponent
  joins and new-entity behavior.
- Test both pandas and Polars paths for changed public behavior.
