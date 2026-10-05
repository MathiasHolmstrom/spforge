# Hyperparameter-tuning instructions

- Keep Optuna trials state-isolated. Rating-generator trials must operate on a
  deep copy rather than sharing fitted rating state.
- Preserve chronological input and explicit optimization direction.
- Custom search spaces extend or override the supported defaults; reject unknown
  parameters instead of silently accepting them.
- Preserve both rating/performance-rating and estimator tuner surfaces. Consult
  `_default_search_spaces.py`, public exports, and current tests rather than a
  copied parameter catalog.
- A failed or non-finite trial stops the study immediately; never record it as
  a worst score and keep sampling. Configuration errors fail before trials.
- Test meaningful behavior such as isolation, persistence, parallel execution,
  search-space validation, and pandas/Polars compatibility where applicable.
