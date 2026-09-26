# Hyperparameter-tuning instructions

- Keep Optuna trials state-isolated. Rating-generator trials must operate on a
  deep copy rather than sharing fitted rating state.
- Preserve chronological input and explicit optimization direction.
- Custom search spaces extend or override the supported defaults; reject unknown
  parameters instead of silently accepting them.
- Preserve both rating/performance-rating and estimator tuner surfaces. Consult
  `_default_search_spaces.py`, public exports, and current tests rather than a
  copied parameter catalog.
- Failed or non-finite trials receive the direction-appropriate worst score so
  the study can continue; configuration errors should still fail before trials.
- Test meaningful behavior such as isolation, persistence, parallel execution,
  search-space validation, and pandas/Polars compatibility where applicable.
