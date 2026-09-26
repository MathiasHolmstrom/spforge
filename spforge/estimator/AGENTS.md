# Estimator instructions

- Preserve DataFrame input contracts and sklearn-compatible `fit`, `predict`,
  and `predict_proba` behavior.
- Distribution estimators return `(n_samples, n_classes)` and their `classes_`
  values must match the configured integer support.
- Keep granularity and point-estimate feature requirements explicit; unseen or
  missing required values should fail clearly.
