# Cross-validation instructions

- Training observations must precede validation observations.
- Deep-copy the estimator for each fold so folds do not share fitted state.
- Preserve the `is_validation` output column and filter it when scoring true
  out-of-fold predictions if training predictions are also returned.
- With `AutoPipeline`, pass the complete required feature list explicitly.
- Cover empty splits and non-copyable estimators with focused behavior tests.
