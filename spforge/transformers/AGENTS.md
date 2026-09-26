# Transformer instructions

- Preserve sklearn `TransformerMixin`, cloning, and `get_feature_names_out()`
  behavior.
- Support pandas and Polars through the existing Narwhals boundary.
- Keep each transformer's column-retention and required-column contract
  explicit; do not add silent missing-column behavior.
