# Scorer instructions

- Scorers implement the public `score(df) -> float | dict` contract.
- Apply filters, including validation-row filtering, before aggregation and
  scoring.
- Preserve documented aggregation semantics and explicit handling for empty
  filtered inputs.
- Distribution and ordinal scorers must validate their class support.
