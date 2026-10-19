# Rating instructions

- Process updates chronologically and keep actual and predicted performance on
  their documented scales.
- `future_transform()` must read fitted rating state without mutating it.
- Keep offense/defense semantics explicit, including any inversion of defensive
  performance.
- Start ratings (where an unseen entity enters) are a spforge optimization
  problem, solved only here: declare the entity's group with
  `ColumnNames.start_rating_group` (an existing pre-match column; `position`
  is its default when unset), and let the registered tuning optimize the start
  (`start_league_quantile`, newcomer experience curve, learned start prior).
  Never repurpose `league` as a start group (it means real leagues), never
  build new data sources or request fields to work around a start problem, and
  never compensate a newcomer bias in a downstream model. A start defect is
  fixed by improving this optimization in spforge.
- The population-mean anchor (`rating_mean_adjustment_enabled`, compiled in
  the historical and tuning kernels) shifts every active entity so the
  participation-weighted mean pre-match rating stays at the level the
  population entered with (or an explicit `rating_mean_adjustment_target`).
  It removes cohort drift (unearned newcomer starts, asymmetric updates) and
  also any genuine league-level movement, so enable it only on ratings whose
  level is carried by an environment offset (expectation = deviation + 1.0 ·
  environment + intercept); never on a raw-level rating.
