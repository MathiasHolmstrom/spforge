# Rating instructions

- Process updates chronologically and keep actual and predicted performance on
  their documented scales.
- Equal declared rating fits over the same observation rows must produce
  identical numerical state within the pinned environment. Canonicalize
  calibration observations and chronological replay participants before any
  reduction, use deterministic fit reductions, and limit BLAS within the
  owning fit. Do not round results or weaken equality checks.
- `future_transform()` must read fitted rating state without mutating it.
- Keep offense/defense semantics explicit, including any inversion of defensive
  performance.
- Start ratings (where an unseen entity enters) are a spforge optimization
  problem, solved only here: declare the entity's group with
  `ColumnNames.start_rating_group` (an existing pre-match column; `position`
  is its default when unset), and let the registered tuning optimize the start
  (`start_offense_league_quantile` / `start_defense_league_quantile`, newcomer experience curve, learned start prior).
  Never repurpose `league` as a start group (it means real leagues), never
  build new data sources or request fields to work around a start problem, and
  never compensate a newcomer bias in a downstream model. A start defect is
  fixed by improving this optimization in spforge.
- A percentile start takes the quantile of the active ratings. On a coordinate
  whose updates are slow those ratings are mostly earlier starts, so a
  quantile away from the median makes each newcomer class enter beyond the
  last and the population level drifts with no evidence behind it.
  `start_offense_earned_quantile` / `start_defense_earned_quantile` (default
  off) take the quantile of what each active entity earned since its own
  start and place it around the active mean: with nothing earned a newcomer
  starts at the mean. Each entity's start is kept per side in the generator
  (`_entity_start_values`), carried across fits; the staged kernel refuses it.
- On a log target the population mean behind a start is by default the mean
  of the link-scale ratings: the geometric mean expectation, below the mean
  expectation by about half the pool's rating variance.
  `start_offense_target_scale_mean` (default off) takes it on the target
  scale instead, log(mean(exp(c * rating))) / c with c the player-rating
  coefficient. It moves the mean and earned-quantile starts, not a plain
  quantile start; the staged kernel refuses it.
- The population-mean anchor (`rating_mean_adjustment_enabled`, compiled in
  the historical and tuning kernels) shifts every active entity so the
  participation-weighted mean pre-match rating stays at the level the
  population entered with (or an explicit `rating_mean_adjustment_target`).
  It removes cohort drift (unearned newcomer starts, asymmetric updates) and
  also any genuine league-level movement, so enable it only on ratings whose
  level is carried by an environment offset (expectation = deviation + 1.0 ·
  environment + intercept); never on a raw-level rating.
- Fitted context terms (`fit_features`) enter the predictor as deviations from
  their mean on the calibration rows (`PerformancePredictor.feature_centers`,
  carried in the calibration state); a coefficient then moves predictions with
  the context and never the level, which belongs to the rating. In a
  log-target rating without an intercept an uncentered term also shifted the
  level, so its fit stayed far too weak (NBA usage teammate context: −1.09
  uncentered, −4.03 centered). Fixed offsets (an environment at coefficient 1,
  not in `fit_features`) are not centered: they carry the level on purpose.
- In a split rating the defense side is scored with the same coefficients, but
  a rating-state term there reads the other population (block rate: the
  offense side's opponent term reads the shooters' gets-blocked states, the
  defense side's reads the blockers' block-rate states). A free rating-state
  term is centered on each side's own rows: the defense intercept is the
  offense intercept + coefficient · (offense center − defense center)
  (`PerformancePredictor.defense_center_gaps`). With one shared center a free
  coefficient shifted every defense expectation by β·(gap), the defense states
  drifted to re-level, and the replayed fit was penalised for that drift
  instead of judged on the term (NBA block-2P: opponent .239 at a −.23
  defense-side level miss, see spforge 0.13.29).
