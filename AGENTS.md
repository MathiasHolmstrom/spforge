# spforge repository instructions

spforge provides sports-prediction feature generation, ratings, stateful
transformers, cross-validation, scoring, and sklearn-compatible pipelines for
pandas and Polars through Narwhals.

## What an agent may change (owner's rule, 2026-10-19)

Agents do not decide how ratings or features behave. Every change to spforge
is exactly one of:

1. **A tunable addition.** A new mechanism is a parameter whose default
   reproduces the current output exactly (off). A rating uses it only when its
   configuration turns it on and its tuning search includes it, a staged
   candidate shows better held-out predictive accuracy than without it, and it
   is released through the orchestrator's release process.
2. **A straightforward bug fix:** a demonstrated defect (wrong result, crash,
   leak, broken contract) corrected with the evidence in the commit message.

Anything else that changes what an existing configuration outputs is illegal:
no new default-on behaviour, no hard-wired formula or constant applied to
every rating, no change made to pass a calibration or other diagnostic check.
Checks are guardrails; held-out predictive accuracy is the bar. When unsure,
it is a tunable addition with the default off.

2026-10-19: the expectation posterior (499dca3), built to make one NBA rating
pass a calibration gate, was on by default for every rating publishing
`player_expected_performance`, untuned and never accuracy-tested. It changed
five served NBA/WNBA models on their next refit, over-shrank defensive fouls
and put steals 7% low.

## Repository invariants

- Preserve chronological ordering and prediction-time validity; prevent future
  information from leaking into features, folds, or scores.
- Preserve pandas and Polars support through the existing Narwhals boundaries.
- Keep sklearn-compatible public interfaces and export public classes and enums
  from the owning module's `__init__.py`.
- Fitted state saved by a released spforge keeps working. A parameter or
  attribute added to a fitted class after a release is supplied on load
  (`__setstate__`: a declared default, or derived like the column names) and
  handled in `future_transform`; a state that genuinely cannot work is
  rejected explicitly as obsolete, never by an AttributeError mid-transform.
  `tests/test_saved_state_compatibility.py` enforces this against the
  attributes recorded at the last release (`saved_state_attributes.json`);
  a new stateful class adds a fitted case to its `FITTED`.
- `FeatureGenerator.fit_transform` and `future_transform` are shared lifecycle
  entry points. Implement `_fit_transform` and `_transform_future` instead;
  do not bypass the templates by directly invoking their private hooks.
- Future inference reads persisted fitted state only. Fitting or reconstructing
  history during future inference is forbidden. Latest-state queries must be
  strictly after the fitted history cutoff, not equal to it. Persist the state
  after consuming the final observed event, not its shifted training feature.
- Empirical-history generators must prove persisted next-event feature parity,
  same-event label invariance, and read-only repeated/reordered future calls;
  shape/schema tests alone are insufficient.
- Fail explicitly on broken contracts. Do not introduce silent fallbacks.
- Prefer capability protocols over concrete implementation-type checks. When a
  protocol requires named properties, check those documented properties rather
  than coupling consumers to a particular class.
- Add comments only where the logic is genuinely non-obvious.

## Workflow and verification

- Preserve unrelated work in the checkout. Create or switch branches only when
  the user asks for a commit, PR, or isolated branch workflow.
- Run focused tests while developing. Do not run the full unit test suite
  yourself before committing or pushing: the `unit-tests-pre-push` hook already
  runs it on every `git push`. Push normally and let the hook do it; never run
  it twice, and never skip it with `--no-verify`.
- When the user requests a PR version bump, increment the patch version relative
  to `origin/main` in both `pyproject.toml` and the local spforge entry in
  `uv.lock`.
- Every release (version bump) records the released fitted-state attributes:
  `python -m tests.test_saved_state_compatibility --record`, committed with it.
- Do not commit IDE settings, caches, bytecode, or temporary agent files.

Module-level `AGENTS.md` files contain only the extra invariants for their
directories and override this file where they are more specific.

## Ownership

spforge is the owner's private library, used only by sports-predictions-orchestrator.
It is not a public API: agents may refactor, delete dead code and break its APIs
freely, migrating orchestrator callers in the same change, as long as every existing
configuration's output stays identical ("What an agent may change" above). Keep this
test suite passing.
