# spforge repository instructions

spforge provides sports-prediction feature generation, ratings, stateful
transformers, cross-validation, scoring, and sklearn-compatible pipelines for
pandas and Polars through Narwhals.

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
It is not a public API: agents may change, delete, refactor and break its APIs freely,
migrating orchestrator callers in the same change. Keep this test suite passing.
