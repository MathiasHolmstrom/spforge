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
- Treat persisted pickle compatibility as a release contract. Any state added
  to a persisted class must include a deterministic `__setstate__` migration
  that preserves the prior version's behavior and an owner-boundary regression
  test that loads state shaped like the older pickle. Never require consumers
  to discard, retune, or regenerate an otherwise valid artifact solely because
  a new attribute was introduced.
- Fail explicitly on broken contracts. Do not introduce silent fallbacks.
- Prefer capability protocols over concrete implementation-type checks. When a
  protocol requires named properties, check those documented properties rather
  than coupling consumers to a particular class.
- Add comments only where the logic is genuinely non-obvious.

## Workflow and verification

- Preserve unrelated work in the checkout. Create or switch branches only when
  the user asks for a commit, PR, or isolated branch workflow.
- Run focused tests while developing. Before a requested commit or PR, run the
  complete required test suite unless an unrelated failure is explicitly
  reported and prevents completion.
- When the user requests a PR version bump, increment the patch version relative
  to `origin/main` in both `pyproject.toml` and the local spforge entry in
  `uv.lock`.
- Do not commit IDE settings, caches, bytecode, or temporary agent files.

Module-level `AGENTS.md` files contain only the extra invariants for their
directories and override this file where they are more specific.
