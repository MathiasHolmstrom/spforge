# spforge

Build sports prediction models: player and team ratings, form features and probabilities,
from a table with one row per player per match. Works with pandas and Polars.

```bash
pip install spforge
```

## What you can do

| I want to | Read |
|---|---|
| Predict who wins | [Getting started](getting-started.md) |
| Understand player ratings | [Why ratings?](ratings/index.md) |
| Rate players the right way | [What to rate](ratings/what-to-rate.md), [Opponents and context](ratings/opponents-and-context.md) |
| Use a rating's expectation in my model | [Participation and what is known before the match](ratings/before-the-match.md) |
| Find the best rating settings | [Tuning a rating](ratings/tuning.md) |
| Add recent-form features | [Lag and rolling features](features.md) |
| Predict over/under probabilities | [Distributions](distributions.md) |
| Chain models together | [Pipelines](pipelines.md) |
| Measure how good a model is | [Cross-validation and scoring](evaluation.md) |
| Add my own feature | [Write your own](custom.md) |
