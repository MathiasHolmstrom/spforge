# spforge

spforge is a sports prediction framework for building stateful, sklearn-compatible
modeling pipelines: player and team ratings, lag and rolling features, match-aware
cross-validation, and point or distribution models. It works with pandas and Polars.

## Install

```bash
pip install spforge
```

## Where to start

| Page | What it shows |
|---|---|
| [Getting started](getting-started.md) | Predict NBA game winners from player ratings |
| [Core concepts](concepts.md) | Data layout, time order and the fit/transform lifecycle |
| [Player ratings](ratings.md) | Configure a rating and read what it outputs |
| [Lag and rolling features](features.md) | Form features, chained with ratings |
| [Pipelines](pipelines.md) | AutoPipeline, team-level aggregation and stacked models |
| [Cross-validation and scoring](evaluation.md) | Time-ordered folds and filtered metrics |
| [Distributions](distributions.md) | Probabilities for every score, not just a point estimate |
| [Tuning and advanced ratings](tuning.md) | Parameter search, scoring choices and tuning the model on top |
| [Write your own](custom.md) | Your own feature generators and scorers |

The code blocks on each page run top to bottom as one script from a clone of the
repository, which holds the sample data. The output under each block is what that
code printed when the site was built.

```bash
git clone https://github.com/MathiasHolmstrom/spforge
cd spforge
pip install .
```
