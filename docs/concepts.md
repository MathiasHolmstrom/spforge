# Core concepts

## One row per entity per match

Data has one row per player (or team) per match. `ColumnNames` tells spforge which
columns identify the match, date, team and player.

## Time order

Sort by date before anything else. A feature for a match only uses matches before it.

## The lifecycle

| Call | What it does | Changes state? |
|---|---|---|
| `fit_calibration(df)` | Ratings only. Learns start ratings, weight scaling and predictor terms from an earlier slice, before any player history | Yes |
| `fit_transform(df)` | Builds history and returns the features for each row as of before that match | Yes |
| `future_transform(df)` | Returns features for upcoming matches | No |

The rows passed to `future_transform` must be dated strictly after the fitted history.

## Updating with new results

There is no separate update method: call `fit_transform` again with the newer rows
and it continues from the fitted state.

## Known and unknown rating features

A rating's outputs are split in two:

- `RatingKnownFeatures` are computed only from information available before the match,
  so they are safe model inputs.
- `RatingUnknownFeatures` are diagnostics. Some depend on who actually played, so they
  are not available before the match.
