# Why ratings?

You want to know how good a player is **right now**, so you can predict the next match.
The first thing everyone tries is an average of the last few games. It works, up to a
point, and then it runs into the same problems every time.

| Problem | What an average does | What a rating does |
|---|---|---|
| **Opponents differ.** 30 points against the worst defence is not 30 against the best. | Counts them the same. | Expects more against the weak defence, so the same 30 points count for less. |
| **Participation differs.** A goal in a 10-minute cameo, 8 points in 12 minutes, 2 sacks in 20 snaps: each says something different from the same output over a full game. | Mixes how good the player was with how much they played. | Rates per unit of participation and learns more from big roles than small ones. |
| **How many games?** 5 games is noisy, 50 is out of date. | You pick a window and hope. | Moves by how surprising each game was. The speed is tuned on your data. |
| **New players** have no history. | Has nothing, or one lucky game. | Starts them where newcomers like them usually start, then learns fast. |
| **Context**: home games, rest, a new season. | Ignores it, or needs a hand-made feature each time. | Puts it in the expectation, so the rating measures the player and not the schedule. |

## The idea in one sentence

Before every match the rating says what it **expects** from the player. After the match
it moves the rating by how far the player **beat or missed** that expectation.

Everything in this section builds on that idea:

1. [How a rating learns](how-it-learns.md): the expect-compare-update loop, with a real
   player's games.
2. [What to rate](what-to-rate.md): choosing the performance, totals or rates, and the
   target scale.
3. [Participation and what is known before the match](before-the-match.md): the
   expectation you can put in your own model, without leaking the result.
4. [Opponents, teammates and context](opponents-and-context.md): what the expectation
   should account for.
5. [New players and new seasons](new-players-and-seasons.md): where a rating starts and
   how it carries over.
6. [Update speed and confidence](update-speed.md): how fast a rating moves.
7. [Tuning a rating](tuning.md): letting your data choose all of the above.

## What you get out

A rating is a feature generator. It adds columns to your data that are known **before**
the match, such as the player's rating, the expected performance, and the projected
ratings of their team and the opponent. You feed those into your own model (LightGBM,
a linear model, anything) together with your other features.
