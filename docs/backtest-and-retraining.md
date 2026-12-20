# Backtest and retraining

Part of [bike-demand-api](../README.md).
## Backtest

Rolling origin: fit on everything before the cut-off, score the next three months. MAE in rentals
per hour. Output of `uv run demand-train --backtest`.

| Train before | Train rows | Test rows | Model MAE | Baseline MAE | Scaled baseline MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2011-07-01 | 4,156 | 2,192 | 33.31 | 69.42 | 43.67 |
| 2011-10-01 | 6,348 | 2,203 | 31.62 | 44.58 | 40.81 |
| 2012-01-01 | 8,551 | 2,176 | 30.53 | 55.73 | 41.05 |
| 2012-04-01 | 10,727 | 2,182 | 41.47 | 121.97 | 53.78 |
| 2012-07-01 | 12,909 | 2,208 | 40.45 | 124.77 | 45.74 |
| 2012-10-01 | 15,117 | 2,168 | 44.01 | 79.67 | 54.18 |

The plain baseline falls behind in 2012 because it has no notion of growth. The shipped model is the
2012-01-01 row.

## Retraining

`demand-train --store demand.db --as-of <time>` retrains from the service's own database. The store
holds every actual count and, inside each logged feature row, the weather inputs the caller sent for
that hour, which is all `build_frame` needs; the logged `recent_level` is not reused but recomputed
from the stored actuals. Hours that were never predicted have no weather, so they count towards
levels but are not training rows. The store begins at deployment, so the original history file
supplies the hours before `--train-end` (default 2012-01-01) and nothing after it.

Only data that had arrived by `--as-of` is used: the count for hour H arrives a day after H, so
hours with H + 1 day > as-of are dropped from both sources. `received_at` is wall-clock time and is
not used, so a replay of old data is guarded the same way as live traffic. `tests/test_retrain.py`
checks that rows and counts after the cut-off are excluded and that writing future rows into the
store changes nothing.

Versions: every model is written to `artifacts/<version>/` and never overwritten, and
`artifacts/current` is a symlink switched with an atomic rename. `demand-train --rollback` points it
back at the version the current one replaced. The running service picks up whatever `current` points
to on `POST /admin/reload` with `Authorization: Bearer $ADMIN_TOKEN`; without `ADMIN_TOKEN` the
endpoint does not exist. The new model is loaded and checked (checksum, feature list, target form)
before a single-assignment swap, so requests see the old or the new model and never neither; a
version that fails its checks is refused with 409 and the old one keeps serving, with `/ready`
unchanged.

The README's policy table comes from [drift-watch](https://github.com/Rashed-AlAmin/drift-watch)'s
`scripts/retraining_policies.py`, except its "first model, frozen" column, which is
`scripts/target_form.py` here: for each policy a fresh service replays 2012 a month at a time; at
each month end the policy may retrain as of that moment and reload. "Retrain on alert" runs
drift-watch with Q1 2012 as reference and the month just ended as current, and retrains when the
performance monitor reports drift, judged by WAPE (sum of absolute errors over sum of rentals). It
retrained after April, May, June, September, October and November, and not after July or August.

An earlier run judged by absolute MAE alerted every month from April: the current model's error is
roughly proportional to demand (MAE 30.53 on Q1 against mean demand of 168 an hour, 18%; 36.49 in
August against 288, 13%), so summer demand alone crossed the 1.2 ratio floor. Under WAPE the "less
accurate" test fires only in November and December of a frozen run. All six alerts in the policy run
were on relative bias: this model under-predicts Q1 by 4% of rentals and over-predicts every later
month except July and August, by 5% to 12%; the retrained models still over-predicted by 6% to 8% in
five of the seven checked months they served. The first model, stale, is still flagged under WAPE
from May ([drift-watch's
docs/api-runs.md](https://github.com/Rashed-AlAmin/drift-watch/blob/main/docs/api-runs.md)).
