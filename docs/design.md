# Design decisions

Part of [bike-demand-api](../README.md).

## Code map

| File | Role |
| --- | --- |
| `src/demand_api/features.py` | The one place a feature row is built, for training and serving |
| `src/demand_api/model.py` | The target form: fit and predict, shared by training and serving |
| `src/demand_api/train.py` | Time-based split, baselines, backtest, retraining from the store, rollback |
| `src/demand_api/artifact.py` | Versioned model directories, the `current` pointer, SHA-256 check before unpickling |
| `src/demand_api/store.py` | SQLite tables `predictions` and `actuals` |
| `src/demand_api/schemas.py` | Request and response models with input ranges |
| `src/demand_api/app.py` | Endpoints, model loading at startup, metrics middleware |
| `scripts/replay.py` | Replays part of the history against a running service |
| `scripts/loadtest.py` | Concurrent load test |
| `scripts/ablation_month.py` | Reproduces the month versus level comparison in this file |
| `scripts/target_form.py` | Reproduces the absolute versus relative target comparison |

## Split by time, never at random

The model is fitted on history up to a cut-off and scored on the three months after it. A random
split would let the model see the days around each test hour, which it never has in production.

## Calendar month was removed and a demand-level feature added

The first version used calendar month. Trained on 2011 and scored on Q1 2012, it was worse than the
lookup table (all rows predict absolute rentals, the target form before the change in the next
section):

| Features (train on 2011, test on Q1 2012) | MAE | RMSE |
| --- | ---: | ---: |
| month, no recent level | 86.49 | 125.40 |
| neither | 60.19 | 90.06 |
| month and recent level | 53.32 | 81.85 |
| recent level, no month | 41.96 | 69.53 |
| baseline: mean by hour and working day | 55.73 | 90.40 |

Reproduce with `uv run python scripts/ablation_month.py`. drift-watch's replay reports a similar
comparison with slightly different numbers (40.58, 86.91, 56.05) because it fits on 80% of 2011's
days and holds the rest out as its accuracy reference; this table fits on all of 2011.

With one year of history, month cannot be told apart from growth. The system launched in 2011 and
ridership rose through the year, so the model learned "January is very quiet" from the launch month
and applied it to January 2012, when the system was much larger. Removing month alone did not beat
the baseline (60.19 against 55.73), because the model then had no idea how busy the system currently
was.

`recent_level` supplies that: the mean of the hourly counts recorded in the seven days ending 24
hours before the predicted hour, from at least 72 recorded hours. The 24-hour lag is there because
the count for an hour is not available the moment the hour ends; using it would be leakage. Hours
missing from the data are left out of the mean, in training and in serving alike.

## Predicting relative to the level

The level model above, frozen and replayed over 2012, went from MAE 32.7 in January to 113.1 in
October. The highest `recent_level` in the 2011 training rows is 218, 68% of 2012 hours have a
higher one, and gradient-boosted trees cannot extrapolate past the values they were fitted on.

The shipped model (`src/demand_api/model.py`) predicts the multiplier rentals / recent_level from
the nine calendar and weather features, and multiplies it by the level. The level is no longer a
tree input. The Poisson loss on the ratio, weighted by the level, has the same minimiser as a
Poisson model of the counts with log(level) as an offset. Training and serving call the same
`model.fit` and `model.predict`. `scripts/target_form.py` compares the forms:

| MAE | absolute | ratio, level also an input | ratio, level as scale only (shipped) | baseline | scaled baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen 2011 model, all of 2012 | 77.41 | 47.16 | 39.54 | 107.89 | 48.45 |
| backtest, mean of six folds | 38.22 | 38.27 | 36.90 | 82.69 | 46.54 |

The scaled baseline is mean rentals / level by hour and working day, times the level. The shipped
form wins the frozen replay by half and the backtest mean by 1.3, but not every fold: it loses the
first (33.31 against 29.02, six months of launch-period training data) and the last (44.01 against
41.72). It was adopted on the frozen replay, where the old form failed.

## One feature builder, and a test that training and serving agree

`features.build_row` is the only code that turns an observation into a model row; training and the
API both call it. The one input that comes from different code paths is `recent_level`: a
cumulative-sum window mean in training and a SQL `AVG` over the `actuals` table when serving.
`tests/test_parity.py` posts the whole history through `/actuals`, requests 328 hours spread across
both years plus all 134 hours whose lag hour is missing from the data, and checks that each logged
feature row equals the training row (nine features exactly, `recent_level` to a relative 1e-12).

The same check was run end to end with uvicorn and `scripts/replay.py` over all of 2012: for all
8,734 logged predictions the largest difference between the logged and the training level was 0.0.

## Checksum on the model file

A joblib file is a pickle and loading a pickle runs code. Training records the file's SHA-256 in
`metadata.json`, and the loader refuses to open a file whose hash differs. The first 12 characters
are the `model_version` returned with every prediction, so a logged prediction can be traced to the
file that produced it. This guards against a corrupted or swapped model file, not against someone
who can replace both files.

If the artifact is missing or fails the check, the process still starts: `/health` returns 200,
`/ready` and `/predict` return 503 with the reason, and `/actuals` keeps working so ground truth is
not lost while the model is out.

## Degraded mode is visible

`recent_level` needs at least 72 stored counts in its window. A new deployment has none. Then the
service uses `fallback_level` from the model metadata (the last level seen in training) and says so:
`demand_level.source` is `"fallback"` in the response, `level_source` records it in the
`predictions` table, and `demand_api_fallback_level_predictions_total` counts it. Refusing to
predict until 72 hours of counts exist would make the service unusable for three days.

## Delayed labels

Predictions and actuals are separate tables joined on `timestamp`:

```sql
predictions(request_id TEXT PRIMARY KEY, logged_at TEXT, timestamp TEXT,
            model_version TEXT, features TEXT, prediction REAL, level_source TEXT)
actuals(timestamp TEXT PRIMARY KEY, rentals INTEGER, received_at TEXT)
```

`timestamp` is the predicted hour as `YYYY-MM-DDTHH:00:00`; `logged_at` and `received_at` are UTC;
`features` is a JSON object with the ten model inputs. `POST /actuals` is an upsert, so resending a
batch changes nothing and a corrected count replaces the earlier one. The same table feeds
`recent_level`, so the service needs no second data source.

## Model trained during the image build

The Dockerfile trains in the build stage and copies only the virtualenv and the artifact into the
runtime stage, so the pickle is written and read by the same locked scikit-learn, and the image
cannot hold a model that differs from the code and data at that commit. Training takes seconds and
is deterministic: the host and the image build produced the same model hash, `99cd270015df`. For a
model that takes hours to train, the artifact should come from a registry instead, and the checksum
check does the same job.

## SQLite

One file and no extra service, enough for one instance. Each request thread has its own connection,
WAL mode lets reads continue during a write (including drift-watch reading the file while the
service runs), and `busy_timeout` makes a second writer wait instead of failing.
`synchronous=NORMAL` means a power failure can lose the last few commits but not corrupt the file. A
prediction is logged before its response is sent.

## Timestamps

Timestamps are naive local time, as in the training data. A value with a UTC offset is rejected with
422: the service does not know the system's time zone, and converting on a guess would shift the
hour-of-day feature without any error. Minutes and seconds in a `/predict` timestamp are dropped.
`/actuals` rejects a timestamp that is not on the hour, because a count for half an hour is not an
hourly count.
