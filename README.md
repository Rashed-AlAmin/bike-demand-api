# Bike demand API

An HTTP service that predicts hourly bike rentals for a city bike-share system, built with FastAPI
and scikit-learn and shipped as a Docker image. It logs every prediction with the exact feature row
the model saw, and stores the true counts when they arrive a day later, so accuracy can be measured
after the fact.

Headline results (UCI Bike Sharing data, Washington D.C., 2011 to 2012), MAE in rentals per hour on
all of 2012:

| 2012 | first model, frozen | current model, frozen | retrain on alert | retrain monthly |
| --- | ---: | ---: | ---: | ---: |
| January | 32.7 | 28.4 | 28.4 | 28.4 |
| April | 72.6 | 49.0 | 49.0 | 50.7 |
| July | 92.5 | 41.0 | 42.1 | 42.1 |
| October | 113.1 | 48.3 | 44.3 | 44.3 |
| whole year | 77.41 | 39.54 | 38.63 | 38.19 |
| retrains | 0 | 0 | 6 | 11 |

The first column is `scripts/target_form.py` (the earlier absolute-target model, fitted on 2011).
The other three are the real service replaying 2012 over HTTP, monitored by the sibling project and
retrained from its own database, produced by its `scripts/retraining_policies.py`.

- The first model went stale as ridership grew past anything in its training year. Predicting demand
  relative to the recent level instead of in absolute numbers halved its error for the year (77.41
  to 39.54) with no retraining at all.
- Retraining on top of that helps little: 0.9 MAE points for the year with 6 retrains on alert, 1.4
  with 11 monthly retrains. Alerts use drift-watch's scale-free error (WAPE); alerting on absolute
  MAE fired every month from April, 8 retrains for 38.46.
- Q1 2012 test MAE 30.53, against 55.73 for a mean-by-hour lookup table and 41.05 for that table
  scaled by the recent level. Every logged feature row equals the row training builds for that hour
  (largest difference in the level feature over 8,734 replayed predictions: 0.0).
- On an otherwise idle laptop (Intel Core i5-4210U, 2 cores, 4 threads; load average under 2 during
  the runs): 80 requests/s at p50 11.5 ms for single predictions, 1,556 predictions/s through the
  batch endpoint. The model call dominates; see [docs/latency.md](docs/latency.md).

**Sibling project: [drift-watch](https://github.com/Rashed-AlAmin/drift-watch).** This service
records what a monitor needs (features, predictions, delayed actuals, model version) in SQLite.
drift-watch reads that file read-only and decides whether the inputs, the predictions or the
accuracy have drifted. To run the two together, clone both repositories into one folder;
drift-watch's scripts find this one at `../bike-demand-api`, or at `--api PATH` or
`$BIKE_DEMAND_API`.

## Running it

With Docker:

```bash
docker compose up --build        # http://127.0.0.1:8000, docs at /docs
```

The compose file keeps the SQLite file in a named volume. The image runs as a non-root user and has
a `HEALTHCHECK` on `/health`.

Locally, with Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run demand-train                                  # trains in seconds, writes artifacts/
uv run uvicorn demand_api.app:create_app --factory   # http://127.0.0.1:8000
```

In a second terminal:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' \
  -d '{"timestamp": "2012-03-05T08:00:00", "is_holiday": false, "weather": 1,
       "temp_c": 12.5, "feels_like_c": 11.0, "humidity_pct": 55, "wind_kmh": 14}'
uv run python scripts/replay.py --start 2012-01-01 --end 2012-04-01   # realistic traffic
```

Configuration is three environment variables: `MODEL_DIR` (default `artifacts`), `DB_PATH` (default
`demand.db`) and `ADMIN_TOKEN` (unset by default, which disables `/admin/reload`).

```bash
uv run demand-train --store demand.db --as-of 2012-06-01   # retrain from the service's store
uv run demand-train --rollback                             # point `current` back
curl -s -X POST -H "Authorization: Bearer $ADMIN_TOKEN" http://127.0.0.1:8000/admin/reload
```

## Architecture

```
                 +--------------------------------------------------+
                 |                 demand_api.app                   |
  POST /predict  |                                                  |
 --------------> |  schemas.py        validate, reject tz-aware,    |
  POST           |                    truncate to the hour          |
  /predict/batch |       |                                          |
                 |       v                                          |
                 |  store.level_stats(ts) ----.                     |
                 |       |                    |  mean of actuals in |
                 |       v                    |  (ts-8d, ts-1d]     |
                 |  features.build_row()      |                     |
                 |       |  (same function    |                     |
                 |       |   training uses)   v                     |
                 |       v               +----------+               |
                 |  model.predict()      |  SQLite  |               |
                 |       |               |  (WAL)   |               |
                 |       +-- log row --> |          |               |
                 |                       | predictions              |
  POST /actuals  |                       | actuals  |               |
 --------------> |  upsert ------------> |          | <--- read by  |
  (a day later)  |                       +----------+   drift-watch |
                 |                                                  |
  GET /health /ready /model /metrics                                |
                 +--------------------------------------------------+

  build time:  data/hour.csv -> features.build_frame() -> train.py
               -> artifacts/<version>/model.joblib + metadata.json (with SHA-256)
               -> artifacts/current (symlink)
```

The code map is in [docs/design.md](docs/design.md#code-map).

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `POST /predict` | One prediction. Body: `timestamp`, `is_holiday`, `weather` (1 to 4), `temp_c`, `feels_like_c`, `humidity_pct`, `wind_kmh` |
| `POST /predict/batch` | Up to 256 predictions in one model call |
| `POST /actuals` | Insert or correct observed hourly counts, up to 1000 per call |
| `GET /health` | Liveness. Always 200 while the process runs |
| `GET /ready` | 200 when the model is loaded, 503 with a reason when it is not |
| `GET /model` | Model version and training metadata |
| `GET /metrics` | Prometheus text format |
| `POST /admin/reload` | Load the model `current` points to; only when `ADMIN_TOKEN` is set |

A prediction response:

```json
{
  "request_id": "7a2f2bb69c704aaf96bf37ddfbfe125b",
  "timestamp": "2012-03-05T08:00:00",
  "predicted_rentals": 205.80457952689417,
  "model_version": "99cd270015df",
  "demand_level": {"value": 72.53, "source": "fallback", "hours_observed": 0}
}
```

Timestamps are naive local time; a value with a UTC offset is rejected with 422 (why:
[docs/design.md](docs/design.md#timestamps)).

## Design decisions

Each with its numbers in [docs/design.md](docs/design.md):

- **Split by time, never at random.** Fit on history up to a cut-off, score the three months after
  it; a six-fold rolling backtest is in
  [docs/backtest-and-retraining.md](docs/backtest-and-retraining.md).
- **Calendar month removed, a demand-level feature added.** With one year of history, month cannot
  be told apart from growth: a month model scored 86.49 on Q1 2012, a level model 41.96.
  `recent_level` is the mean count over the seven days ending 24 hours before the hour.
- **Predicting relative to the level.** Trees cannot extrapolate past the levels they saw (68% of
  2012 hours were above the 2011 maximum), so the model predicts rentals / level and multiplies
  back: frozen 2012 MAE 39.54 against 77.41.
- **One feature builder, and a parity test.** Training and serving build rows with the same
  function; a test and a full replay confirm the logged rows equal the training rows.
- **Checksum on the model file**, since a joblib file is a pickle; the first 12 characters are the
  `model_version` returned with every prediction.
- **Degraded mode is visible.** Without 72 hours of counts the service uses a fallback level and
  says so in the response, the log and the metrics.
- **Versioned models with a pointer history.** Every model gets its own directory; `current` is
  switched atomically and every switch is recorded, so rollback returns to the version that was
  actually serving. A model is loaded and checked before `current` moves, and a reload the service
  refuses puts `current` back.
- **SQLite in WAL mode**, enough for one instance; drift-watch reads it while the service runs.

## Tests

```bash
uv run ruff check .
uv run pytest
```

77 tests. They train their own model in a temporary directory and do not depend on `artifacts/`.
They cover train/serve parity, the level window and its 72-hour threshold, the fallback, input
validation, batch against single results, the actuals upsert, artifact failures, metrics, concurrent
clients, the table schema drift-watch reads, the target form, versions, rollback (including a
version saved twice), reload (including restoring `current` after a refusal), and retraining from
the store without data that had not yet arrived. The tests that guard these behaviours were checked
by breaking the code by hand and confirming a test turned red; that check is not automated.

## Limits

- **The current model over-predicts from April 2012**, by 5% to 12% of rentals in every month but
  July and August, against 4% under-prediction in Q1. In 2011, days with a mean temperature of 15 to
  25 C had rentals 4% to 5% above the recent level, while ridership was still climbing in the launch
  year, and the model fits that; in 2012 the same days came in 2% to 3% above the level, and the
  model predicted 8% to 10% above. Its 2011 training-period bias is -0.17%, and the level did not
  lag more in 2012. Likely remedy: train on more than one year, so temperature is not confounded
  with the launch-year ramp. (Measured; the causal reading is inferred.)
- **Early stopping validates on a random 15% of training hours**, not on the latest weeks, so
  validation hours sit next to training hours. `scripts/early_stopping.py` tried the latest 15% by
  time instead: frozen 2012 MAE 39.45 against 39.54, backtest mean 36.89 against 36.90, with far
  fewer trees (116 against 400 for the shipped cut). Not adopted: the gain is within noise and every
  number here would have to be re-run.
- **Error grows with demand.** Absolute error is higher in busy months even when relative error is
  lower; alert on a relative error such as WAPE, not on MAE.
- **Retraining is triggered from outside.** The service offers store retraining, versions, reload
  and rollback; a scheduler or drift-watch's script decides when. In the Docker image
  `/app/artifacts` belongs to root, so retraining inside a container needs `MODEL_DIR` on a writable
  volume.
- **Weather is an input, not a forecast.** The scores use observed weather; with forecast weather
  the error would be higher, by an amount not measured.
- **One city, two years.** Nothing here shows the model transfers to another system.
- **No authentication and no rate limiting** on `/predict` and `/actuals`. Anyone who can reach
  `/actuals` can change the level feature. It needs a gateway or an API key before it faces a
  network.
- **Single process.** Metrics live in process memory and SQLite has one writer. Throughput is bound
  by scikit-learn's per-call cost; the batch endpoint is the way to get volume.
- **No retention policy.** The `predictions` table grows without bound.
- **The CI workflow has not run on GitHub.** Its lint and test commands pass locally and the image
  builds locally.

## Data

UCI Bike Sharing dataset, hourly file, in `data/hour.csv`, unmodified. Fanaee-T, H. and Gama, J.
(2013). Event labeling combining ensemble detectors and background knowledge. *Progress in
Artificial Intelligence*, 2, 113-127. Distributed by the UCI Machine Learning Repository
(https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) under the Creative Commons
Attribution 4.0 licence.

## Licence

The code is under the MIT licence, see [LICENSE](LICENSE). The dataset keeps its own licence, described above.
