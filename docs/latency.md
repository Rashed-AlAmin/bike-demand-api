# Latency

Part of [bike-demand-api](../README.md).

Measured on 20 December 2026 with `scripts/loadtest.py` against the Docker container as shipped
(`docker build`, then `docker run -p 127.0.0.1:8000:8000`), current model. 2,000 requests per run
for `/predict`, three runs per setting; each row is the median run (by throughput), with the range
of the three runs. Machine: Intel Core i5-4210U (2 cores, 4 threads), 7 GB RAM, Linux 7.0, Docker
29.1.3; the load generator ran on the same machine. No other jobs: the 1-minute load average was
0.31 before the first run and 1.4 to 2.0 during the runs, which is the server and the load generator
themselves.

`POST /predict`, one prediction per request:

| Concurrency | Throughput (range) | p50 | p95 | p99 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 80 req/s (78 to 84) | 11.5 ms | 13.2 ms | 26.1 ms |
| 8 | 69 req/s (69 to 70) | 112.4 ms | 175.8 ms | 208.7 ms |
| 32 | 69 req/s (68 to 69) | 395.8 ms | 945.1 ms | 1869.8 ms |

`POST /predict/batch`, 256 predictions per request, concurrency 1, 100 requests: 1,556 predictions/s
(1,399 to 1,888), p50 111.7 ms, p95 347.8 ms, p99 405.0 ms. No failed requests in any run. The
container used 246 MiB after the runs; the image is 717 MB.

An earlier measurement on the same machine while other jobs kept about three cores busy (load
average 6.1 to 8.9, one run each) gave 35, 47 and 34 req/s at concurrency 1, 8 and 32 (p50 27.2,
165.3 and 929.4 ms) and 1,690 predictions/s through the batch endpoint.

Timed in process with `OMP_NUM_THREADS=1` on the previous model (absolute target, same estimator
settings), one-row calls, median of 300: `model.predict` 16.2 ms, building the one-row DataFrame
0.69 ms, the level query on a full `actuals` table 0.10 ms. The model call is nearly all of it.
scikit-learn's histogram gradient boosting walks its trees in Python, so the cost is per call more
than per row, and that loop holds the GIL: throughput stays between 69 and 80 req/s whatever the
concurrency, and extra clients only queue. The batch endpoint is the way to get volume out of this
model.

The image sets `OMP_NUM_THREADS=1`. An earlier image left OpenMP at its default and, in one run per
cell at a load average near 7, throughput fell from 34 req/s at concurrency 1 to 21 req/s at 32,
which fits oversubscription (several request threads each starting an OpenMP team on two cores).
That comparison was not repeated.
