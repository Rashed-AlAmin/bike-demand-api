from __future__ import annotations

import threading
from datetime import datetime, timedelta

import pytest

from demand_api.features import LEVEL_LAG, LEVEL_WINDOW, level_window
from demand_api.store import PredictionRecord, Store, hour_key

T = datetime(2012, 3, 15, 9)


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "s.db")
    yield store
    store.close()


def test_schema_is_the_contract_the_monitor_reads(store, tmp_path):
    import sqlite3

    conn = sqlite3.connect(tmp_path / "s.db")
    columns = {
        table: [(row[1], row[2], row[5]) for row in conn.execute(f"PRAGMA table_info({table})")]
        for table in ("predictions", "actuals")
    }
    journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    conn.close()
    # (name, declared type, primary-key position)
    assert columns["predictions"] == [
        ("request_id", "TEXT", 1),
        ("logged_at", "TEXT", 0),
        ("timestamp", "TEXT", 0),
        ("model_version", "TEXT", 0),
        ("features", "TEXT", 0),
        ("prediction", "REAL", 0),
        ("level_source", "TEXT", 0),
    ]
    assert columns["actuals"] == [
        ("timestamp", "TEXT", 1),
        ("rentals", "INTEGER", 0),
        ("received_at", "TEXT", 0),
    ]
    assert journal_mode == "wal"


def test_level_window_excludes_start_and_includes_end(store):
    start, end = level_window(T)
    assert (start, end) == (T - LEVEL_LAG - LEVEL_WINDOW, T - LEVEL_LAG)
    hour = timedelta(hours=1)

    store.upsert_actuals([(start, 1000)])  # on the exclusive edge: out
    assert store.level_stats(T) == (None, 0)

    store.upsert_actuals([(end + hour, 1000)])  # one hour too recent: out
    assert store.level_stats(T) == (None, 0)

    store.upsert_actuals([(start + hour, 10)])  # first hour inside
    assert store.level_stats(T) == (10.0, 1)

    store.upsert_actuals([(end, 30)])  # on the inclusive edge: in
    assert store.level_stats(T) == (20.0, 2)


def test_a_full_window_holds_168_hours(store):
    start, _ = level_window(T)
    # Three weeks of hours around the window, each with a distinct count.
    hours = [start - timedelta(days=7) + timedelta(hours=i) for i in range(21 * 24)]
    store.upsert_actuals((ts, i) for i, ts in enumerate(hours))
    mean, count = store.level_stats(T)
    inside = [i for i, ts in enumerate(hours) if start < ts <= T - LEVEL_LAG]
    assert count == len(inside) == 168
    assert mean == sum(inside) / len(inside)


def test_upsert_overwrites_instead_of_duplicating(store):
    ts = T - LEVEL_LAG
    store.upsert_actuals([(ts, 5)])
    store.upsert_actuals([(ts, 5)])
    assert store.count_actuals() == 1
    store.upsert_actuals([(ts, 9)])
    assert store.count_actuals() == 1
    assert store.level_stats(T) == (9.0, 1)


def test_hour_key_format_and_guards():
    assert hour_key(datetime(2012, 3, 5, 8)) == "2012-03-05T08:00:00"
    with pytest.raises(ValueError):
        hour_key(datetime(2012, 3, 5, 8, 30))
    from datetime import UTC

    with pytest.raises(ValueError):
        hour_key(datetime(2012, 3, 5, 8, tzinfo=UTC))


def test_a_failed_batch_writes_nothing(store):
    good = (T, 5)
    bad = (T + timedelta(hours=1), -1)  # violates CHECK (rentals >= 0)
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        store.upsert_actuals([good, bad])
    assert store.count_actuals() == 0


def test_writes_from_many_threads_all_land(store):
    threads, per_thread = 8, 50
    errors: list[BaseException] = []

    def work(worker: int) -> None:
        try:
            for i in range(per_thread):
                ts = T + timedelta(hours=worker * per_thread + i)
                store.upsert_actuals([(ts, i)])
                store.log_predictions(
                    [
                        PredictionRecord(
                            request_id=f"{worker}-{i}",
                            timestamp=ts,
                            model_version="test",
                            features={"hour": ts.hour},
                            prediction=1.0,
                            level_source="fallback",
                        )
                    ]
                )
                store.level_stats(ts)
        except BaseException as exc:  # surfaced below; a thread cannot fail the test itself
            errors.append(exc)

    pool = [threading.Thread(target=work, args=(n,)) for n in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()

    assert errors == []
    assert store.count_actuals() == threads * per_thread
    assert store.count_predictions() == threads * per_thread
