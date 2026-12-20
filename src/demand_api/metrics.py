"""Prometheus metrics.

Each app instance owns its registry, so creating several apps in one process
(the tests do) never registers the same metric twice.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "demand_api_requests_total",
            "HTTP requests by route template and status code.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "demand_api_request_duration_seconds",
            "Time spent handling a request, by route template.",
            ["method", "route"],
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        # A shift in this distribution is the cheapest early sign that inputs
        # or the model have changed, long before the actuals arrive.
        self.prediction_value = Histogram(
            "demand_api_predicted_rentals",
            "Distribution of predicted hourly rentals.",
            buckets=(5, 10, 25, 50, 100, 150, 200, 300, 400, 600, 800, 1000),
            registry=self.registry,
        )
        self.fallback_predictions = Counter(
            "demand_api_fallback_level_predictions_total",
            "Predictions served with the training-time fallback level instead of "
            "a level computed from stored actuals.",
            registry=self.registry,
        )
        self.actuals_received = Counter(
            "demand_api_actuals_received_total",
            "Observed hourly counts accepted by POST /actuals.",
            registry=self.registry,
        )
