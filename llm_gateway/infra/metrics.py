"""Prometheus metrics owned by the infra layer.

Only the DB pool gauge lives here; the service layer defines its own request /
admission / spend metrics. ``db.py`` instruments each async engine's checkout /
checkin against this single gauge.
"""

import prometheus_client

db_pool_checked_out = prometheus_client.Gauge(
    "llm_gateway_db_pool_checked_out",
    "Checked out SQLAlchemy pool connections",
)
