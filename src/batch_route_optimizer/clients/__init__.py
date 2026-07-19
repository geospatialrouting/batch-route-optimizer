"""Routing engine clients and the abstract seam they share."""

from __future__ import annotations

from .base import ClientCapabilities, RoutingClient, RoutingError, TableResult
from .fake import FakeClient
from .osrm import OSRMClient
from .retry import RetryPolicy, is_retryable, with_retry
from .valhalla import ValhallaClient

__all__ = [
    "ClientCapabilities",
    "FakeClient",
    "OSRMClient",
    "RetryPolicy",
    "RoutingClient",
    "RoutingError",
    "TableResult",
    "ValhallaClient",
    "build_client",
    "is_retryable",
    "with_retry",
]

_ENGINES = {"osrm": OSRMClient, "valhalla": ValhallaClient}

DEFAULT_BASE_URLS = {"osrm": "http://localhost:5000", "valhalla": "http://localhost:8002"}


def build_client(
    engine: str,
    base_url: str | None = None,
    *,
    max_table_coordinates: int | None = None,
    retry: RetryPolicy | None = None,
    seed: int = 0,
) -> RoutingClient:
    """Construct a client by engine name.

    ``fake`` is a first-class choice, not a test-only backdoor: running the whole
    pipeline offline against haversine estimates is the fastest way to check that
    a fleet file, its constraints and the export flags all line up before pointing
    at a real server.
    """
    key = engine.lower()
    if key == "fake":
        fake = FakeClient()
        if max_table_coordinates is not None:
            fake.max_table_coordinates = max_table_coordinates
        return fake
    try:
        cls = _ENGINES[key]
    except KeyError:
        raise ValueError(
            f"unknown engine {engine!r}; choose one of: fake, " + ", ".join(sorted(_ENGINES))
        ) from None
    kwargs: dict[str, object] = {"retry": retry, "seed": seed}
    if max_table_coordinates is not None:
        kwargs["max_table_coordinates"] = max_table_coordinates
    return cls(base_url or DEFAULT_BASE_URLS[key], **kwargs)  # type: ignore[arg-type]
