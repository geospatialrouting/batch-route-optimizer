"""On-disk cache for matrix blocks.

Matrix building is the slow, rate-limited part of a batch job, and in practice you
re-run the same job many times while tuning constraints. Caching at *block* rather
than whole-matrix granularity means adding five stops to a 300-stop problem reuses
almost every previously fetched block instead of throwing the lot away.

The key is a hash of the exact coordinate block plus the profile, so a changed
coordinate, a changed order, or a different profile all miss cleanly. Nothing is
keyed on the engine URL by default; pass ``namespace`` to separate caches for
servers built from different OSM extracts, which otherwise return different
answers for identical keys.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from .clients.base import TableResult

CACHE_VERSION = 2
"""Bumped whenever the on-disk record shape changes, so stale files miss rather than crash."""


def block_key(
    sources: list[tuple[float, float]],
    targets: list[tuple[float, float]],
    profile: str,
    namespace: str = "",
) -> str:
    """Stable SHA-256 key for one coordinate block.

    Coordinates are rounded to 6 decimal places (~11 cm) before hashing so that
    float formatting noise between runs does not cause spurious misses.
    """
    h = hashlib.sha256()
    h.update(f"v{CACHE_VERSION}|{namespace}|{profile}|".encode())
    for label, coords in (("s", sources), ("t", targets)):
        h.update(label.encode())
        for lat, lon in coords:
            h.update(f"{lat:.6f},{lon:.6f};".encode())
    return h.hexdigest()


class MatrixCache:
    """A simple content-addressed JSON cache under a directory.

    JSON rather than pickle: these files often outlive the code that wrote them and
    you want to be able to look at one when a number seems wrong.
    """

    def __init__(self, directory: str | Path, *, namespace: str = "", enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.namespace = namespace
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        self.writes = 0
        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str) -> Path:
        """Shard by the first two hex chars to keep directory sizes sane."""
        return self.directory / key[:2] / f"{key}.json"

    def get(
        self,
        sources: list[tuple[float, float]],
        targets: list[tuple[float, float]],
        profile: str,
    ) -> TableResult | None:
        """Return a cached block, or ``None`` on miss or unreadable record."""
        if not self.enabled:
            return None
        path = self.path_for(block_key(sources, targets, profile, self.namespace))
        if not path.exists():
            self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            result = TableResult(durations=payload["durations"], distances=payload.get("distances"))
        except (OSError, ValueError, KeyError):
            # A truncated or hand-edited file must degrade to a miss, never a crash.
            self.misses += 1
            return None
        if result.shape != (len(sources), len(targets)):
            self.misses += 1
            return None
        self.hits += 1
        return result

    def put(
        self,
        sources: list[tuple[float, float]],
        targets: list[tuple[float, float]],
        profile: str,
        result: TableResult,
    ) -> None:
        """Store a block atomically so a killed process cannot leave a partial file."""
        if not self.enabled:
            return
        path = self.path_for(block_key(sources, targets, profile, self.namespace))
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"durations": result.durations, "distances": result.distances}
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, delete=False, encoding="utf-8", suffix=".tmp"
        ) as fh:
            json.dump(payload, fh)
            tmp = Path(fh.name)
        tmp.replace(path)
        self.writes += 1

    def clear(self) -> int:
        """Delete every cached block. Returns the number of files removed."""
        if not self.directory.exists():
            return 0
        removed = 0
        for path in self.directory.rglob("*.json"):
            path.unlink()
            removed += 1
        return removed

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "writes": self.writes}
