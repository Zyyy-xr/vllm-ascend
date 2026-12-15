# SPDX-License-Identifier: Apache-2.0
"""Process-shared per-key reservation for layerwise Mooncake PUT sessions.

Mooncake refuses to open a second PUT session for an already committed object,
and the aborted session can leave that object unusable for readers.  Pool keys
are content-addressed and intentionally carry no DP rank, so two DP workers
that process the same shared prefix can race between the ``exists`` probe and
``batch_put_session_start``.

All workers of one serving instance run in the same container and share
``/dev/shm``.  A tiny SQLite database on tmpfs gives them an atomic, crash-safe
(TTL-based) reserve/release primitive: only the first worker to reserve a key
may open its PUT session; the others skip the write and let that owner commit.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
import zlib
from pathlib import Path

_DEFAULT_DIR = os.environ.get("VLLM_ASCEND_PUT_RESERVATION_DIR", "/dev/shm")
_DEFAULT_TTL_S = float(os.environ.get("VLLM_ASCEND_PUT_RESERVATION_TTL_S", "180"))
_SQL_CHUNK = 400


def put_reservation_namespace(vllm_config: object) -> str | None:
    """Return the shared reservation namespace, or None when disabled."""
    if os.environ.get("VLLM_ASCEND_PUT_RESERVATION", "1") == "0":
        return None
    parallel = getattr(vllm_config, "parallel_config", None)
    dp_size = int(getattr(parallel, "data_parallel_size", 1) or 1)
    if dp_size <= 1:
        return None
    model = getattr(getattr(vllm_config, "model_config", None), "model", "")
    return "|".join(
        [
            str(model),
            f"dp={dp_size}",
            os.environ.get("VLLM_ASCEND_PUT_RESERVATION_NS", ""),
        ]
    )


def _chunks(items: list[str], size: int = _SQL_CHUNK):
    for start in range(0, len(items), size):
        yield items[start : start + size]


class PutReservationStore:
    """A process-shared, TTL-recoverable set of in-flight PUT keys."""

    def __init__(self, namespace: str, directory: str | None = None, ttl_s: float | None = None) -> None:
        self.ttl_s = _DEFAULT_TTL_S if ttl_s is None else float(ttl_s)
        directory = directory or _DEFAULT_DIR
        Path(directory).mkdir(parents=True, exist_ok=True)
        token = f"{zlib.crc32(namespace.encode('utf-8')) & 0xFFFFFFFF:08x}"
        self.path = os.path.join(directory, f"vllm_ascend_put_reservation_{token}.db")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.path, timeout=10.0, isolation_level=None, check_same_thread=False
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS reservations (key TEXT PRIMARY KEY, ts REAL NOT NULL)"
        )

    def _select_existing(self, keys: list[str]) -> set[str]:
        existing: set[str] = set()
        for chunk in _chunks(keys):
            placeholders = ",".join("?" for _ in chunk)
            existing.update(
                row[0]
                for row in self._conn.execute(
                    f"SELECT key FROM reservations WHERE key IN ({placeholders})", chunk
                )
            )
        return existing

    def reserve(self, keys: list[str]) -> list[str]:
        keys = list(dict.fromkeys(keys))
        if not keys:
            return []
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "DELETE FROM reservations WHERE ts < ?", (now - self.ttl_s,)
                )
                existing = self._select_existing(keys)
                granted = [key for key in keys if key not in existing]
                for chunk in _chunks(granted):
                    self._conn.executemany(
                        "INSERT OR IGNORE INTO reservations(key, ts) VALUES (?, ?)",
                        [(key, now) for key in chunk],
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return granted

    def release(self, keys: list[str]) -> None:
        keys = list(dict.fromkeys(keys))
        if not keys:
            return
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for chunk in _chunks(keys):
                    placeholders = ",".join("?" for _ in chunk)
                    self._conn.execute(
                        f"DELETE FROM reservations WHERE key IN ({placeholders})", chunk
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def reserved(self, keys: list[str]) -> set[str]:
        with self._lock:
            return self._select_existing(list(keys))

    def close(self) -> None:
        with self._lock:
            self._conn.close()
