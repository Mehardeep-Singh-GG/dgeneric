"""Pytest configuration supporting deterministic opt-in CI test sharding."""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Optionally select one deterministic round-robin shard via env vars.

    Activated only when ``DG_CI_NUM_SHARDS`` or ``DG_CI_SHARD`` is set; normal
    local ``pytest`` invocations run the full suite unchanged.
    """
    raw_total = os.environ.get("DG_CI_NUM_SHARDS")
    raw_idx = os.environ.get("DG_CI_SHARD")
    if raw_total is None and raw_idx is None:
        return
    if raw_total is None or raw_idx is None:
        raise ValueError("Both DG_CI_NUM_SHARDS and DG_CI_SHARD must be set together.")

    total = int(raw_total)
    idx = int(raw_idx)
    if total < 1 or not (0 <= idx < total):
        raise ValueError(
            f"Invalid shard configuration: DG_CI_NUM_SHARDS={total}, DG_CI_SHARD={idx}."
        )

    ordered = sorted(items, key=lambda item: item.nodeid)
    items[:] = [item for i, item in enumerate(ordered) if i % total == idx]
