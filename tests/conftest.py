"""Pytest configuration supporting deterministic opt-in CI test sharding."""

from __future__ import annotations

import os
from collections.abc import Generator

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


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[object]
) -> Generator[None, pytest.TestReport, None]:
    """Emit concise GitHub Actions error annotations on test failures."""
    del call
    outcome = yield
    rep = outcome.get_result()
    if os.environ.get("GITHUB_ACTIONS") == "true" and rep.when == "call" and rep.failed:
        path_str, lineno, _ = item.location
        line_num = (lineno + 1) if lineno is not None else 1
        msg = str(rep.longreprtext).splitlines()[-1] if hasattr(rep, "longreprtext") else "failed"
        safe_msg = f"{item.nodeid} - {msg}".replace("%", "%25").replace("\r", "").replace("\n", " ")
        print(f"::error file={path_str},line={line_num}::{safe_msg[:300]}")
