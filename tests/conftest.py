"""Pytest configuration supporting deterministic opt-in CI test sharding."""

from __future__ import annotations

import os
import sys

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


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Emit concise uncaptured GitHub Actions annotations on test failures/errors."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    reports = [
        *terminalreporter.stats.get("failed", []),
        *terminalreporter.stats.get("error", []),
    ]
    out = sys.__stdout__ or sys.stdout
    for rep in reports:
        path_str, lineno, _ = rep.location
        line_num = (lineno + 1) if lineno is not None else 1
        lines = [
            ln.strip()
            for ln in str(getattr(rep, "longreprtext", "")).splitlines()
            if ln.strip()
        ]
        e_lines = [ln for ln in lines if ln.startswith("E ")]
        tail = lines[-1] if lines else "failed"
        detail = " | ".join([*e_lines[:4], tail]) if e_lines else tail
        safe_msg = (
            f"{rep.nodeid} | {detail}"
            .replace("%", "%25")
            .replace("\r", "")
            .replace("\n", " ")
        )
        print(f"::error file={path_str},line={line_num}::{safe_msg[:600]}", file=out, flush=True)
