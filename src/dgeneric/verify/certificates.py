"""Reproducible verification certificates with provenance and tamper-evident digests."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jax

import dgeneric
from dgeneric.precision import verify_x64_active
from dgeneric.verify.auditor import AuditReport

__all__ = [
    "Certificate",
    "CertificateError",
    "collect_environment_provenance",
    "load_certificate",
    "save_certificate",
]

_SCHEMA_VERSION = "dgeneric.certificate.v1"
_NONFINITE_MAP: dict[str, float] = {
    "NaN": float("nan"),
    "Infinity": float("inf"),
    "-Infinity": float("-inf"),
}


class CertificateError(ValueError):
    """Raised when a certificate fails schema validation or digest verification."""


def _encode_float(value: float) -> float | str:
    """Encode a float as strict RFC-8259 JSON (tagging NaN/Inf safely)."""
    f = float(value)
    if math.isnan(f):
        return "NaN"
    if math.isinf(f):
        return "Infinity" if f > 0 else "-Infinity"
    return f


def _decode_float(value: Any, *, field_name: str) -> float:
    """Decode a float or tagged non-finite sentinel back into IEEE-754 float64."""
    if isinstance(value, bool):
        raise CertificateError(f"Expected numeric float for '{field_name}', got bool.")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value in _NONFINITE_MAP:
        return _NONFINITE_MAP[value]
    raise CertificateError(f"Invalid float encoding for '{field_name}': {value!r}.")


def _sanitize_json_value(value: Any) -> Any:
    """Recursively convert values into deterministic RFC-8259 JSON-safe primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _encode_float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    # NumPy / JAX scalar fallback
    if hasattr(value, "item") and callable(value.item):
        return _sanitize_json_value(value.item())
    return str(value)


def _detect_git_info(repo_path: str | Path | None = None) -> tuple[str, bool]:
    """Return ``(git_sha, is_dirty)`` for the repository containing ``repo_path``."""
    cwd = Path(repo_path) if repo_path is not None else Path.cwd()
    try:
        sha_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = sha_proc.stdout.strip()
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        dirty = bool(status_proc.stdout.strip())
        return sha, dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def collect_environment_provenance(
    repo_path: str | Path | None = None,
) -> dict[str, Any]:
    """Capture git SHA, hardware, Python, and JAX runtime metadata."""
    git_sha, git_dirty = _detect_git_info(repo_path)
    try:
        backend = str(jax.default_backend())
        devices = [f"{d.platform}:{d.device_kind}" for d in jax.devices()]
    except Exception:  # pragma: no cover - defensive fallback
        backend = "unknown"
        devices = []

    return {
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "dgeneric_version": str(dgeneric.__version__),
        "python_version": sys.version.split()[0],
        "jax_version": str(jax.__version__),
        "jax_x64_enabled": bool(verify_x64_active()),
        "hardware": {
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "cpu_count": os.cpu_count() or 0,
            "jax_backend": backend,
            "jax_devices": devices,
        },
    }


def _compute_digest(payload: Mapping[str, Any]) -> str:
    """Compute a canonical SHA-256 hex digest over the certificate payload."""
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class Certificate:
    """Tamper-evident scientific verification certificate for a dGENERIC audit."""

    name: str
    passed: bool
    raw_residuals: dict[str, float]
    tolerances: dict[str, float]
    checks: dict[str, bool]
    seeds: tuple[int, ...] = ()
    git_sha: str = "unknown"
    git_dirty: bool = False
    dgeneric_version: str = field(default_factory=lambda: str(dgeneric.__version__))
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    jax_version: str = field(default_factory=lambda: str(jax.__version__))
    jax_x64_enabled: bool = field(default_factory=verify_x64_active)
    hardware: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = _SCHEMA_VERSION
    sha256_digest: str = ""

    def __post_init__(self) -> None:
        normalized_residuals = {str(k): float(v) for k, v in self.raw_residuals.items()}
        normalized_tols = {str(k): float(v) for k, v in self.tolerances.items()}
        normalized_checks = {str(k): bool(v) for k, v in self.checks.items()}
        normalized_seeds = tuple(int(s) for s in self.seeds)
        object.__setattr__(self, "raw_residuals", normalized_residuals)
        object.__setattr__(self, "tolerances", normalized_tols)
        object.__setattr__(self, "checks", normalized_checks)
        object.__setattr__(self, "seeds", normalized_seeds)

        if not self.sha256_digest:
            digest = _compute_digest(self._payload_dict())
            object.__setattr__(self, "sha256_digest", digest)

    def _payload_dict(self) -> dict[str, Any]:
        """Return the canonical unsigned payload dictionary."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "passed": self.passed,
            "timestamp_utc": self.timestamp_utc,
            "git_sha": self.git_sha,
            "git_dirty": self.git_dirty,
            "dgeneric_version": self.dgeneric_version,
            "python_version": self.python_version,
            "jax_version": self.jax_version,
            "jax_x64_enabled": self.jax_x64_enabled,
            "hardware": _sanitize_json_value(self.hardware),
            "seeds": list(self.seeds),
            "checks": {k: bool(v) for k, v in sorted(self.checks.items())},
            "raw_residuals": {
                k: _encode_float(v) for k, v in sorted(self.raw_residuals.items())
            },
            "tolerances": {
                k: _encode_float(v) for k, v in sorted(self.tolerances.items())
            },
            "metadata": _sanitize_json_value(self.metadata),
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the full signed JSON-serializable dictionary."""
        payload = self._payload_dict()
        payload["sha256_digest"] = self.sha256_digest
        return payload

    def verify_digest(self) -> bool:
        """Return True iff the stored SHA-256 digest matches the payload."""
        return self.sha256_digest == _compute_digest(self._payload_dict())

    @classmethod
    def from_audit_report(
        cls,
        name: str,
        report: AuditReport,
        *,
        seeds: Sequence[int] = (),
        metadata: Mapping[str, Any] | None = None,
        repo_path: str | Path | None = None,
    ) -> Certificate:
        """Construct a provenance-stamped :class:`Certificate` from an :class:`AuditReport`."""
        prov = collect_environment_provenance(repo_path=repo_path)
        combined_meta: dict[str, Any] = {
            "audit_kind": report.kind,
            "audit_messages": list(report.messages),
            **report.metadata,
        }
        if metadata is not None:
            combined_meta.update(metadata)

        return cls(
            name=name,
            passed=report.passed,
            raw_residuals=dict(report.metrics),
            tolerances=dict(report.tolerances),
            checks=dict(report.checks),
            seeds=tuple(int(s) for s in seeds),
            git_sha=str(prov["git_sha"]),
            git_dirty=bool(prov["git_dirty"]),
            dgeneric_version=str(prov["dgeneric_version"]),
            python_version=str(prov["python_version"]),
            jax_version=str(prov["jax_version"]),
            jax_x64_enabled=bool(prov["jax_x64_enabled"]),
            hardware=dict(prov["hardware"]),
            metadata=combined_meta,
        )


def save_certificate(certificate: Certificate, path: str | Path) -> Path:
    """Persist a :class:`Certificate` to disk as strict RFC-8259 JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        certificate.to_dict(),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    out_path.write_text(serialized + "\n", encoding="utf-8")
    return out_path


def load_certificate(
    path: str | Path,
    *,
    verify_digest: bool = True,
) -> Certificate:
    """Load a :class:`Certificate` from JSON and optionally verify its SHA-256 digest."""
    in_path = Path(path)
    try:
        raw = json.loads(in_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CertificateError(f"Failed to read certificate JSON from {in_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise CertificateError("Certificate JSON root must be an object.")

    required_keys = (
        "schema_version",
        "name",
        "passed",
        "timestamp_utc",
        "git_sha",
        "git_dirty",
        "dgeneric_version",
        "python_version",
        "jax_version",
        "jax_x64_enabled",
        "hardware",
        "seeds",
        "checks",
        "raw_residuals",
        "tolerances",
        "metadata",
        "sha256_digest",
    )
    missing = [k for k in required_keys if k not in raw]
    if missing:
        raise CertificateError(f"Certificate missing required fields: {missing}.")

    if raw["schema_version"] != _SCHEMA_VERSION:
        raise CertificateError(
            f"Unsupported certificate schema_version {raw['schema_version']!r}; "
            f"expected {_SCHEMA_VERSION!r}."
        )

    if not isinstance(raw["raw_residuals"], dict) or not isinstance(raw["tolerances"], dict):
        raise CertificateError("Certificate raw_residuals and tolerances must be JSON objects.")
    if not isinstance(raw["checks"], dict) or not isinstance(raw["hardware"], dict):
        raise CertificateError("Certificate checks and hardware must be JSON objects.")
    if not isinstance(raw["metadata"], dict) or not isinstance(raw["seeds"], list):
        raise CertificateError("Certificate metadata must be an object and seeds must be a list.")

    residuals = {
        str(k): _decode_float(v, field_name=f"raw_residuals.{k}")
        for k, v in raw["raw_residuals"].items()
    }
    tolerances = {
        str(k): _decode_float(v, field_name=f"tolerances.{k}")
        for k, v in raw["tolerances"].items()
    }
    checks = {str(k): bool(v) for k, v in raw["checks"].items()}
    seeds = tuple(int(s) for s in raw["seeds"])

    cert = Certificate(
        name=str(raw["name"]),
        passed=bool(raw["passed"]),
        raw_residuals=residuals,
        tolerances=tolerances,
        checks=checks,
        seeds=seeds,
        git_sha=str(raw["git_sha"]),
        git_dirty=bool(raw["git_dirty"]),
        dgeneric_version=str(raw["dgeneric_version"]),
        python_version=str(raw["python_version"]),
        jax_version=str(raw["jax_version"]),
        jax_x64_enabled=bool(raw["jax_x64_enabled"]),
        hardware=dict(raw["hardware"]),
        timestamp_utc=str(raw["timestamp_utc"]),
        metadata=dict(raw["metadata"]),
        schema_version=str(raw["schema_version"]),
        sha256_digest=str(raw["sha256_digest"]),
    )

    if verify_digest and not cert.verify_digest():
        raise CertificateError(
            f"Certificate SHA-256 digest mismatch for '{cert.name}': "
            "file appears modified or corrupted."
        )

    return cert
