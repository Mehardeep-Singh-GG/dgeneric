"""Smooth, Taylor-stabilized logarithmic mean for GENERIC chemical kinetics."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from dgeneric.precision import as_f64, assert_float64

_LOG_RATIO_MIN = 1e-290
_LOG_RATIO_MAX = 1e290
_TAYLOR_THRESHOLD = 1e-3


def log_mean(a: ArrayLike, b: ArrayLike) -> Array:
    """Evaluate the smooth C^infinity stabilized logarithmic mean Lambda(a, b).

    Computes
        Lambda(a, b) = (a - b) / (ln a - ln b) = ((a + b) / 2) * (tanh(x) / x)
    where x = 0.5 * ln(b / a). For |x| < 1e-3, tanh(x) / x is replaced by its
    even 6th-order Taylor polynomial
        1 - x^2 / 3 + 2 * x^4 / 15 - 17 * x^6 / 315,
    which matches tanh(x) / x to < 1e-25 and guarantees smooth, finite JAX
    derivatives of arbitrary order at a == b.

    Boundary behavior:
        - If a > 0 and b > 0: strictly positive smooth float64 result.
        - If a == 0 and b >= 0 (or b == 0 and a >= 0): returns 0.0 (continuous limit).
        - If a < 0 or b < 0: returns NaN.
    """
    assert_float64((a, b), name="log_mean_inputs")
    a_f = as_f64(a)
    b_f = as_f64(b)

    both_pos = (a_f > 0.0) & (b_f > 0.0)
    zero_boundary = ((a_f == 0.0) & (b_f >= 0.0)) | ((b_f == 0.0) & (a_f >= 0.0))

    # Safe positive surrogates keep inactive jnp.where branches NaN-free under jax.grad.
    safe_a = jnp.where(both_pos, a_f, 1.0)
    safe_b = jnp.where(both_pos, b_f, 1.0)

    # Prefer ln(b / a) in normal dynamic range to avoid ln(b) - ln(a) cancellation
    # at large scales, falling back to ln(b) - ln(a) at extreme ratios.
    ratio = safe_b / safe_a
    ratio_ok = (ratio > _LOG_RATIO_MIN) & (ratio < _LOG_RATIO_MAX)
    safe_ratio = jnp.where(ratio_ok, ratio, 1.0)
    x_div = 0.5 * jnp.log(safe_ratio)
    x_diff = 0.5 * (jnp.log(safe_b) - jnp.log(safe_a))
    x = jnp.where(ratio_ok, x_div, x_diff)

    small = jnp.abs(x) < _TAYLOR_THRESHOLD
    safe_x = jnp.where(small, 1.0, x)
    x2 = x * x
    taylor = 1.0 + x2 * (-1.0 / 3.0 + x2 * (2.0 / 15.0 - x2 * (17.0 / 315.0)))
    exact = jnp.tanh(safe_x) / safe_x
    factor = jnp.where(small, taylor, exact)

    # Split 0.5 * a + 0.5 * b to prevent overflow when a and b are near float64 max.
    pos_val = (0.5 * safe_a + 0.5 * safe_b) * factor
    return jnp.where(both_pos, pos_val, jnp.where(zero_boundary, 0.0, jnp.nan))
