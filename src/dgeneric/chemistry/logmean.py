"""Smooth, Taylor-stabilized logarithmic mean for GENERIC chemical kinetics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from dgeneric.precision import as_f64, assert_float64

_SCALED_LOG_LIMIT = 300.0
_TAYLOR_THRESHOLD = 0.12

# Exact rational Taylor coefficients of tanh(x) / x = sum_{n>=0} c_n x^{2n}
_TAYLOR_COEFFS: tuple[float, ...] = (
    1.0,
    -1.0 / 3.0,
    2.0 / 15.0,
    -17.0 / 315.0,
    62.0 / 2835.0,
    -1382.0 / 155925.0,
    21844.0 / 6081075.0,
    -929569.0 / 638512875.0,
    6404582.0 / 10854718875.0,
    -443861162.0 / 1856156927625.0,
)


def log_mean(a: ArrayLike, b: ArrayLike) -> Array:
    """Evaluate the smooth C^infinity stabilized logarithmic mean Lambda(a, b).

    Computes
        Lambda(a, b) = (a - b) / (ln a - ln b) = ((a + b) / 2) * (tanh(x) / x)
    where x = 0.5 * ln(b / a). For |x| < 0.12 (including |x| < 1e-3, where terms
    above x^6 vanish below float64 machine precision), tanh(x) / x is evaluated
    via its 18th-order even Taylor polynomial
        1 - x^2 / 3 + 2 x^4 / 15 - 17 x^6 / 315 + ...
    guaranteeing < 1e-15 value accuracy and smooth, cancellation-free 1st and
    2nd JAX derivatives across both a == b and the Taylor switch boundary.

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

    # x_diff never overflows/underflows in AD; x_scaled removes ln(b) - ln(a)
    # cancellation at large magnitudes using double-where masking before division.
    x_diff = 0.5 * (jnp.log(safe_b) - jnp.log(safe_a))
    use_scaled = jnp.abs(x_diff) < _SCALED_LOG_LIMIT
    scale = jax.lax.stop_gradient(jnp.maximum(safe_a, safe_b))
    safe_scale = jnp.where(use_scaled, scale, 1.0)
    div_a = jnp.where(use_scaled, safe_a, 1.0) / safe_scale
    div_b = jnp.where(use_scaled, safe_b, 1.0) / safe_scale
    x_scaled = 0.5 * (jnp.log(div_b) - jnp.log(div_a))
    x_best = jnp.where(use_scaled, x_scaled, x_diff)
    x = x_diff + jax.lax.stop_gradient(x_best - x_diff)

    small = jnp.abs(x) < _TAYLOR_THRESHOLD
    safe_x = jnp.where(small, 1.0, x)
    x2 = x * x
    taylor = jnp.asarray(_TAYLOR_COEFFS[-1], dtype=jnp.float64)
    for coeff in reversed(_TAYLOR_COEFFS[:-1]):
        taylor = coeff + x2 * taylor
    exact = jnp.tanh(safe_x) / safe_x
    factor = jnp.where(small, taylor, exact)

    # Split 0.5 * a + 0.5 * b to prevent overflow when a and b are near float64 max.
    pos_val = (0.5 * safe_a + 0.5 * safe_b) * factor
    return jnp.where(both_pos, pos_val, jnp.where(zero_boundary, 0.0, jnp.nan))
