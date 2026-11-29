"""Unit tests for ThermodynamicPotentials gradients, HVPs, Casimirs, and float64 guards."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.precision import PrecisionError, as_f64


class LearnableEnergy(eqx.Module):
    stiffness: jax.Array

    def __call__(self, z: jax.Array, _params: object) -> jax.Array:
        return 0.5 * jnp.sum(self.stiffness * (z**2)) + 0.25 * jnp.sum(z**4)


def test_potentials_grads_casimirs_and_hvps() -> None:
    def energy_fn(z: jax.Array, params: dict[str, jax.Array]) -> jax.Array:
        k = params["k"]
        return 0.5 * k * (z[0] ** 2 + z[1] ** 2) + z[2]

    def entropy_fn(z: jax.Array, _params: object) -> jax.Array:
        return jnp.log(z[2])

    def casimir_1(z: jax.Array, _params: object) -> jax.Array:
        return z[0] + 2.0 * z[1]

    def casimir_2(z: jax.Array, _params: object) -> jax.Array:
        return jnp.sum(z**2)

    pots = ThermodynamicPotentials(
        energy_fn=energy_fn,
        entropy_fn=entropy_fn,
        casimir_fns=(casimir_1, casimir_2),
    )

    z = as_f64([2.0, -3.0, 4.0])
    params = {"k": as_f64(3.0)}
    v = as_f64([0.5, -1.5, 2.0])

    e_val = jax.jit(pots.energy)(z, params)
    s_val = jax.jit(pots.entropy)(z, params)
    c_vals = jax.jit(pots.casimirs)(z, params)

    assert jnp.isclose(e_val, 0.5 * 3.0 * (4.0 + 9.0) + 4.0, atol=1e-15)
    assert jnp.isclose(s_val, jnp.log(as_f64(4.0)), atol=1e-15)
    assert len(c_vals) == 2
    assert jnp.isclose(c_vals[0], -4.0, atol=1e-15)
    assert jnp.isclose(c_vals[1], 29.0, atol=1e-15)

    ge = jax.jit(pots.grad_energy)(z, params)
    gs = jax.jit(pots.grad_entropy)(z, params)
    gcs = jax.jit(pots.grad_casimirs)(z, params)

    assert jnp.allclose(ge, as_f64([6.0, -9.0, 1.0]), atol=1e-15)
    assert jnp.allclose(gs, as_f64([0.0, 0.0, 0.25]), atol=1e-15)
    assert jnp.allclose(gcs[0], as_f64([1.0, 2.0, 0.0]), atol=1e-15)
    assert jnp.allclose(gcs[1], 2.0 * z, atol=1e-15)

    he_v = jax.jit(pots.hessian_energy_vp)(z, v, params)
    hs_v = jax.jit(pots.hessian_entropy_vp)(z, v, params)

    assert jnp.allclose(he_v, as_f64([3.0 * 0.5, 3.0 * (-1.5), 0.0]), atol=1e-15)
    assert jnp.allclose(hs_v, as_f64([0.0, 0.0, -2.0 / 16.0]), atol=1e-15)


def test_equinox_module_potential_differentiability() -> None:
    mod_e = LearnableEnergy(stiffness=as_f64([2.0, 5.0]))
    pots = ThermodynamicPotentials(
        energy_fn=mod_e,
        entropy_fn=lambda _z, _p: as_f64(0.0),
    )
    z = as_f64([1.5, -0.5])

    @jax.jit
    def loss_fn(p_mod: ThermodynamicPotentials) -> jax.Array:
        return jnp.sum(p_mod.grad_energy(z) ** 2)

    grad_mod = jax.grad(loss_fn)(pots)
    assert isinstance(grad_mod.energy_fn, LearnableEnergy)
    # ge = stiffness * z + z^3; d/d(stiffness_i) (ge_i^2) = 2 * ge_i * z_i
    ge_expected = as_f64([2.0, 5.0]) * z + z**3
    expected_d_stiff = 2.0 * ge_expected * z
    assert jnp.allclose(grad_mod.energy_fn.stiffness, expected_d_stiff, atol=1e-14)


def test_potentials_precision_and_shape_guards() -> None:
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: jnp.sum(z**2),
        entropy_fn=lambda z, _p: z,  # wrong non-scalar return shape!
    )
    with pytest.raises(PrecisionError, match="float32"):
        pots.energy(jnp.ones(2, dtype=jnp.float32))

    with pytest.raises(ValueError, match="scalar"):
        pots.entropy(as_f64([1.0, 2.0]))
