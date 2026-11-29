"""Unit and Hypothesis property tests for StateSpace PyTree <-> flat float64 mappings."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dgeneric.core.state import StateSpace
from dgeneric.precision import PrecisionError, as_f64


class SampleSubState(eqx.Module):
    q: jax.Array
    p: jax.Array


def test_vector_state_space_basics() -> None:
    sp = StateSpace.vector(
        dim=4,
        positive_mask=[True, True, False, False],
        slices={"c": slice(0, 2), "v": slice(2, 4)},
    )
    assert sp.dim == 4
    assert sp.positive_mask.dtype == jnp.bool_
    assert list(sp.positive_mask.tolist()) == [True, True, False, False]
    assert sp.slices["c"] == slice(0, 2)

    z = as_f64([1.5, 2.5, -0.5, 0.25])
    flat = sp.flatten(z)
    assert flat.dtype == jnp.float64
    assert jnp.array_equal(flat, z)
    assert jnp.array_equal(sp.unflatten(flat), z)


def test_from_pytree_nested_and_positive_paths() -> None:
    template = {
        "fluid": {"rho": jnp.ones((2, 2)), "mom": (jnp.zeros((2, 2)), jnp.zeros((2, 2)))},
        "chem": {"c": jnp.ones((3,)), "T": 300.0},
    }
    sp = StateSpace.from_pytree(
        template,
        positive_paths=("fluid.rho", "['chem']['c']", "chem.T"),
    )
    assert sp.dim == 4 + 8 + 3 + 1
    # JAX flattens dict keys in sorted key order ('chem' < 'fluid', 'T' < 'c', 'mom' < 'rho')
    assert sp.slices["chem.T"] == slice(0, 1)
    assert sp.slices["chem.c"] == slice(1, 4)
    assert sp.slices["chem"] == slice(0, 4)
    assert sp.slices["fluid.mom"] == slice(4, 12)
    assert sp.slices["fluid.rho"] == slice(12, 16)
    assert sp.slices["fluid"] == slice(4, 16)

    expected_pos = [True] * 4 + [False] * 8 + [True] * 4
    assert list(sp.positive_mask.tolist()) == expected_pos

    state = {
        "fluid": {
            "rho": jnp.arange(1.0, 5.0).reshape(2, 2),
            "mom": (jnp.full((2, 2), -1.0), jnp.full((2, 2), 2.0)),
        },
        "chem": {"c": as_f64([0.1, 0.2, 0.7]), "T": as_f64(350.0)},
    }
    vec = jax.jit(lambda s, t: s.flatten(t))(sp, state)
    assert vec.shape == (16,)
    assert vec.dtype == jnp.float64
    assert jnp.array_equal(vec[sp.slices["fluid.rho"]], jnp.ravel(state["fluid"]["rho"]))
    assert jnp.array_equal(vec[sp.slices["chem.c"]], state["chem"]["c"])

    restored = jax.jit(lambda s, v: s.unflatten(v))(sp, vec)
    assert jnp.array_equal(restored["fluid"]["rho"], state["fluid"]["rho"])
    assert jnp.array_equal(restored["fluid"]["mom"][0], state["fluid"]["mom"][0])
    assert jnp.array_equal(restored["chem"]["c"], state["chem"]["c"])
    assert restored["chem"]["T"].shape == ()
    assert float(restored["chem"]["T"]) == 350.0


def test_equinox_module_pytree_and_grad() -> None:
    tmpl = SampleSubState(q=jnp.zeros(2), p=jnp.zeros(2))
    sp = StateSpace.from_pytree(tmpl)
    assert sp.dim == 4
    assert sp.slices["q"] == slice(0, 2)
    assert sp.slices["p"] == slice(2, 4)

    def energy_on_flat(vec: jax.Array) -> jax.Array:
        st_obj = sp.unflatten(vec)
        return 0.5 * (jnp.sum(st_obj.q**2) + jnp.sum(st_obj.p**2))

    z = as_f64([1.0, -2.0, 3.0, -4.0])
    g = jax.jit(jax.grad(energy_on_flat))(z)
    assert jnp.allclose(g, z, atol=1e-15)


def test_state_space_validation_and_float32_rejection() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        StateSpace.vector(0)

    with pytest.raises(TypeError, match="boolean"):
        StateSpace.vector(2, positive_mask=jnp.array([1.0, 0.0]))

    with pytest.raises(KeyError, match="Unknown positive_path"):
        StateSpace.from_pytree({"a": jnp.ones(2)}, positive_paths=("nonexistent",))

    sp = StateSpace.from_pytree({"a": jnp.ones(2), "b": jnp.ones(3)})
    with pytest.raises(PrecisionError, match="float32"):
        sp.flatten({"a": jnp.ones(2, dtype=jnp.float32), "b": jnp.ones(3)})

    with pytest.raises(PrecisionError, match="float32"):
        sp.unflatten(jnp.ones(5, dtype=jnp.float32))

    with pytest.raises(ValueError, match="shape"):
        sp.flatten({"a": jnp.ones(3), "b": jnp.ones(2)})


@given(
    vals=st.lists(
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=6,
        max_size=6,
    )
)
@settings(max_examples=40, deadline=None)
def test_property_pytree_bijection(vals: list[float]) -> None:
    sp = StateSpace.from_pytree(
        {"x": jnp.zeros((2, 2)), "y": jnp.zeros((2,))},
        positive_paths=("y",),
    )
    vec = as_f64(vals)
    tree = sp.unflatten(vec)
    roundtrip_vec = sp.flatten(tree)
    assert roundtrip_vec.dtype == jnp.float64
    assert jnp.array_equal(roundtrip_vec, vec)
