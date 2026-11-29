"""Thermodynamic potentials (energy, entropy, Casimirs) and matrix-free derivatives."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ParamSpec, TypeVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from dgeneric.precision import as_f64, assert_float64

PyTree = Any
P = ParamSpec("P")
R = TypeVar("R")

PotentialFn = Callable[[Array, PyTree], Array]


def wrap_pytree_callable(fn: Callable[P, R]) -> Callable[P, R]:
    """Ensure a callable is a valid JAX PyTree leaf so raw ``jax.jit`` works seamlessly."""
    if isinstance(fn, (eqx.Module, jax.tree_util.Partial)):
        return fn
    if not callable(fn):
        raise TypeError(f"Expected a callable object, got {type(fn)!r}.")
    return cast(Callable[P, R], jax.tree_util.Partial(fn))  # type: ignore[no-untyped-call]


def _wrap_potential_tuple(fns: Sequence[PotentialFn]) -> tuple[PotentialFn, ...]:
    return tuple(wrap_pytree_callable(fn) for fn in fns)


def eval_scalar_potential(fn: PotentialFn, z: Array, params: PyTree = None, name: str = "potential") -> Array:
    """Evaluate a scalar potential strictly in float64 and validate shape ``()``."""
    assert_float64(z, name="z")
    if z.ndim != 1:
        raise ValueError(f"State vector z must be 1D, got shape {z.shape}.")
    if params is not None:
        assert_float64(params, name="params")
    raw = fn(z, params)
    assert_float64(raw, name=name)
    val = as_f64(raw)
    if val.shape != ():
        raise ValueError(f"{name} must return a scalar array of shape (), got shape {val.shape}.")
    return val


class ThermodynamicPotentials(eqx.Module):
    """Container for energy $E(z)$, entropy $S(z)$, and optional Casimir invariants $C_k(z)$.

    All potentials accept a flat 1D ``float64`` vector ``z`` of shape ``(N,)`` and an optional
    ``params`` PyTree, returning a scalar ``float64`` array of shape ``()``.
    """

    energy_fn: PotentialFn = eqx.field(converter=wrap_pytree_callable)
    entropy_fn: PotentialFn = eqx.field(converter=wrap_pytree_callable)
    casimir_fns: tuple[PotentialFn, ...] = eqx.field(
        default=(),
        converter=_wrap_potential_tuple,
    )

    def energy(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate total energy $E(z, \\theta)$."""
        return eval_scalar_potential(self.energy_fn, z, params, name="energy")

    def entropy(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate total entropy $S(z, \\theta)$."""
        return eval_scalar_potential(self.entropy_fn, z, params, name="entropy")

    def casimirs(self, z: Array, params: PyTree = None) -> tuple[Array, ...]:
        """Evaluate all registered Casimir invariants $(C_1(z, \\theta), \\dots, C_K(z, \\theta))$."""
        return tuple(
            eval_scalar_potential(fn, z, params, name=f"casimir[{idx}]")
            for idx, fn in enumerate(self.casimir_fns)
        )

    def grad_energy(self, z: Array, params: PyTree = None) -> Array:
        """Compute exact gradient $\\nabla_z E(z, \\theta)$ in ``float64``."""
        assert_float64(z, name="z")
        g: Array = jax.grad(lambda x: self.energy(x, params))(z)
        return assert_float64(g, name="grad_energy")

    def grad_entropy(self, z: Array, params: PyTree = None) -> Array:
        """Compute exact gradient $\\nabla_z S(z, \\theta)$ in ``float64``."""
        assert_float64(z, name="z")
        g: Array = jax.grad(lambda x: self.entropy(x, params))(z)
        return assert_float64(g, name="grad_entropy")

    def grad_casimirs(self, z: Array, params: PyTree = None) -> tuple[Array, ...]:
        """Compute exact gradients $(\\nabla_z C_1, \\dots, \\nabla_z C_K)$ in ``float64``."""
        assert_float64(z, name="z")
        grads: list[Array] = []
        for idx, fn in enumerate(self.casimir_fns):
            g: Array = jax.grad(
                lambda x, _fn=fn, _idx=idx: eval_scalar_potential(
                    _fn, x, params, name=f"casimir[{_idx}]"
                )
            )(z)
            grads.append(assert_float64(g, name=f"grad_casimir[{idx}]"))
        return tuple(grads)

    def hessian_energy_vp(self, z: Array, v: Array, params: PyTree = None) -> Array:
        """Compute matrix-free Hessian-vector product $\\nabla_z^2 E(z, \\theta)\\,v$ via forward-over-reverse AD."""
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        if z.shape != v.shape or z.ndim != 1:
            raise ValueError(
                f"z and v must be matching 1D vectors, got shapes {z.shape} and {v.shape}."
            )
        _, hvp = jax.jvp(lambda x: self.grad_energy(x, params), (z,), (v,))
        return assert_float64(jnp.asarray(hvp, dtype=jnp.float64), name="hessian_energy_vp")

    def hessian_entropy_vp(self, z: Array, v: Array, params: PyTree = None) -> Array:
        """Compute matrix-free Hessian-vector product $\\nabla_z^2 S(z, \\theta)\\,v$ via forward-over-reverse AD."""
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        if z.shape != v.shape or z.ndim != 1:
            raise ValueError(
                f"z and v must be matching 1D vectors, got shapes {z.shape} and {v.shape}."
            )
        _, hvp = jax.jvp(lambda x: self.grad_entropy(x, params), (z,), (v,))
        return assert_float64(jnp.asarray(hvp, dtype=jnp.float64), name="hessian_entropy_vp")
