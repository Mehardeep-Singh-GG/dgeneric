"""Closed GENERIC, Generalized GENERIC (Mielke cosh/convex), and Open Port-GENERIC systems."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from dgeneric.core.operators import OnsagerOperator, PoissonOperator
from dgeneric.core.potentials import ThermodynamicPotentials, wrap_pytree_callable
from dgeneric.core.state import StateSpace
from dgeneric.precision import as_f64, assert_float64

PyTree = Any

DissipationPotentialFn = Callable[[Array, Array, PyTree], Array]
PortOperatorFn = Callable[[Array, PyTree, PyTree, Array, Array], Array]
PortScalarFn = Callable[[Array, PyTree, PyTree], Array]


def _zero_port_operator(
    z: Array,
    _u_ext: PyTree,
    _params: PyTree,
    _grad_e: Array,
    _grad_s: Array,
) -> Array:
    return jnp.zeros_like(z)


def _zero_port_scalar(_z: Array, _u_ext: PyTree, _params: PyTree) -> Array:
    return jnp.asarray(0.0, dtype=jnp.float64)


class GenericSystem(eqx.Module):
    """Closed two-generator GENERIC system $\\dot{z} = L(z)\\nabla E(z) + M(z)\\nabla S(z)$."""

    potentials: ThermodynamicPotentials
    poisson: PoissonOperator
    onsager: OnsagerOperator
    state_space: StateSpace

    def _validate_state(self, z: Array, params: PyTree) -> None:
        assert_float64(z, name="z")
        if z.shape != (self.state_space.dim,):
            raise ValueError(
                f"Expected state vector z of shape ({self.state_space.dim},), got {z.shape}."
            )
        if params is not None:
            assert_float64(params, name="params")

    def reversible_rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate reversible Hamiltonian/Poisson vector field $L(z; \\nabla S)\\nabla E(z)$."""
        self._validate_state(z, params)
        grad_e = self.potentials.grad_energy(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        out = self.poisson.mv(z, grad_e, params=params, grad_s=grad_s)
        return assert_float64(out, name="reversible_rhs")

    def irreversible_rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate irreversible dissipative Onsager vector field $M(z; \\nabla E)\\nabla S(z)$."""
        self._validate_state(z, params)
        grad_e = self.potentials.grad_energy(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        out = self.onsager.mv(z, grad_s, params=params, grad_e=grad_e)
        return assert_float64(out, name="irreversible_rhs")

    def rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate full GENERIC vector field $L(z)\\nabla E(z) + M(z)\\nabla S(z)$."""
        self._validate_state(z, params)
        grad_e = self.potentials.grad_energy(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        rev = self.poisson.mv(z, grad_e, params=params, grad_s=grad_s)
        irr = self.onsager.mv(z, grad_s, params=params, grad_e=grad_e)
        return assert_float64(rev + irr, name="rhs")

    def entropy_production_rate(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate internal entropy production rate $\\sigma_{\\text{int}} = \\nabla S^\\top M \\nabla S \\ge 0$."""
        self._validate_state(z, params)
        grad_e = self.potentials.grad_energy(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        m_gs = self.onsager.mv(z, grad_s, params=params, grad_e=grad_e)
        return assert_float64(jnp.dot(grad_s, m_gs), name="entropy_production_rate")


class GeneralizedGenericSystem(eqx.Module):
    """Generalized GENERIC system with convex dual dissipation potential $\\Psi^*(z, \\xi)$.

    Governed by $\\dot{z} = L(z)\\nabla E(z) + \\nabla_\\xi \\Psi^*(z, \\xi)\\big|_{\\xi = \\nabla S(z)}$.
    """

    potentials: ThermodynamicPotentials
    poisson: PoissonOperator
    dissipation_potential_fn: DissipationPotentialFn = eqx.field(converter=wrap_pytree_callable)
    state_space: StateSpace

    def _validate_state(self, z: Array, params: PyTree) -> None:
        assert_float64(z, name="z")
        if z.shape != (self.state_space.dim,):
            raise ValueError(
                f"Expected state vector z of shape ({self.state_space.dim},), got {z.shape}."
            )
        if params is not None:
            assert_float64(params, name="params")

    def dissipation_potential(self, z: Array, xi: Array, params: PyTree = None) -> Array:
        """Evaluate dual dissipation potential $\\Psi^*(z, \\xi; \\theta)$."""
        self._validate_state(z, params)
        assert_float64(xi, name="xi")
        if xi.ndim != 1:
            raise ValueError(f"Thermodynamic force xi must be 1D, got shape {xi.shape}.")
        raw = self.dissipation_potential_fn(z, xi, params)
        assert_float64(raw, name="dissipation_potential")
        val = as_f64(raw)
        if val.shape != ():
            raise ValueError(
                f"dissipation_potential_fn must return scalar shape (), got {val.shape}."
            )
        return val

    def grad_xi_dissipation(self, z: Array, xi: Array, params: PyTree = None) -> Array:
        """Compute thermodynamic flux $\\nabla_\\xi \\Psi^*(z, \\xi; \\theta)$."""
        self._validate_state(z, params)
        assert_float64(xi, name="xi")
        g: Array = jax.grad(lambda force: self.dissipation_potential(z, force, params))(xi)
        return assert_float64(g, name="grad_xi_dissipation")

    def reversible_rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate reversible vector field $L(z; \\nabla S)\\nabla E(z)$."""
        self._validate_state(z, params)
        grad_e = self.potentials.grad_energy(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        out = self.poisson.mv(z, grad_e, params=params, grad_s=grad_s)
        return assert_float64(out, name="reversible_rhs")

    def irreversible_rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate nonlinear irreversible flux $\\nabla_\\xi \\Psi^*(z, \\nabla S(z))$."""
        self._validate_state(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        out = self.grad_xi_dissipation(z, grad_s, params=params)
        if out.shape != z.shape:
            raise ValueError(
                f"grad_xi_dissipation at xi=grad_s returned shape {out.shape}, expected {z.shape}."
            )
        return assert_float64(out, name="irreversible_rhs")

    def rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate full Generalized GENERIC vector field."""
        self._validate_state(z, params)
        grad_e = self.potentials.grad_energy(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        rev = self.poisson.mv(z, grad_e, params=params, grad_s=grad_s)
        irr = self.grad_xi_dissipation(z, grad_s, params=params)
        return assert_float64(rev + irr, name="rhs")

    def entropy_production_rate(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate internal entropy production rate $\\nabla S^\\top \\nabla_\\xi \\Psi^*(z, \\nabla S) \\ge 0$."""
        self._validate_state(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        flux = self.grad_xi_dissipation(z, grad_s, params=params)
        return assert_float64(jnp.dot(grad_s, flux), name="entropy_production_rate")


class PortGenericSystem(eqx.Module):
    """Open Port-GENERIC system with certified boundary power and entropy-flux ports."""

    base: GenericSystem | GeneralizedGenericSystem
    port_operator_fn: PortOperatorFn = eqx.field(
        default=_zero_port_operator,
        converter=wrap_pytree_callable,
    )
    port_power_fn: PortScalarFn = eqx.field(
        default=_zero_port_scalar,
        converter=wrap_pytree_callable,
    )
    port_entropy_flux_fn: PortScalarFn = eqx.field(
        default=_zero_port_scalar,
        converter=wrap_pytree_callable,
    )

    @property
    def potentials(self) -> ThermodynamicPotentials:
        return self.base.potentials

    @property
    def poisson(self) -> PoissonOperator:
        return self.base.poisson

    @property
    def state_space(self) -> StateSpace:
        return self.base.state_space

    @property
    def onsager(self) -> OnsagerOperator:
        if isinstance(self.base, GenericSystem):
            return self.base.onsager
        raise AttributeError(
            "Underlying base system is a GeneralizedGenericSystem without a linear OnsagerOperator."
        )

    def _validate_state(self, z: Array, params: PyTree, u_ext: PyTree = None) -> None:
        assert_float64(z, name="z")
        if z.shape != (self.state_space.dim,):
            raise ValueError(
                f"Expected state vector z of shape ({self.state_space.dim},), got {z.shape}."
            )
        if params is not None:
            assert_float64(params, name="params")
        if u_ext is not None:
            assert_float64(u_ext, name="u_ext")

    def port_rhs(
        self,
        z: Array,
        u_ext: PyTree = None,
        params: PyTree = None,
        grad_e: Array | None = None,
        grad_s: Array | None = None,
    ) -> Array:
        """Evaluate boundary port vector field $G_{\\text{port}}(z, u_{\\text{ext}}; g_E, g_S)$."""
        self._validate_state(z, params, u_ext)
        if u_ext is None:
            return jnp.zeros_like(z)
        ge = self.potentials.grad_energy(z, params) if grad_e is None else as_f64(assert_float64(grad_e, name="grad_e"))
        gs = self.potentials.grad_entropy(z, params) if grad_s is None else as_f64(assert_float64(grad_s, name="grad_s"))
        raw = self.port_operator_fn(z, u_ext, params, ge, gs)
        assert_float64(raw, name="port_rhs")
        out = as_f64(raw)
        if out.shape != z.shape:
            raise ValueError(f"port_operator_fn must return shape {z.shape}, got {out.shape}.")
        return out

    def port_power(
        self,
        z: Array,
        u_ext: PyTree = None,
        params: PyTree = None,
    ) -> Array:
        """Evaluate external port power supply $P_{\\text{ext}}(z, u_{\\text{ext}})$."""
        self._validate_state(z, params, u_ext)
        if u_ext is None:
            return jnp.asarray(0.0, dtype=jnp.float64)
        raw = self.port_power_fn(z, u_ext, params)
        assert_float64(raw, name="port_power")
        val = as_f64(raw)
        if val.shape != ():
            raise ValueError(f"port_power_fn must return scalar shape (), got {val.shape}.")
        return val

    def port_entropy_flux(
        self,
        z: Array,
        u_ext: PyTree = None,
        params: PyTree = None,
    ) -> Array:
        """Evaluate external port entropy supply rate $\\Phi_{S,\\text{ext}}(z, u_{\\text{ext}})$."""
        self._validate_state(z, params, u_ext)
        if u_ext is None:
            return jnp.asarray(0.0, dtype=jnp.float64)
        raw = self.port_entropy_flux_fn(z, u_ext, params)
        assert_float64(raw, name="port_entropy_flux")
        val = as_f64(raw)
        if val.shape != ():
            raise ValueError(f"port_entropy_flux_fn must return scalar shape (), got {val.shape}.")
        return val

    def reversible_rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate internal reversible vector field."""
        return self.base.reversible_rhs(z, params=params)

    def irreversible_rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate internal irreversible vector field."""
        return self.base.irreversible_rhs(z, params=params)

    def rhs(
        self,
        z: Array,
        params: PyTree = None,
        u_ext: PyTree = None,
    ) -> Array:
        """Evaluate full open Port-GENERIC vector field."""
        self._validate_state(z, params, u_ext)
        if u_ext is None:
            return self.base.rhs(z, params=params)
        grad_e = self.potentials.grad_energy(z, params)
        grad_s = self.potentials.grad_entropy(z, params)
        rev = self.poisson.mv(z, grad_e, params=params, grad_s=grad_s)
        if isinstance(self.base, GenericSystem):
            irr = self.base.onsager.mv(z, grad_s, params=params, grad_e=grad_e)
        else:
            irr = self.base.grad_xi_dissipation(z, grad_s, params=params)
        port = self.port_rhs(z, u_ext=u_ext, params=params, grad_e=grad_e, grad_s=grad_s)
        return assert_float64(rev + irr + port, name="port_generic_rhs")

    def entropy_production_rate(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate strictly internal non-negative entropy production rate $\\Sigma_{\\text{int}} \\ge 0$."""
        return self.base.entropy_production_rate(z, params=params)
