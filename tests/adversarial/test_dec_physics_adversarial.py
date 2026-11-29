"""Independent adversarial breaker tests for Phase 4B DEC continuum multiphysics.

Intentionally injects boundary-condition degeneracy hazards, charge-imbalanced Faradaic
stoichiometry, non-SPD/asymmetric conformation tensors, FENE-P extensibility violations,
unphysical thermodynamic parameters, and float32 states.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest

fluids_mod = pytest.importorskip("dgeneric.dec.fluids")
rt_mod = pytest.importorskip("dgeneric.dec.reactive_transport")
elec_mod = pytest.importorskip("dgeneric.dec.electrolyte")
mhd_mod = pytest.importorskip("dgeneric.dec.mhd")

from dgeneric.chemistry import (  # noqa: E402
    ButlerVolmerElectrode,
    IdealMixtureThermo,
    ReactionNetwork,
)
from dgeneric.dec import StaggeredDECComplex  # noqa: E402
from dgeneric.precision import PrecisionError  # noqa: E402
from dgeneric.verify.auditor import audit_system  # noqa: E402

CompressibleNavierStokes = fluids_mod.CompressibleNavierStokes
ViscoelasticFluid = fluids_mod.ViscoelasticFluid
spd_to_log_cholesky = fluids_mod.spd_to_log_cholesky
CahnHilliardCook = rt_mod.CahnHilliardCook
ReactiveTransport = rt_mod.ReactiveTransport
PNPElectrolyteCell = elec_mod.PNPElectrolyteCell
ResistiveMHD2D = mhd_mod.ResistiveMHD2D


def test_pnp_open_bc_never_silently_violates_first_law_degeneracy() -> None:
    """Adversarial breaker: PNPElectrolyteCell on bc='open' must EITHER reject bc='open'
    at construction with ValueError OR satisfy full Onsager degeneracy M g_E == 0 and
    noise energy orthogonality g_E^T B == 0 (never silently leak energy through open walls!).
    """
    dec_open = StaggeredDECComplex((8,), (0.25,), bc="open")
    th = IdealMixtureThermo(u0=[0.0, 0.0], s0=[100.0, 100.0], cv=[25.0, 25.0])
    try:
        pnp_open = PNPElectrolyteCell(
            dec_open,
            th,
            valences=[1.0, -1.0],
            diffusivities=[0.1, 0.1],
            permittivity=1.0,
            kappa_th=0.2,
            faraday=10.0,
        )
    except ValueError:
        return  # Cleanly rejected unsupported open BC

    sys_open = pnp_open.compile_port_system(stochastic=True)
    z0 = pnp_open.initial_state(jnp.ones((8, 2)), jnp.full((8,), 300.0))
    rep = audit_system(sys_open.base, z0[None, :])
    rep.raise_if_failed()


def test_pnp_rejects_charge_imbalanced_or_reversed_faradaic_stoichiometry() -> None:
    """Adversarial breaker: PNPElectrolyteCell must validate Faradaic electron balance
    sum(valences * stoich) == -n_electrons on left/right electrodes so Butler-Volmer
    current and Nernst open-circuit equilibrium cannot silently be corrupted by 4x-9x!
    """
    dec_ref = StaggeredDECComplex((6,), (0.2,), bc="reflective")
    th = IdealMixtureThermo(u0=[0.0, 0.0], s0=[100.0, 100.0], cv=[25.0, 25.0])

    # 1. Reversed stoichiometry: sum(z * nu) = (+1)(+1) + (-1)(-1) = +2 != -1
    elec_rev = ButlerVolmerElectrode(
        thermo=th, stoich=[1.0, -1.0], exchange_current_density=1.0, alpha=0.5, n_electrons=1, faraday=10.0
    )
    with pytest.raises(ValueError):
        PNPElectrolyteCell(
            dec_ref,
            th,
            valences=[1.0, -1.0],
            diffusivities=[0.1, 0.1],
            permittivity=1.0,
            faraday=10.0,
            left_electrode=elec_rev,
            right_electrode=elec_rev,
        )

    # 2. Charge-imbalanced stoichiometry: sum(z * nu) = (+2)(-1) + (-1)(+1) = -3 != -1
    elec_imb = ButlerVolmerElectrode(
        thermo=th, stoich=[-1.0, 1.0], exchange_current_density=1.0, alpha=0.5, n_electrons=1, faraday=10.0
    )
    with pytest.raises(ValueError):
        PNPElectrolyteCell(
            dec_ref,
            th,
            valences=[2.0, -1.0],
            diffusivities=[0.1, 0.1],
            permittivity=1.0,
            faraday=10.0,
            left_electrode=elec_imb,
            right_electrode=elec_imb,
        )


def test_dec_physics_strict_domain_spd_extensibility_and_float64_guards() -> None:
    """Verify strict rejection of non-SPD/asymmetric tensors, FENE-P extensibility breaches,
    unphysical fluid parameters, non-detailed-balanced networks, and float32 arrays.
    """
    # 1. spd_to_log_cholesky rejects indefinite & asymmetric 2x2 matrices
    with pytest.raises(ValueError):
        spd_to_log_cholesky(jnp.array([[1.0, 2.0], [2.0, 1.0]], dtype=jnp.float64))
    with pytest.raises(ValueError):
        spd_to_log_cholesky(jnp.array([[2.0, 0.5], [0.1, 2.0]], dtype=jnp.float64))

    # 2. FENE-P rejects initial conformation violating tr(C) - 2 < b_fene
    dec2 = StaggeredDECComplex((4, 4), (0.5, 0.5), bc="periodic")
    ve_fp = ViscoelasticFluid(dec2, model="fene_p", b_fene=3.0)
    c_over = jnp.broadcast_to(jnp.array([[3.0, 0.0], [0.0, 3.0]], dtype=jnp.float64), (4, 4, 2, 2))
    with pytest.raises(ValueError):
        ve_fp.initial_state((jnp.zeros((4, 4)), jnp.zeros((4, 4))), c_over, jnp.ones((4, 4)))

    # 3. CompressibleNavierStokes rejects gamma <= 1, open BC, negative rho, and float32
    with pytest.raises(ValueError):
        CompressibleNavierStokes(dec2, gamma=1.0)
    with pytest.raises(ValueError):
        CompressibleNavierStokes(StaggeredDECComplex((4,), (0.5,), bc="open"))
    ns = CompressibleNavierStokes(dec2)
    with pytest.raises(ValueError):
        ns.initial_state(-jnp.ones((4, 4)), (jnp.zeros((4, 4)), jnp.zeros((4, 4))), jnp.ones((4, 4)))
    with pytest.raises(PrecisionError):
        ns.initial_state(
            jnp.ones((4, 4), dtype=jnp.float32),
            (jnp.zeros((4, 4)), jnp.zeros((4, 4))),
            jnp.ones((4, 4)),
        )

    # 4. ResistiveMHD2D rejects non-2D complexes and gamma <= 1
    with pytest.raises(ValueError):
        ResistiveMHD2D(StaggeredDECComplex((4,), (0.5,), bc="periodic"))
    with pytest.raises(ValueError):
        ResistiveMHD2D(dec2, gamma=0.9)

    # 5. ReactiveTransport rejects open-chemostat non-detailed-balanced ReactionNetwork
    th = IdealMixtureThermo(u0=[0.0, 0.0, 0.0], s0=[100.0, 100.0, 100.0], cv=[25.0, 25.0, 25.0])
    net_open = ReactionNetwork.from_equations(
        ["A <-> B", "B <-> C", "C <-> A"],
        species=["A", "B", "C"],
        thermo=th,
        k_forward=[1.0, 1.0, 1.0],
        k_reverse=[1.0, 1.0, 5.0],
        allow_open_chemostat=True,
    )
    with pytest.raises(ValueError):
        ReactiveTransport(StaggeredDECComplex((4,), (0.25,), bc="periodic"), net_open, diffusivities=0.1)

    # 6. CahnHilliardCook rejects open BC and non-positive temperature
    with pytest.raises(ValueError):
        CahnHilliardCook(StaggeredDECComplex((4,), (0.25,), bc="open"))
    chc = CahnHilliardCook(StaggeredDECComplex((4,), (0.25,), bc="periodic"))
    with pytest.raises(ValueError):
        chc.initial_state(jnp.zeros((4,)), jnp.array([1.0, -0.1, 1.0, 1.0], dtype=jnp.float64))
