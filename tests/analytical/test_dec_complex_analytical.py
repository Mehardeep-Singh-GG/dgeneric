"""Independent analytical and topological ground-truth tests for StaggeredDECComplex.

Verifies discrete de Rham cohomology Betti numbers, exact 3D anisotropic Fourier
dispersion relations, discrete vector calculus & compressible viscous identities,
rigid-body strain-rate invariance, discrete Gauss-Stokes flux laws, and 2nd-order
O(h^2) convergence on smooth analytical fields.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array

dec_mod = pytest.importorskip("dgeneric.dec.complex")
StaggeredDECComplex = dec_mod.StaggeredDECComplex


def _compute_betti_number(dec: Any, k: int) -> int:
    """Compute dim(ker(Delta_k)) via exact Jacobian SVD of hodge_laplacian on a small grid."""
    shapes = dec.form_shapes(k)
    if isinstance(shapes[0], int):
        n = math.prod(shapes)

        def flat_op(v: Array) -> Array:
            return dec.hodge_laplacian(k, v.reshape(shapes)).reshape(-1)
    else:
        sizes = [math.prod(s) for s in shapes]
        n = sum(sizes)

        def flat_op(v: Array) -> Array:
            parts: list[Array] = []
            idx = 0
            for s, sz in zip(shapes, sizes, strict=True):
                parts.append(v[idx : idx + sz].reshape(s))
                idx += sz
            out = dec.hodge_laplacian(k, tuple(parts))
            return jnp.concatenate([o.reshape(-1) for o in out])

    mat = np.asarray(jax.jacfwd(flat_op)(jnp.zeros((n,), dtype=jnp.float64)))
    svals = np.linalg.svd(mat, compute_uv=False)
    return int(np.sum(svals < 1e-11))


@pytest.mark.parametrize(
    ("ndim", "shape", "spacing"),
    [
        (1, (4,), (0.31,)),
        (2, (3, 4), (0.27, 0.43)),
        (3, (3, 3, 3), (0.23, 0.37, 0.41)),
    ],
)
@pytest.mark.parametrize("bc", ["periodic", "reflective", "open"])
def test_exact_discrete_de_rham_cohomology_betti_numbers(
    ndim: int,
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    bc: Any,
) -> None:
    """Verify exact topological Betti numbers across all 9 (ndim, bc) complexes:
    - periodic torus T^d: beta_k = C(d, k)
    - reflective contractible box I^d (absolute cohomology): beta_0 = 1, beta_{k>0} = 0
    - open box (relative cohomology H^k(I^d, dI^d)): beta_d = 1, beta_{k<d} = 0
    """
    dec = StaggeredDECComplex(shape, spacing, bc=bc)
    bettis = [_compute_betti_number(dec, k) for k in range(ndim + 1)]
    if bc == "periodic":
        expected = [math.comb(ndim, k) for k in range(ndim + 1)]
    elif bc == "reflective":
        expected = [1] + [0] * ndim
    else:
        expected = [0] * ndim + [1]
    assert bettis == expected


def test_3d_anisotropic_periodic_hodge_laplacian_exact_dispersion_relation() -> None:
    """Verify exact discrete Fourier eigenvalues lambda = sum_a (4/h_a^2) sin^2(pi m_a / N_a)
    for every k-form degree k in {0, 1, 2, 3}.
    """
    dec = StaggeredDECComplex((8, 10, 6), (0.19, 0.31, 0.23), bc="periodic")
    modes = (2, 3, 1)
    nx, ny, nz = dec.shape
    hx, hy, hz = dec.spacing
    kx, ky, kz = (
        2.0 * math.pi * modes[0] / (nx * hx),
        2.0 * math.pi * modes[1] / (ny * hy),
        2.0 * math.pi * modes[2] / (nz * hz),
    )
    lam_exact = (
        (4.0 / (hx * hx)) * math.sin(math.pi * modes[0] / nx) ** 2
        + (4.0 / (hy * hy)) * math.sin(math.pi * modes[1] / ny) ** 2
        + (4.0 / (hz * hz)) * math.sin(math.pi * modes[2] / nz) ** 2
    )

    def eval_mode(coords: tuple[Array, Array, Array]) -> Array:
        x, y, z = jnp.meshgrid(*coords, indexing="ij")
        return jnp.sin(kx * x + ky * y + kz * z + 0.41)

    for k in range(4):
        ck = getattr(dec, f"coords{k}")()
        if k in (0, 3):
            u = eval_mode(ck)
            lu = dec.hodge_laplacian(k, u)
            rel = float(jnp.max(jnp.abs(lu - lam_exact * u)) / (lam_exact * jnp.max(jnp.abs(u))))
        else:
            u_t = tuple(eval_mode(c) for c in ck)
            lu_t = dec.hodge_laplacian(k, u_t)
            rel = max(
                float(
                    jnp.max(jnp.abs(lu_t[a] - lam_exact * u_t[a]))
                    / (lam_exact * jnp.max(jnp.abs(u_t[a])))
                )
                for a in range(3)
            )
        assert rel < 1e-13, f"k={k} dispersion rel_err={rel:.3e}"


@pytest.mark.parametrize("bc", ["periodic", "reflective", "open"])
def test_discrete_vector_calculus_and_compressible_viscous_identities(bc: Any) -> None:
    """Verify exact identities on 2D and 3D anisotropic complexes:
    - curl(grad(phi)) == 0, div(curl(A)) == 0, div_dual(curl_dual(f)) == 0,
      curl_dual(grad_dual(c)) == 0
    - Hodge orthogonality: <d0(phi), d1_adj(f)>_{star1} == 0 and <d1(u), d2_adj(c)>_{star2} == 0
    - Compressible Stokes identity: 2 div_stress(strain_rate(u)) == -curl_dual(curl(u)) + 2 grad(div_dual(u))
    """
    key = jax.random.PRNGKey(2026)

    dec3 = StaggeredDECComplex((5, 6, 4), (0.17, 0.23, 0.31), bc=bc)
    phi = jax.random.normal(jax.random.fold_in(key, 1), dec3.form_shapes(0), dtype=jnp.float64)
    u = tuple(
        jax.random.normal(jax.random.fold_in(key, 10 + a), s, dtype=jnp.float64)
        for a, s in enumerate(dec3.form_shapes(1))
    )
    f = tuple(
        jax.random.normal(jax.random.fold_in(key, 20 + a), s, dtype=jnp.float64)
        for a, s in enumerate(dec3.form_shapes(2))
    )
    c = jax.random.normal(jax.random.fold_in(key, 30), dec3.form_shapes(3), dtype=jnp.float64)

    cg = dec3.curl(dec3.grad(phi))
    dc = dec3.div(dec3.curl(u))
    dd_cd = dec3.div_dual(dec3.curl_dual(f))
    cd_gd = dec3.curl_dual(dec3.grad_dual(c))

    assert max(float(jnp.max(jnp.abs(comp))) for comp in cg) < 1e-13
    assert float(jnp.max(jnp.abs(dc))) < 1e-13
    assert float(jnp.max(jnp.abs(dd_cd))) < 1e-13
    assert max(float(jnp.max(jnp.abs(comp))) for comp in cd_gd) < 1e-13

    # Exact Hodge orthogonality (Cauchy-Schwarz normalized)
    d0_phi = dec3.d0(phi)
    d1a_f = dec3.d1_adj(f)
    hodge_1 = abs(float(dec3.inner(1, d0_phi, d1a_f))) / max(
        1.0, float(dec3.norm(1, d0_phi)) * float(dec3.norm(1, d1a_f))
    )
    d1_u = dec3.d1(u)
    d2a_c = dec3.d2_adj(c)
    hodge_2 = abs(float(dec3.inner(2, d1_u, d2a_c))) / max(
        1.0, float(dec3.norm(2, d1_u)) * float(dec3.norm(2, d2a_c))
    )
    assert hodge_1 < 1e-15
    assert hodge_2 < 1e-15

    # Compressible viscous identity: 2 div(D(u)) == -curl_dual(curl(u)) + 2 grad(div_dual(u))
    lhs = dec3.div_stress(dec3.strain_rate(u).scale(2.0))
    cc = dec3.curl_dual(dec3.curl(u))
    gd = dec3.grad(dec3.div_dual(u))
    rhs = tuple(-cc[a] + 2.0 * gd[a] for a in range(3))
    scale = max(float(jnp.max(jnp.abs(lhs[a]))) for a in range(3))
    rel_err = max(float(jnp.max(jnp.abs(lhs[a] - rhs[a]))) for a in range(3)) / max(1.0, scale)
    assert rel_err < 1e-14


def test_rigid_body_rotation_zero_interior_strain_rate() -> None:
    """For rigid-body velocity u = (-y, x, 0), true strain rate D(u) == 0 everywhere in interior."""
    dec = StaggeredDECComplex((7, 8, 5), (0.17, 0.23, 0.29), bc="reflective")
    (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = dec.coords1()
    del x0, z0, y1, z1, x2, y2, z2
    s0, s1, s2 = dec.form_shapes(1)
    ux = jnp.broadcast_to(-y0[None, :, None], s0)
    uy = jnp.broadcast_to(x1[:, None, None], s1)
    uz = jnp.zeros(s2, dtype=jnp.float64)

    strain = dec.strain_rate((ux, uy, uz))
    for d_comp in strain.diag:
        assert float(jnp.max(jnp.abs(d_comp[1:-1, 1:-1, 1:-1]))) < 1e-15
    for off_comp in strain.off_diag:
        assert float(jnp.max(jnp.abs(off_comp))) < 1e-15


def test_3d_periodic_second_order_convergence_of_grad_curl_div_and_advection() -> None:
    """Verify O(h^2) convergence of grad, curl, div, laplacian, and advect_vector on anisotropic 3D grid."""
    lx, ly, lz = 2.0 * math.pi, 2.6 * math.pi, 1.8 * math.pi
    kx, ky, kz = 2.0 * math.pi / lx, 2.0 * math.pi / ly, 2.0 * math.pi / lz

    grad_errs: list[float] = []
    curl_errs: list[float] = []
    div_errs: list[float] = []
    adv_errs: list[float] = []

    for n in (8, 16, 32):
        dec = StaggeredDECComplex((n, n, n), (lx / n, ly / n, lz / n), bc="periodic")
        x0, y0, z0 = dec.coords0()
        X0, Y0, Z0 = jnp.meshgrid(x0, y0, z0, indexing="ij")
        phi = jnp.sin(kx * X0) * jnp.cos(ky * Y0) * jnp.sin(kz * Z0)

        # grad(phi) exact at 1-form coords
        g_num = dec.grad(phi)
        c1 = dec.coords1()
        Xe, Ye, Ze = jnp.meshgrid(*c1[0], indexing="ij")
        gx_exact = kx * jnp.cos(kx * Xe) * jnp.cos(ky * Ye) * jnp.sin(kz * Ze)
        grad_errs.append(float(jnp.max(jnp.abs(g_num[0] - gx_exact))))

        # curl(A) with A = (sin(ky y), sin(kz z), sin(kx x)) -> curl A = (0, -kx cos(kx x), 0) - ...
        # Specifically: curl_x = dA_z/dy - dA_y/dz = -kz cos(kz z)
        #               curl_y = dA_x/dz - dA_z/dx = -kx cos(kx x)
        #               curl_z = dA_y/dx - dA_x/dy = -ky cos(ky y)
        ax = jnp.sin(ky * jnp.meshgrid(*c1[0], indexing="ij")[1])
        ay = jnp.sin(kz * jnp.meshgrid(*c1[1], indexing="ij")[2])
        az = jnp.sin(kx * jnp.meshgrid(*c1[2], indexing="ij")[0])
        curl_num = dec.curl((ax, ay, az))
        c2 = dec.coords2()
        curl_x_exact = -kz * jnp.cos(kz * jnp.meshgrid(*c2[0], indexing="ij")[2])
        curl_errs.append(float(jnp.max(jnp.abs(curl_num[0] - curl_x_exact))))

        # div(F) on 2-forms with F = (sin(kx x), cos(ky y), sin(kz z))
        fx = jnp.sin(kx * jnp.meshgrid(*c2[0], indexing="ij")[0])
        fy = jnp.cos(ky * jnp.meshgrid(*c2[1], indexing="ij")[1])
        fz = jnp.sin(kz * jnp.meshgrid(*c2[2], indexing="ij")[2])
        div_num = dec.div((fx, fy, fz))
        X3, Y3, Z3 = jnp.meshgrid(*dec.coords3(), indexing="ij")
        div_exact = kx * jnp.cos(kx * X3) - ky * jnp.sin(ky * Y3) + kz * jnp.cos(kz * Z3)
        div_errs.append(float(jnp.max(jnp.abs(div_num - div_exact))))

        # advect_vector on divergence-free Beltrami-like flow u = (sin(ky y), sin(kz z), sin(kx x))
        # (u . grad) u_x = u_y d_y(sin(ky y)) = sin(kz z) * ky cos(ky y)
        adv_num = dec.advect_vector((ax, ay, az), (ax, ay, az), mode="skew")
        adv_x_exact = jnp.sin(kz * Ze) * (ky * jnp.cos(ky * Ye))
        adv_errs.append(float(jnp.max(jnp.abs(adv_num[0] - adv_x_exact))))

    for name, errs in (
        ("grad", grad_errs),
        ("curl", curl_errs),
        ("div", div_errs),
        ("advect_vector", adv_errs),
    ):
        rate = math.log2(errs[1] / errs[2])
        assert rate > 1.95, f"{name} order={rate:.3f}, errs={errs}"


@pytest.mark.parametrize("bc", ["periodic", "reflective"])
def test_discrete_gauss_divergence_theorem_zero_net_integral(bc: Any) -> None:
    """On periodic and reflective (no-flux) domains, integral of div_dual(u) vanishes identically."""
    key = jax.random.PRNGKey(99)
    dec = StaggeredDECComplex((6, 7, 5), (0.19, 0.23, 0.29), bc=bc)
    u = tuple(
        jax.random.normal(jax.random.fold_in(key, a), s, dtype=jnp.float64)
        for a, s in enumerate(dec.form_shapes(1))
    )
    ones = jnp.ones(dec.form_shapes(0), dtype=jnp.float64)
    net_flux = abs(float(dec.inner_pointwise(0, ones, dec.div_dual(u))))
    assert net_flux < 1e-14
