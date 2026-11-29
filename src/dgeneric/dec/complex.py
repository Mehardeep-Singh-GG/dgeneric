"""Matrix-free 1D/2D/3D staggered Cartesian Discrete Exterior Calculus (DEC) complex.

Design & Conventions
--------------------
This module implements the discrete de Rham cochain complex on a uniform staggered
Cartesian grid (MAC / Yee layout) in 1D, 2D, or 3D:

    Omega^0 --d0--> Omega^1 --d1--> Omega^2 --d2--> Omega^3

Topology and metric are strictly separated in textbook DEC fashion:

* **Topological coboundaries (`d0`, `d1`, `d2`)** are purely metric-free incidence
  operators with coefficients in ``{-1, 0, +1}``, implemented strictly matrix-free
  via ``jnp.roll`` (periodic) or array slices and zero-padding (reflective / open).
  Consequently:
    - ``d1(d0(phi)) == 0`` and ``d2(d1(A)) == 0`` hold identically on every cell
      (bit-exact ``0.0`` on basis/dyadic inputs and operator compositions, and
      ``O(eps_mach)`` independent of grid spacing ``h`` on arbitrary float64 fields).
    - No dense ``N x N`` operator matrices are ever constructed.

* **Diagonal metric Hodge stars (`star0`, `star1`, `star2`, `star3`)** encode all
  grid spacings ``h = (dx, dy, dz)`` and boundary dual-cell measures:
  ``star_k = |*sigma_k| / |sigma_k|``.

* **Exact metric-weighted adjoints (`d0_adj`, `d1_adj`, `d2_adj`)** satisfy
  ``d_k^adj = star_k^{-1} d_k^T star_{k+1}``, ensuring exact summation-by-parts
  ``<d_k u, v>_{star_{k+1}} == <u, d_k^adj v>_{star_k}`` to machine precision
  (``< 1e-15``).

* **Boundary conditions (`bc`):**
    - ``"periodic"``: Discrete n-torus of domain ``[0, N_a * h_a)``. All k-form
      components have shape ``shape``.
    - ``"reflective"``: Absolute / natural de Rham complex on ``[0, (N_a - 1) * h_a]``.
      0-forms have shape ``shape`` (including boundary vertices with half dual-cell
      weights ``0.5``); edges along axis ``a`` have length ``N_a - 1``. Scalar
      diffusion ``-d0_adj(d0(phi))`` enforces exact zero normal flux (homogeneous
      Neumann) with 2nd-order accuracy up to and including boundary vertices.
    - ``"open"``: Relative / essential de Rham complex on ``[0, (N_a + 1) * h_a]``.
      0-forms have shape ``shape`` (interior vertices with homogeneous zero value on
      the boundary); edges along axis ``a`` have length ``N_a + 1`` (including
      boundary-crossing edges). Scalar diffusion enforces homogeneous Dirichlet /
      open-port flux across the boundary, while top-form finite-volume cells enforce
      natural no-flux on dual boundaries.

* **Pointwise physical operators (`grad`, `curl`, `curl_dual`, `div`, `div_dual`,
  `grad_dual`, `laplacian`, `strain_rate`, `div_stress`, `advect_scalar`,
  `advect_vector`)** convert cleanly between integrated cochains and pointwise
  physical fields via primal cell measures ``H_k`` and achieve 2nd-order ``O(h^2)``
  convergence on smooth analytical fields.

* **Form representation:** Whenever ``C(ndim, k) == 1`` (0-forms in all dimensions,
  1-forms in 1D, 2-forms in 2D, 3-forms in 3D), canonical forms are a single
  ``float64`` ``Array``. Whenever ``C(ndim, k) > 1`` (1-forms in 2D/3D, 2-forms in
  3D), canonical forms are a ``tuple[Array, ...]`` ordered ``(x, y)`` or
  ``(x, y, z)``.
"""

from __future__ import annotations

import math
from typing import Literal, TypeAlias, cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from dgeneric.precision import PrecisionError, assert_float64, enable_float64

BoundaryCondition: TypeAlias = Literal["periodic", "reflective", "open"]
AdvectionMode: TypeAlias = Literal["skew", "conservative", "advective"]
Form: TypeAlias = Array | tuple[Array, ...]

_VALID_BCS: tuple[str, ...] = ("periodic", "reflective", "open")
_VALID_ADV_MODES: tuple[str, ...] = ("skew", "conservative", "advective")


def _slice_axis(arr: Array, axis: int, start: int | None, stop: int | None) -> Array:
    """Slice ``arr`` along ``axis`` with ``[start:stop]``."""
    slices = [slice(None)] * arr.ndim
    slices[axis] = slice(start, stop)
    return arr[tuple(slices)]


def _pad_axis(
    arr: Array,
    axis: int,
    pad_before: int,
    pad_after: int,
    mode: Literal["constant", "edge"] = "constant",
) -> Array:
    """Pad ``arr`` along a single axis."""
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (pad_before, pad_after)
    if mode == "constant":
        return jnp.pad(arr, pad_width, mode="constant", constant_values=0.0)
    return jnp.pad(arr, pad_width, mode="edge")


def _as_f64_checked(x: ArrayLike, name: str) -> Array:
    """Reject complex and lower-precision floats while preserving float64 tracers under jit/grad."""
    arr = jnp.asarray(x)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise PrecisionError(
            f"Input '{name}' has complex dtype {arr.dtype}; real float64 is required."
        )
    assert_float64(arr, name=name)
    if arr.dtype != jnp.float64:
        return jnp.asarray(arr, dtype=jnp.float64)
    return arr


def _off_diag_pairs(ndim: int) -> tuple[tuple[int, int], ...]:
    """Return lexicographically ordered off-diagonal index pairs (a, b) with a < b."""
    if ndim == 1:
        return ()
    if ndim == 2:
        return ((0, 1),)
    return ((0, 1), (0, 2), (1, 2))


class SymmetricTensor(eqx.Module):
    """Staggered symmetric 2-tensor (e.g., strain rate ``D`` or viscous stress ``tau``).

    * ``diag[a]`` holds the ``(a, a)`` component at 0-cells (vertices).
    * ``off_diag[idx]`` holds the ``(a, b)`` component (``a < b``, ordered
      ``(0, 1)`` in 2D and ``(0, 1), (0, 2), (1, 2)`` in 3D) at ``(a, b)``-faces.
    """

    diag: tuple[Array, ...]
    off_diag: tuple[Array, ...]
    ndim: int = eqx.field(static=True)

    def trace(self) -> Array:
        """Return the scalar trace ``sum_a T_{aa}`` at 0-cells."""
        out = self.diag[0]
        for comp in self.diag[1:]:
            out = out + comp
        return out

    def deviatoric(self, dim: int | None = None) -> SymmetricTensor:
        """Return traceless deviatoric part ``T - (tr(T) / d) * I``.

        Parameters
        ----------
        dim:
            Divisor ``d`` used for the isotropic subtraction. Defaults to ``self.ndim``
            (pass ``dim=3`` for 3D-embedded compressible Navier-Stokes in 1D/2D).
        """
        d = self.ndim if dim is None else dim
        if d <= 0:
            raise ValueError(f"dim must be positive, got {d}.")
        iso = self.trace() / float(d)
        return SymmetricTensor(
            diag=tuple(comp - iso for comp in self.diag),
            off_diag=self.off_diag,
            ndim=self.ndim,
        )

    def component(self, a: int, b: int) -> Array:
        """Return symmetric tensor component ``(a, b)``."""
        if not (0 <= a < self.ndim and 0 <= b < self.ndim):
            raise IndexError(f"Component ({a}, {b}) out of bounds for ndim={self.ndim}.")
        if a == b:
            return self.diag[a]
        lo, hi = (a, b) if a < b else (b, a)
        pairs = _off_diag_pairs(self.ndim)
        return self.off_diag[pairs.index((lo, hi))]

    def scale(self, factor: ArrayLike) -> SymmetricTensor:
        """Multiply every tensor component by a scalar ``float64`` factor."""
        s = _as_f64_checked(factor, name="scale_factor")
        if s.ndim != 0:
            raise ValueError(f"scale_factor must be a scalar (ndim=0), got shape {s.shape}.")
        return SymmetricTensor(
            diag=tuple(s * comp for comp in self.diag),
            off_diag=tuple(s * comp for comp in self.off_diag),
            ndim=self.ndim,
        )

    def __add__(self, other: SymmetricTensor) -> SymmetricTensor:
        if self.ndim != other.ndim:
            raise ValueError(f"Cannot add SymmetricTensors of ndim {self.ndim} and {other.ndim}.")
        return SymmetricTensor(
            diag=tuple(a + b for a, b in zip(self.diag, other.diag, strict=True)),
            off_diag=tuple(a + b for a, b in zip(self.off_diag, other.off_diag, strict=True)),
            ndim=self.ndim,
        )

    def __sub__(self, other: SymmetricTensor) -> SymmetricTensor:
        if self.ndim != other.ndim:
            raise ValueError(
                f"Cannot subtract SymmetricTensors of ndim {self.ndim} and {other.ndim}."
            )
        return SymmetricTensor(
            diag=tuple(a - b for a, b in zip(self.diag, other.diag, strict=True)),
            off_diag=tuple(a - b for a, b in zip(self.off_diag, other.off_diag, strict=True)),
            ndim=self.ndim,
        )


class StaggeredDECComplex(eqx.Module):
    """Matrix-free 1D/2D/3D staggered Cartesian Discrete Exterior Calculus complex.

    Parameters
    ----------
    shape:
        Number of 0-cells (vertices) along each spatial axis: ``(Nx,)``, ``(Nx, Ny)``,
        or ``(Nx, Ny, Nz)``. Must satisfy ``n >= 1`` for ``"periodic"``/``"open"``
        and ``n >= 2`` for ``"reflective"``.
    spacing:
        Positive grid spacings ``(dx,)``, ``(dx, dy)``, or ``(dx, dy, dz)``.
    bc:
        Boundary condition: ``"periodic"`` (torus), ``"reflective"`` (natural/Neumann
        primal complex with zero normal flux), or ``"open"`` (relative/Dirichlet
        primal complex with boundary-crossing 1-cells).
    """

    shape: tuple[int, ...] = eqx.field(static=True)
    spacing: tuple[float, ...] = eqx.field(static=True)
    bc: BoundaryCondition = eqx.field(static=True)

    def __init__(
        self,
        shape: tuple[int, ...],
        spacing: tuple[float, ...],
        bc: BoundaryCondition = "periodic",
    ) -> None:
        enable_float64()
        if any(isinstance(n, bool) or not isinstance(n, int) for n in shape):
            raise ValueError(f"shape entries must be integers (not bool/float); got {shape!r}.")
        if any(isinstance(h, bool) for h in spacing):
            raise ValueError(f"spacing entries must be positive real numbers; got {spacing!r}.")
        shape_t = tuple(int(n) for n in shape)
        spacing_t = tuple(float(h) for h in spacing)

        if len(shape_t) not in (1, 2, 3):
            raise ValueError(f"StaggeredDECComplex supports 1D, 2D, or 3D; got shape={shape_t}.")
        if len(spacing_t) != len(shape_t):
            raise ValueError(
                f"spacing length ({len(spacing_t)}) must match shape length ({len(shape_t)})."
            )
        if bc not in _VALID_BCS:
            raise ValueError(f"Unsupported bc={bc!r}; expected one of {_VALID_BCS}.")
        min_n = 2 if bc == "reflective" else 1
        if any(n < min_n for n in shape_t):
            raise ValueError(
                f"All axes in shape={shape_t} must be >= {min_n} for bc={bc!r}."
            )
        if any((not math.isfinite(h)) or h <= 0.0 for h in spacing_t):
            raise ValueError(f"All grid spacings must be finite and positive; got {spacing_t}.")

        self.shape = shape_t
        self.spacing = spacing_t
        self.bc = bc

    # ------------------------------------------------------------------
    # Grid geometry & metadata
    # ------------------------------------------------------------------

    @property
    def ndim(self) -> int:
        """Spatial dimension (1, 2, or 3)."""
        return len(self.shape)

    @property
    def cell_volume(self) -> float:
        """Single primal n-cell volume ``prod(spacing)``."""
        return math.prod(self.spacing)

    @property
    def domain_lengths(self) -> tuple[float, ...]:
        """Physical domain extent along each axis."""
        if self.bc == "periodic":
            return tuple(n * h for n, h in zip(self.shape, self.spacing, strict=True))
        if self.bc == "reflective":
            return tuple((n - 1) * h for n, h in zip(self.shape, self.spacing, strict=True))
        return tuple((n + 1) * h for n, h in zip(self.shape, self.spacing, strict=True))

    def _edge_count(self, axis: int) -> int:
        """Number of 1D intervals (edges) along ``axis``."""
        n = self.shape[axis]
        if self.bc == "periodic":
            return n
        if self.bc == "reflective":
            return n - 1
        return n + 1

    def _axis_shape(self, tangent_axes: tuple[int, ...]) -> tuple[int, ...]:
        """Array shape for a k-cell component tangent to ``tangent_axes``."""
        tset = set(tangent_axes)
        return tuple(
            self._edge_count(a) if a in tset else self.shape[a] for a in range(self.ndim)
        )

    def form_shapes(self, k: int) -> tuple[int, ...] | tuple[tuple[int, ...], ...]:
        """Return canonical array shape(s) of a ``k``-form."""
        self._check_degree(k)
        if k == 0:
            return self.shape
        if k == 1:
            if self.ndim == 1:
                return self._axis_shape((0,))
            return tuple(self._axis_shape((a,)) for a in range(self.ndim))
        if k == 2:
            if self.ndim == 2:
                return self._axis_shape((0, 1))
            # 3D faces: f_x is yz-face (tangent to 1,2), f_y is zx-face, f_z is xy-face.
            return (
                self._axis_shape((1, 2)),
                self._axis_shape((0, 2)),
                self._axis_shape((0, 1)),
            )
        # k == 3 (3D only)
        return self._axis_shape((0, 1, 2))

    def _vertex_coords_1d(self, axis: int) -> Array:
        """1D coordinates of 0-cells (vertices) along ``axis``."""
        h = self.spacing[axis]
        n = self.shape[axis]
        if self.bc == "open":
            return (jnp.arange(n, dtype=jnp.float64) + 1.0) * h
        return jnp.arange(n, dtype=jnp.float64) * h

    def _edge_coords_1d(self, axis: int) -> Array:
        """1D coordinates of edge/cell centers along ``axis``."""
        h = self.spacing[axis]
        m = self._edge_count(axis)
        return (jnp.arange(m, dtype=jnp.float64) + 0.5) * h

    def _coords_for_tangent(self, tangent_axes: tuple[int, ...]) -> tuple[Array, ...]:
        tset = set(tangent_axes)
        return tuple(
            self._edge_coords_1d(a) if a in tset else self._vertex_coords_1d(a)
            for a in range(self.ndim)
        )

    def coords0(self) -> tuple[Array, ...]:
        """Return 1D coordinate arrays along each axis for 0-cells (vertices)."""
        return self._coords_for_tangent(())

    def coords1(self) -> tuple[Array, ...] | tuple[tuple[Array, ...], ...]:
        """Return 1D coordinate arrays for 1-cells (edges).

        In 1D returns ``(x_edges,)``; in 2D/3D returns a per-component tuple
        ``(coords_x_edge, coords_y_edge[, coords_z_edge])``.
        """
        if self.ndim == 1:
            return self._coords_for_tangent((0,))
        return tuple(self._coords_for_tangent((a,)) for a in range(self.ndim))

    def coords2(self) -> tuple[Array, ...] | tuple[tuple[Array, ...], ...]:
        """Return 1D coordinate arrays for 2-cells (faces/cells; 2D/3D only)."""
        self._check_degree(2)
        if self.ndim == 2:
            return self._coords_for_tangent((0, 1))
        return (
            self._coords_for_tangent((1, 2)),
            self._coords_for_tangent((0, 2)),
            self._coords_for_tangent((0, 1)),
        )

    def coords3(self) -> tuple[Array, ...]:
        """Return 1D coordinate arrays for 3-cells (volumes; 3D only)."""
        self._check_degree(3)
        return self._coords_for_tangent((0, 1, 2))

    # ------------------------------------------------------------------
    # Validation & canonical unpacking helpers
    # ------------------------------------------------------------------

    def _check_degree(self, k: int) -> None:
        if not (0 <= k <= self.ndim):
            raise ValueError(
                f"k-form degree k={k} is invalid for a {self.ndim}D complex "
                f"(valid degrees: 0..{self.ndim})."
            )

    def _check_array(self, arr: ArrayLike, expected_shape: tuple[int, ...], name: str) -> Array:
        out = _as_f64_checked(arr, name=name)
        if out.shape != expected_shape:
            raise ValueError(
                f"{name} has shape {out.shape}, expected {expected_shape} "
                f"for shape={self.shape}, bc={self.bc!r}."
            )
        return out

    def _unpack_1form(self, u: Form, name: str = "u") -> tuple[Array, ...]:
        """Validate and unpack a 1-form into a tuple of ``ndim`` arrays."""
        if self.ndim == 1:
            expected = self._axis_shape((0,))
            if isinstance(u, tuple):
                if len(u) != 1:
                    raise ValueError(f"1D 1-form tuple must have length 1, got {len(u)}.")
                return (self._check_array(u[0], expected, f"{name}[0]"),)
            return (self._check_array(u, expected, name),)

        if isinstance(u, tuple):
            if len(u) != self.ndim:
                raise ValueError(
                    f"{self.ndim}D 1-form must have {self.ndim} components, got {len(u)}."
                )
            return tuple(
                self._check_array(comp, self._axis_shape((a,)), f"{name}[{a}]")
                for a, comp in enumerate(u)
            )
        # Allow stacked array (ndim, *shape) on periodic grids for convenience.
        arr = _as_f64_checked(u, name=name)
        if arr.ndim == self.ndim + 1 and arr.shape[0] == self.ndim:
            return tuple(
                self._check_array(arr[a], self._axis_shape((a,)), f"{name}[{a}]")
                for a in range(self.ndim)
            )
        raise ValueError(
            f"Expected {self.ndim}-tuple of 1-form component arrays for {name}, "
            f"got array of shape {arr.shape}."
        )

    def _pack_1form(self, comps: tuple[Array, ...]) -> Form:
        if self.ndim == 1:
            return comps[0]
        return comps

    def _unpack_2form(self, f: Form, name: str = "f") -> tuple[Array, ...]:
        """Validate and unpack a 2-form into a tuple of 1 (2D) or 3 (3D) arrays."""
        self._check_degree(2)
        if self.ndim == 2:
            expected = self._axis_shape((0, 1))
            if isinstance(f, tuple):
                if len(f) != 1:
                    raise ValueError(f"2D 2-form tuple must have length 1, got {len(f)}.")
                return (self._check_array(f[0], expected, f"{name}[0]"),)
            return (self._check_array(f, expected, name),)

        expected_shapes = (
            self._axis_shape((1, 2)),
            self._axis_shape((0, 2)),
            self._axis_shape((0, 1)),
        )
        if isinstance(f, tuple):
            if len(f) != 3:
                raise ValueError(f"3D 2-form must have 3 components, got {len(f)}.")
            return tuple(
                self._check_array(comp, shp, f"{name}[{a}]")
                for a, (comp, shp) in enumerate(zip(f, expected_shapes, strict=True))
            )
        arr = _as_f64_checked(f, name=name)
        if arr.ndim == 4 and arr.shape[0] == 3:
            return tuple(
                self._check_array(arr[a], shp, f"{name}[{a}]")
                for a, shp in enumerate(expected_shapes)
            )
        raise ValueError(
            f"Expected 3-tuple of 2-form component arrays for {name}, got array of shape {arr.shape}."
        )

    def _pack_2form(self, comps: tuple[Array, ...]) -> Form:
        if self.ndim == 2:
            return comps[0]
        return comps

    # ------------------------------------------------------------------
    # 1D matrix-free topological & interpolation primitives
    # ------------------------------------------------------------------

    def _vertex_weight_1d(self, axis: int) -> Array:
        """1D dual-cell length fraction at vertices along ``axis``."""
        n = self.shape[axis]
        w = jnp.ones((n,), dtype=jnp.float64)
        if self.bc == "reflective":
            w = w.at[0].set(0.5).at[-1].set(0.5)
        return w

    def _broadcast_1d(self, vec: Array, axis: int) -> Array:
        """Reshape 1D vector along ``axis`` for broadcasting over ``ndim`` arrays."""
        shape = [1] * self.ndim
        shape[axis] = vec.shape[0]
        return vec.reshape(tuple(shape))

    def _diff(self, arr: Array, axis: int) -> Array:
        """Matrix-free 1D coboundary difference along ``axis`` (vertex -> edge length)."""
        if self.bc == "periodic":
            return jnp.roll(arr, -1, axis=axis) - arr
        if self.bc == "reflective":
            return _slice_axis(arr, axis, 1, None) - _slice_axis(arr, axis, None, -1)
        # bc == "open": homogeneous zero boundary padding
        padded = _pad_axis(arr, axis, 1, 1, mode="constant")
        return _slice_axis(padded, axis, 1, None) - _slice_axis(padded, axis, None, -1)

    def _diff_T(self, arr: Array, axis: int) -> Array:
        """Exact Euclidean transpose of ``_diff`` along ``axis`` (edge -> vertex length)."""
        if self.bc == "periodic":
            return jnp.roll(arr, 1, axis=axis) - arr
        if self.bc == "reflective":
            padded = _pad_axis(arr, axis, 1, 1, mode="constant")
            return _slice_axis(padded, axis, None, -1) - _slice_axis(padded, axis, 1, None)
        # bc == "open"
        return _slice_axis(arr, axis, None, -1) - _slice_axis(arr, axis, 1, None)

    def _interp_fwd(self, arr: Array, axis: int) -> Array:
        """1D midpoint interpolation from vertex -> edge positions along ``axis``."""
        if self.bc == "periodic":
            return 0.5 * (arr + jnp.roll(arr, -1, axis=axis))
        if self.bc == "reflective":
            return 0.5 * (_slice_axis(arr, axis, None, -1) + _slice_axis(arr, axis, 1, None))
        # bc == "open"
        padded = _pad_axis(arr, axis, 1, 1, mode="constant")
        return 0.5 * (_slice_axis(padded, axis, None, -1) + _slice_axis(padded, axis, 1, None))

    def _interp_bwd(self, arr: Array, axis: int) -> Array:
        """1D midpoint interpolation from edge -> vertex positions (exact weighted adjoint of ``_interp_fwd``)."""
        if self.bc == "periodic":
            return 0.5 * (arr + jnp.roll(arr, 1, axis=axis))
        if self.bc == "reflective":
            # w^{-1} (A^int)^T v = 0.5 * (pad_edge(v)[:-1] + pad_edge(v)[1:])
            padded = _pad_axis(arr, axis, 1, 1, mode="edge")
            return 0.5 * (_slice_axis(padded, axis, None, -1) + _slice_axis(padded, axis, 1, None))
        # bc == "open"
        return 0.5 * (_slice_axis(arr, axis, None, -1) + _slice_axis(arr, axis, 1, None))

    def _grad_axis(self, arr: Array, axis: int) -> Array:
        """1D physical forward derivative ``(1 / h_a) * _diff(arr, axis)`` (vertex -> edge)."""
        return self._diff(arr, axis) / self.spacing[axis]

    def _grad_axis_adj(self, arr: Array, axis: int) -> Array:
        """Exact weighted adjoint of ``_grad_axis``: ``(1 / (h_a * w_a)) * _diff_T(arr, axis)``."""
        out = self._diff_T(arr, axis) / self.spacing[axis]
        if self.bc == "reflective":
            w = self._broadcast_1d(self._vertex_weight_1d(axis), axis)
            out = out / w
        return out

    # ------------------------------------------------------------------
    # Metric Hodge stars (star_k = |*sigma_k| / |sigma_k|) & inverses
    # ------------------------------------------------------------------

    def _apply_hodge(
        self,
        arr: Array,
        tangent_axes: tuple[int, ...],
        invert: bool = False,
    ) -> Array:
        """Multiply ``arr`` by diagonal Hodge star (or its inverse) for ``tangent_axes``."""
        tset = set(tangent_axes)
        # Constant scalar prefactor: prod_{a not in T} h_a / prod_{a in T} h_a
        scale = 1.0
        for a, h in enumerate(self.spacing):
            if a in tset:
                scale /= h
            else:
                scale *= h
        out = arr / scale if invert else arr * scale

        if self.bc == "reflective":
            for a in range(self.ndim):
                if a not in tset:
                    w = self._broadcast_1d(self._vertex_weight_1d(a), a)
                    out = out / w if invert else out * w
        return out

    def _apply_volume_weight(
        self,
        arr: Array,
        tangent_axes: tuple[int, ...],
    ) -> Array:
        """Multiply ``arr`` by physical support volume ``W_k = H_k^2 * star_k``."""
        tset = set(tangent_axes)
        out = arr * self.cell_volume
        if self.bc == "reflective":
            for a in range(self.ndim):
                if a not in tset:
                    w = self._broadcast_1d(self._vertex_weight_1d(a), a)
                    out = out * w
        return out

    def star0(self, phi: Array) -> Array:
        """Apply diagonal metric Hodge star ``star_0`` to a 0-form."""
        x = self._check_array(phi, self.shape, "phi")
        return self._apply_hodge(x, (), invert=False)

    def star0_inv(self, dual: Array) -> Array:
        """Apply inverse Hodge star ``star_0^{-1}`` to a dual n-form."""
        x = self._check_array(dual, self.shape, "dual")
        return self._apply_hodge(x, (), invert=True)

    def star1(self, u: Form) -> Form:
        """Apply diagonal metric Hodge star ``star_1`` to a 1-form."""
        comps = self._unpack_1form(u, "u")
        return self._pack_1form(
            tuple(self._apply_hodge(c, (a,), invert=False) for a, c in enumerate(comps))
        )

    def star1_inv(self, dual: Form) -> Form:
        """Apply inverse Hodge star ``star_1^{-1}`` to a dual (n-1)-form."""
        comps = self._unpack_1form(dual, "dual")
        return self._pack_1form(
            tuple(self._apply_hodge(c, (a,), invert=True) for a, c in enumerate(comps))
        )

    def star2(self, f: Form) -> Form:
        """Apply diagonal metric Hodge star ``star_2`` to a 2-form (2D/3D)."""
        comps = self._unpack_2form(f, "f")
        if self.ndim == 2:
            return self._apply_hodge(comps[0], (0, 1), invert=False)
        tangents = ((1, 2), (0, 2), (0, 1))
        return tuple(
            self._apply_hodge(c, t, invert=False) for c, t in zip(comps, tangents, strict=True)
        )

    def star2_inv(self, dual: Form) -> Form:
        """Apply inverse Hodge star ``star_2^{-1}`` to a dual (n-2)-form (2D/3D)."""
        comps = self._unpack_2form(dual, "dual")
        if self.ndim == 2:
            return self._apply_hodge(comps[0], (0, 1), invert=True)
        tangents = ((1, 2), (0, 2), (0, 1))
        return tuple(
            self._apply_hodge(c, t, invert=True) for c, t in zip(comps, tangents, strict=True)
        )

    def star3(self, c: Array) -> Array:
        """Apply diagonal metric Hodge star ``star_3`` to a 3-form (3D only)."""
        self._check_degree(3)
        x = self._check_array(c, self._axis_shape((0, 1, 2)), "c")
        return self._apply_hodge(x, (0, 1, 2), invert=False)

    def star3_inv(self, dual: Array) -> Array:
        """Apply inverse Hodge star ``star_3^{-1}`` to a dual 0-form (3D only)."""
        self._check_degree(3)
        x = self._check_array(dual, self._axis_shape((0, 1, 2)), "dual")
        return self._apply_hodge(x, (0, 1, 2), invert=True)

    def star(self, k: int, form: Form) -> Form:
        """Apply diagonal metric Hodge star ``star_k`` for degree ``k``."""
        self._check_degree(k)
        if k == 0:
            return self.star0(cast(Array, form))
        if k == 1:
            return self.star1(form)
        if k == 2:
            return self.star2(form)
        return self.star3(cast(Array, form))

    def star_inv(self, k: int, form: Form) -> Form:
        """Apply inverse diagonal metric Hodge star ``star_k^{-1}`` for degree ``k``."""
        self._check_degree(k)
        if k == 0:
            return self.star0_inv(cast(Array, form))
        if k == 1:
            return self.star1_inv(form)
        if k == 2:
            return self.star2_inv(form)
        return self.star3_inv(cast(Array, form))

    def star_weights(self, k: int) -> Form:
        """Return positive diagonal weight array(s) representing ``star_k``."""
        self._check_degree(k)
        shapes = self.form_shapes(k)
        if isinstance(shapes[0], int):
            ones = jnp.ones(shapes, dtype=jnp.float64)
            return self.star(k, ones)
        ones_tuple = tuple(jnp.ones(shp, dtype=jnp.float64) for shp in shapes)
        return self.star(k, ones_tuple)

    def volume_weights(self, k: int) -> Form:
        """Return physical support-volume weight array(s) ``W_k = H_k^2 * star_k``."""
        self._check_degree(k)
        if k == 0:
            return self._apply_volume_weight(jnp.ones(self.shape, dtype=jnp.float64), ())
        if k == 1:
            comps = tuple(
                self._apply_volume_weight(
                    jnp.ones(self._axis_shape((a,)), dtype=jnp.float64), (a,)
                )
                for a in range(self.ndim)
            )
            return self._pack_1form(comps)
        if k == 2:
            if self.ndim == 2:
                return self._apply_volume_weight(
                    jnp.ones(self._axis_shape((0, 1)), dtype=jnp.float64), (0, 1)
                )
            tangents = ((1, 2), (0, 2), (0, 1))
            return tuple(
                self._apply_volume_weight(jnp.ones(self._axis_shape(t), dtype=jnp.float64), t)
                for t in tangents
            )
        return self._apply_volume_weight(
            jnp.ones(self._axis_shape((0, 1, 2)), dtype=jnp.float64), (0, 1, 2)
        )

    def cell_measures(self, k: int) -> float | tuple[float, ...]:
        """Return primal ``k``-cell metric measure(s) ``H_k`` (1, edge lengths, face areas, volume)."""
        self._check_degree(k)
        if k == 0:
            return 1.0
        if k == 1:
            if self.ndim == 1:
                return self.spacing[0]
            return self.spacing
        if k == 2:
            if self.ndim == 2:
                return self.spacing[0] * self.spacing[1]
            hx, hy, hz = self.spacing
            return (hy * hz, hz * hx, hx * hy)
        return self.cell_volume

    # ------------------------------------------------------------------
    # Topological exterior derivatives (d0, d1, d2) & exact adjoints
    # ------------------------------------------------------------------

    def d0(self, phi: Array) -> Form:
        """Topological coboundary ``d_0: Omega^0 -> Omega^1`` (discrete exterior grad)."""
        x = self._check_array(phi, self.shape, "phi")
        comps = tuple(self._diff(x, a) for a in range(self.ndim))
        return self._pack_1form(comps)

    def d1(self, u: Form) -> Form:
        """Topological coboundary ``d_1: Omega^1 -> Omega^2`` (discrete exterior curl; 2D/3D)."""
        self._check_degree(2)
        comps = self._unpack_1form(u, "u")
        if self.ndim == 2:
            ux, uy = comps
            return self._diff(uy, 0) - self._diff(ux, 1)
        ux, uy, uz = comps
        fx = self._diff(uz, 1) - self._diff(uy, 2)
        fy = self._diff(ux, 2) - self._diff(uz, 0)
        fz = self._diff(uy, 0) - self._diff(ux, 1)
        return (fx, fy, fz)

    def d2(self, f: Form) -> Array:
        """Topological coboundary ``d_2: Omega^2 -> Omega^3`` (discrete exterior div; 3D)."""
        self._check_degree(3)
        fx, fy, fz = self._unpack_2form(f, "f")
        return self._diff(fx, 0) + self._diff(fy, 1) + self._diff(fz, 2)

    def _diff_adj_metric(self, arr: Array, axis: int) -> Array:
        """Apply ``(1 / (h_a^2 * w_a)) * _diff_T(arr, axis)`` (exact cancelled ``star_k^{-1} d^T star_{k+1}``)."""
        h = self.spacing[axis]
        out = self._diff_T(arr, axis) / (h * h)
        if self.bc == "reflective":
            w = self._broadcast_1d(self._vertex_weight_1d(axis), axis)
            out = out / w
        return out

    def d0_adj(self, u: Form) -> Array:
        """Exact metric adjoint ``d_0^adj = star_0^{-1} d_0^T star_1`` (1-form -> 0-form)."""
        comps = self._unpack_1form(u, "u")
        out = self._diff_adj_metric(comps[0], 0)
        for a in range(1, self.ndim):
            out = out + self._diff_adj_metric(comps[a], a)
        return out

    def d1_adj(self, f: Form) -> Form:
        """Exact metric adjoint ``d_1^adj = star_1^{-1} d_1^T star_2`` (2-form -> 1-form; 2D/3D)."""
        self._check_degree(2)
        comps = self._unpack_2form(f, "f")
        if self.ndim == 2:
            f0 = comps[0]
            return (-self._diff_adj_metric(f0, 1), self._diff_adj_metric(f0, 0))
        fx, fy, fz = comps
        ux = self._diff_adj_metric(fy, 2) - self._diff_adj_metric(fz, 1)
        uy = self._diff_adj_metric(fz, 0) - self._diff_adj_metric(fx, 2)
        uz = self._diff_adj_metric(fx, 1) - self._diff_adj_metric(fy, 0)
        return (ux, uy, uz)

    def d2_adj(self, c: Array) -> tuple[Array, Array, Array]:
        """Exact metric adjoint ``d_2^adj = star_2^{-1} d_2^T star_3`` (3-form -> 2-form; 3D)."""
        self._check_degree(3)
        x = self._check_array(c, self._axis_shape((0, 1, 2)), "c")
        return (
            self._diff_adj_metric(x, 0),
            self._diff_adj_metric(x, 1),
            self._diff_adj_metric(x, 2),
        )

    # ------------------------------------------------------------------
    # Inner products, norms & cochain <-> pointwise conversions
    # ------------------------------------------------------------------

    def inner(self, k: int, u: Form, v: Form) -> Array:
        """Compute Hodge inner product ``<u, v>_{star_k} = sum(u * star_k(v))``."""
        self._check_degree(k)
        sv = self.star(k, v)
        if k == 0:
            u0 = self._check_array(cast(Array, u), self.shape, "u")
            return jnp.sum(u0 * cast(Array, sv))
        if k == 1:
            uc = self._unpack_1form(u, "u")
            svc = self._unpack_1form(sv, "star1(v)")
            acc = jnp.sum(uc[0] * svc[0])
            for a in range(1, self.ndim):
                acc = acc + jnp.sum(uc[a] * svc[a])
            return acc
        if k == 2:
            uc = self._unpack_2form(u, "u")
            svc = self._unpack_2form(sv, "star2(v)")
            acc = jnp.sum(uc[0] * svc[0])
            for a in range(1, len(uc)):
                acc = acc + jnp.sum(uc[a] * svc[a])
            return acc
        u3 = self._check_array(cast(Array, u), self._axis_shape((0, 1, 2)), "u")
        return jnp.sum(u3 * cast(Array, sv))

    def norm(self, k: int, u: Form) -> Array:
        """Compute Hodge norm ``sqrt(<u, u>_{star_k})``."""
        return jnp.sqrt(self.inner(k, u, u))

    def inner_pointwise(self, k: int, u: Form, v: Form) -> Array:
        """Compute physical ``L^2`` inner product ``<u, v>_{W_k}`` for pointwise k-form fields."""
        self._check_degree(k)
        if k == 0:
            u0 = self._check_array(cast(Array, u), self.shape, "u")
            v0 = self._check_array(cast(Array, v), self.shape, "v")
            return jnp.sum(u0 * self._apply_volume_weight(v0, ()))
        if k == 1:
            uc = self._unpack_1form(u, "u")
            vc = self._unpack_1form(v, "v")
            acc = jnp.sum(uc[0] * self._apply_volume_weight(vc[0], (0,)))
            for a in range(1, self.ndim):
                acc = acc + jnp.sum(uc[a] * self._apply_volume_weight(vc[a], (a,)))
            return acc
        if k == 2:
            uc = self._unpack_2form(u, "u")
            vc = self._unpack_2form(v, "v")
            if self.ndim == 2:
                return jnp.sum(uc[0] * self._apply_volume_weight(vc[0], (0, 1)))
            tangents = ((1, 2), (0, 2), (0, 1))
            acc = jnp.sum(uc[0] * self._apply_volume_weight(vc[0], tangents[0]))
            for a in range(1, 3):
                acc = acc + jnp.sum(uc[a] * self._apply_volume_weight(vc[a], tangents[a]))
            return acc
        top = self._axis_shape((0, 1, 2))
        u3 = self._check_array(cast(Array, u), top, "u")
        v3 = self._check_array(cast(Array, v), top, "v")
        return jnp.sum(u3 * self._apply_volume_weight(v3, (0, 1, 2)))

    def inner_tensor(self, a: SymmetricTensor, b: SymmetricTensor) -> Array:
        """Compute physical Frobenius inner product ``int (A : B) dV`` for symmetric tensors.

        Includes the multiplicity factor ``2`` on each off-diagonal component ``(p < q)``.
        """
        if a.ndim != self.ndim or b.ndim != self.ndim:
            raise ValueError(
                f"SymmetricTensor ndim mismatch: expected {self.ndim}, got {a.ndim} and {b.ndim}."
            )
        acc = jnp.asarray(0.0, dtype=jnp.float64)
        for idx in range(self.ndim):
            da = self._check_array(a.diag[idx], self.shape, f"a.diag[{idx}]")
            db = self._check_array(b.diag[idx], self.shape, f"b.diag[{idx}]")
            acc = acc + jnp.sum(da * self._apply_volume_weight(db, ()))

        pairs = _off_diag_pairs(self.ndim)
        for idx, pair in enumerate(pairs):
            shp = self._axis_shape(pair)
            oa = self._check_array(a.off_diag[idx], shp, f"a.off_diag[{idx}]")
            ob = self._check_array(b.off_diag[idx], shp, f"b.off_diag[{idx}]")
            acc = acc + 2.0 * jnp.sum(oa * self._apply_volume_weight(ob, pair))
        return acc

    def to_cochain(self, k: int, field: Form) -> Form:
        """Convert pointwise k-form values to integrated k-cochain (multiply by ``H_k``)."""
        self._check_degree(k)
        if k == 0:
            return self._check_array(cast(Array, field), self.shape, "field")
        if k == 1:
            comps = self._unpack_1form(field, "field")
            return self._pack_1form(
                tuple(c * h for c, h in zip(comps, self.spacing, strict=True))
            )
        if k == 2:
            comps = self._unpack_2form(field, "field")
            if self.ndim == 2:
                return comps[0] * (self.spacing[0] * self.spacing[1])
            hx, hy, hz = self.spacing
            areas = (hy * hz, hz * hx, hx * hy)
            return tuple(c * area for c, area in zip(comps, areas, strict=True))
        x3 = self._check_array(cast(Array, field), self._axis_shape((0, 1, 2)), "field")
        return x3 * self.cell_volume

    def to_pointwise(self, k: int, cochain: Form) -> Form:
        """Convert integrated k-cochain to pointwise k-form values (divide by ``H_k``)."""
        self._check_degree(k)
        if k == 0:
            return self._check_array(cast(Array, cochain), self.shape, "cochain")
        if k == 1:
            comps = self._unpack_1form(cochain, "cochain")
            return self._pack_1form(
                tuple(c / h for c, h in zip(comps, self.spacing, strict=True))
            )
        if k == 2:
            comps = self._unpack_2form(cochain, "cochain")
            if self.ndim == 2:
                return comps[0] / (self.spacing[0] * self.spacing[1])
            hx, hy, hz = self.spacing
            areas = (hy * hz, hz * hx, hx * hy)
            return tuple(c / area for c, area in zip(comps, areas, strict=True))
        x3 = self._check_array(cast(Array, cochain), self._axis_shape((0, 1, 2)), "cochain")
        return x3 / self.cell_volume

    # ------------------------------------------------------------------
    # Physical pointwise differential operators (2nd-order accurate)
    # ------------------------------------------------------------------

    def grad(self, phi: Array) -> Form:
        """Pointwise discrete gradient ``nabla_h phi = H_1^{-1} d_0 phi`` (0-form -> 1-form)."""
        x = self._check_array(phi, self.shape, "phi")
        return self._pack_1form(tuple(self._grad_axis(x, a) for a in range(self.ndim)))

    def curl(self, a: Form) -> Form:
        """Pointwise discrete curl ``nabla_h x A = H_2^{-1} d_1(H_1 A)`` (1-form -> 2-form; 2D/3D)."""
        self._check_degree(2)
        comps = self._unpack_1form(a, "a")
        if self.ndim == 2:
            ax, ay = comps
            return self._grad_axis(ay, 0) - self._grad_axis(ax, 1)
        ax, ay, az = comps
        fx = self._grad_axis(az, 1) - self._grad_axis(ay, 2)
        fy = self._grad_axis(ax, 2) - self._grad_axis(az, 0)
        fz = self._grad_axis(ay, 0) - self._grad_axis(ax, 1)
        return (fx, fy, fz)

    def curl_dual(self, f: Form) -> Form:
        """Pointwise dual curl ``H_1^{-1} d_1^adj(H_2 f)`` (2-form -> 1-form; 2D/3D).

        In 2D this is the 2D vector curl ``nabla^perp f = (d_y f, -d_x f)``,
        satisfying ``div_dual(curl_dual(f)) == 0`` identically.
        In 3D this is the dual curl ``nabla_h^{dual} x f``.
        """
        self._check_degree(2)
        comps = self._unpack_2form(f, "f")
        if self.ndim == 2:
            f0 = comps[0]
            return (-self._grad_axis_adj(f0, 1), self._grad_axis_adj(f0, 0))
        fx, fy, fz = comps
        ux = self._grad_axis_adj(fy, 2) - self._grad_axis_adj(fz, 1)
        uy = self._grad_axis_adj(fz, 0) - self._grad_axis_adj(fx, 2)
        uz = self._grad_axis_adj(fx, 1) - self._grad_axis_adj(fy, 0)
        return (ux, uy, uz)

    def div_dual(self, u: Form) -> Array:
        """Pointwise dual divergence ``-d_0^adj(H_1 u)`` (1-form -> 0-form; 1D/2D/3D).

        Exact negative adjoint of ``grad`` under physical ``L^2`` volume inner products:
        ``<grad(phi), u>_{W_1} == -<phi, div_dual(u)>_{W_0}``.
        """
        comps = self._unpack_1form(u, "u")
        out = -self._grad_axis_adj(comps[0], 0)
        for a in range(1, self.ndim):
            out = out - self._grad_axis_adj(comps[a], a)
        return out

    def div(self, f: Form) -> Array:
        """Pointwise discrete divergence.

        * In 1D and 2D: dual divergence of a 1-form flux ``-d_0^adj(H_1 f)`` (1-form -> 0-form).
        * In 3D: primal divergence of a 2-form face flux ``H_3^{-1} d_2(H_2 f)`` (2-form -> 3-form).
        """
        if self.ndim == 3:
            fx, fy, fz = self._unpack_2form(f, "f")
            return self._grad_axis(fx, 0) + self._grad_axis(fy, 1) + self._grad_axis(fz, 2)
        return self.div_dual(f)

    def grad_dual(self, c: Array) -> tuple[Array, Array, Array]:
        """Pointwise 3D dual gradient ``-H_2^{-1} d_2^adj(H_3 c)`` (3-form -> 2-form; 3D).

        Exact negative adjoint of 3D ``div`` under physical ``L^2`` volume inner products:
        ``<div(F), c>_{W_3} == -<F, grad_dual(c)>_{W_2}``.
        """
        self._check_degree(3)
        x = self._check_array(c, self._axis_shape((0, 1, 2)), "c")
        return (
            -self._grad_axis_adj(x, 0),
            -self._grad_axis_adj(x, 1),
            -self._grad_axis_adj(x, 2),
        )

    def laplacian(self, phi: Array) -> Array:
        """Negative-semidefinite scalar Laplacian ``nabla_h^2 phi = -d_0^adj(d_0 phi)``."""
        return -self.d0_adj(self.d0(phi))

    def hodge_laplacian(self, k: int, form: Form) -> Form:
        """Positive-semidefinite Hodge k-Laplacian ``Delta_k = d_k^adj d_k + d_{k-1} d_{k-1}^adj``."""
        self._check_degree(k)
        if k == 0:
            return self.d0_adj(self.d0(cast(Array, form)))
        if k == 1:
            term_down = self.d0(self.d0_adj(form))
            if self.ndim == 1:
                return term_down
            term_up = self.d1_adj(self.d1(form))
            return self._add_forms(term_up, term_down)
        if k == 2:
            term_down = self.d1(self.d1_adj(form))
            if self.ndim == 2:
                return term_down
            term_up = self.d2_adj(self.d2(form))
            return self._add_forms(term_up, term_down)
        # k == 3 (3D)
        return self.d2(self.d2_adj(cast(Array, form)))

    @staticmethod
    def _add_forms(a: Form, b: Form) -> Form:
        if isinstance(a, tuple) and isinstance(b, tuple):
            return tuple(x + y for x, y in zip(a, b, strict=True))
        return cast(Array, a) + cast(Array, b)

    # ------------------------------------------------------------------
    # Cell-centered / face-staggered interpolation helpers
    # ------------------------------------------------------------------

    def interp_0_to_1(self, phi: Array) -> Form:
        """Interpolate a 0-form (vertex/dual-cell scalar) to 1-form edge midpoints."""
        x = self._check_array(phi, self.shape, "phi")
        return self._pack_1form(tuple(self._interp_fwd(x, a) for a in range(self.ndim)))

    def interp_1_to_0(self, u: Form) -> Form:
        """Interpolate staggered 1-form components to 0-cells (vertices).

        Each component ``u_a`` is averaged along axis ``a`` using the exact weighted
        adjoint of ``interp_0_to_1``:
        ``<interp_0_to_1(phi)_a, u_a>_{W_{1,a}} == <phi, interp_1_to_0(u)_a>_{W_0}``.
        """
        comps = self._unpack_1form(u, "u")
        out = tuple(self._interp_bwd(c, a) for a, c in enumerate(comps))
        return self._pack_1form(out)

    def interp_cell_to_face(self, cell_field: Array) -> Form:
        """Interpolate a top n-cell scalar to staggered (n-1)-faces.

        * 1D: 1-cell ``(E0,)`` -> 0-cell ``(N0,)``.
        * 2D: 2-cell ``(E0, E1)`` -> 1-form edges ``((E0, N1), (N0, E1))``.
        * 3D: 3-cell ``(E0, E1, E2)`` -> 2-form faces ``((N0, E1, E2), (E0, N1, E2), (E0, E1, N2))``.
        """
        top_shape = self._axis_shape(tuple(range(self.ndim)))
        x = self._check_array(cell_field, top_shape, "cell_field")
        if self.ndim == 1:
            return self._interp_bwd(x, 0)
        if self.ndim == 2:
            # e_x has shape (E0, N1) (normal to axis 1); e_y has shape (N0, E1) (normal to axis 0)
            return (self._interp_bwd(x, 1), self._interp_bwd(x, 0))
        return (self._interp_bwd(x, 0), self._interp_bwd(x, 1), self._interp_bwd(x, 2))

    def interp_face_to_cell(self, face_field: Form) -> Form:
        """Interpolate staggered (n-1)-face components to top n-cell centers.

        Exact weighted adjoint of ``interp_cell_to_face`` per component.
        """
        if self.ndim == 1:
            f0 = self._check_array(cast(Array, face_field), self.shape, "face_field")
            return self._interp_fwd(f0, 0)
        if self.ndim == 2:
            fx, fy = self._unpack_1form(face_field, "face_field")
            return (self._interp_fwd(fx, 1), self._interp_fwd(fy, 0))
        fx, fy, fz = self._unpack_2form(face_field, "face_field")
        return (self._interp_fwd(fx, 0), self._interp_fwd(fy, 1), self._interp_fwd(fz, 2))

    # ------------------------------------------------------------------
    # Scalar & vector advection helpers (energy-conserving skew-symmetric)
    # ------------------------------------------------------------------

    def advect_scalar(
        self,
        phi: Array,
        velocity: Form,
        mode: AdvectionMode = "skew",
    ) -> Array:
        """Compute scalar advection of a 0-form ``phi`` by a pointwise staggered 1-form ``velocity``.

        Modes
        -----
        * ``"conservative"``: ``nabla_h . (phi * u)`` (exact integral conservation on
          periodic and reflective BCs).
        * ``"advective"``: ``u . nabla_h phi`` (vanishes identically for constant ``phi`` on
          periodic and reflective BCs).
        * ``"skew"`` (default): ``0.5 * (nabla_h . (phi * u) + u . nabla_h phi)``.
          Strictly skew-symmetric under ``inner_pointwise(0, ...)`` for arbitrary
          (even compressible) ``velocity`` on all BCs, guaranteeing exact quadratic
          invariant conservation ``<phi, advect_scalar(phi, u, "skew")>_{W_0} == 0``.
        """
        if mode not in _VALID_ADV_MODES:
            raise ValueError(f"Unsupported advection mode={mode!r}; expected {_VALID_ADV_MODES}.")
        x = self._check_array(phi, self.shape, "phi")
        u = self._unpack_1form(velocity, "velocity")

        cons = jnp.zeros_like(x)
        adv = jnp.zeros_like(x)
        if mode in ("conservative", "skew"):
            for a in range(self.ndim):
                cons = cons - self._grad_axis_adj(u[a] * self._interp_fwd(x, a), a)
        if mode in ("advective", "skew"):
            for a in range(self.ndim):
                adv = adv + self._interp_bwd(u[a] * self._grad_axis(x, a), a)

        if mode == "conservative":
            return cons
        if mode == "advective":
            return adv
        return 0.5 * (cons + adv)

    def advect_vector(
        self,
        vec: Form,
        velocity: Form,
        mode: AdvectionMode = "skew",
    ) -> Form:
        """Compute staggered 1-form vector advection ``(u . nabla) v`` on MAC edges.

        For ``mode="skew"``, the operator ``v -> advect_vector(v, u, "skew")`` is
        strictly skew-symmetric with respect to ``inner_pointwise(1, ...)`` for any
        staggered ``velocity`` field across 1D/2D/3D and all boundary conditions,
        ensuring exact kinetic-energy conservation ``<u, advect_vector(u, u, "skew")>_{W_1} == 0``.
        """
        if mode not in _VALID_ADV_MODES:
            raise ValueError(f"Unsupported advection mode={mode!r}; expected {_VALID_ADV_MODES}.")
        v = self._unpack_1form(vec, "vec")
        u = self._unpack_1form(velocity, "velocity")

        results: list[Array] = []
        for c in range(self.ndim):
            vc = v[c]
            cons = jnp.zeros_like(vc)
            adv = jnp.zeros_like(vc)

            # Longitudinal direction a == c (intermediate values live at 0-cells)
            uc_vtx = self._interp_bwd(u[c], c)
            if mode in ("conservative", "skew"):
                cons = cons + self._grad_axis(uc_vtx * self._interp_bwd(vc, c), c)
            if mode in ("advective", "skew"):
                adv = adv - self._interp_fwd(uc_vtx * self._grad_axis_adj(vc, c), c)

            # Transverse directions a != c (intermediate values live at (c, a)-faces)
            for a in range(self.ndim):
                if a == c:
                    continue
                ua_face = self._interp_fwd(u[a], c)
                if mode in ("conservative", "skew"):
                    cons = cons - self._grad_axis_adj(ua_face * self._interp_fwd(vc, a), a)
                if mode in ("advective", "skew"):
                    adv = adv + self._interp_bwd(ua_face * self._grad_axis(vc, a), a)

            if mode == "conservative":
                results.append(cons)
            elif mode == "advective":
                results.append(adv)
            else:
                results.append(0.5 * (cons + adv))

        return self._pack_1form(tuple(results))

    def advect_collocated_vector(
        self,
        vec: tuple[Array, ...],
        velocity: Form,
        mode: AdvectionMode = "skew",
    ) -> tuple[Array, ...]:
        """Advect a tuple of 0-form scalar components using ``advect_scalar``."""
        if len(vec) != self.ndim:
            raise ValueError(
                f"Collocated vector must have {self.ndim} components, got {len(vec)}."
            )
        return tuple(self.advect_scalar(comp, velocity, mode=mode) for comp in vec)

    # ------------------------------------------------------------------
    # Symmetric strain-rate tensor & exact adjoint stress divergence
    # ------------------------------------------------------------------

    def strain_rate(self, velocity: Form) -> SymmetricTensor:
        """Compute staggered symmetric strain-rate tensor ``D = 0.5 * (nabla u + (nabla u)^T)``.

        * Diagonal components ``D_{aa} = d_a u_a`` live at 0-cells so ``D.trace() == div_dual(u)``.
        * Off-diagonal components ``D_{ab} = 0.5 * (d_a u_b + d_b u_a)`` (``a < b``) live at
          ``(a, b)``-faces.
        """
        u = self._unpack_1form(velocity, "velocity")
        diag = tuple(-self._grad_axis_adj(u[a], a) for a in range(self.ndim))
        pairs = _off_diag_pairs(self.ndim)
        off_diag = tuple(
            0.5 * (self._grad_axis(u[b], a) + self._grad_axis(u[a], b)) for a, b in pairs
        )
        return SymmetricTensor(diag=diag, off_diag=off_diag, ndim=self.ndim)

    def div_stress(self, stress: SymmetricTensor) -> Form:
        """Compute staggered divergence ``nabla_h . tau`` of a symmetric stress tensor.

        Exact negative adjoint of ``strain_rate``:
        ``<strain_rate(u), tau>_{sym} == -<u, div_stress(tau)>_{W_1}`` to machine precision.
        """
        if stress.ndim != self.ndim:
            raise ValueError(
                f"stress.ndim={stress.ndim} does not match complex ndim={self.ndim}."
            )
        diag = tuple(
            self._check_array(stress.diag[a], self.shape, f"stress.diag[{a}]")
            for a in range(self.ndim)
        )
        pairs = _off_diag_pairs(self.ndim)
        off_diag = tuple(
            self._check_array(
                stress.off_diag[idx], self._axis_shape(pair), f"stress.off_diag[{idx}]"
            )
            for idx, pair in enumerate(pairs)
        )

        # Diagonal contributions: d_a tau_{aa}
        forces: list[Array] = [self._grad_axis(diag[a], a) for a in range(self.ndim)]

        # Off-diagonal contributions: d_b tau_{ab}
        for idx, (a, b) in enumerate(pairs):
            tau_ab = off_diag[idx]
            forces[a] = forces[a] - self._grad_axis_adj(tau_ab, b)
            forces[b] = forces[b] - self._grad_axis_adj(tau_ab, a)

        return self._pack_1form(tuple(forces))


__all__ = [
    "AdvectionMode",
    "BoundaryCondition",
    "Form",
    "StaggeredDECComplex",
    "SymmetricTensor",
]
