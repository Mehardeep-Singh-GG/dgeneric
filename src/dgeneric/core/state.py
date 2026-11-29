"""State space representations mapping arbitrary float64 PyTrees to flat 1D vectors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree = Any


def _key_entry_to_str(entry: Any) -> str:
    """Convert a single JAX tree KeyPath entry into a clean identifier segment."""
    if isinstance(entry, jax.tree_util.DictKey):
        return str(entry.key)
    if isinstance(entry, jax.tree_util.GetAttrKey):
        return str(entry.name)
    if isinstance(entry, jax.tree_util.SequenceKey):
        return str(entry.idx)
    if isinstance(entry, jax.tree_util.FlattenedIndexKey):
        return str(entry.key)
    return str(entry).strip(".[]'\"")


def _normalize_user_path(path: str) -> str:
    """Normalize user-supplied path strings (e.g. \"['a']['b']\" or '.a.b' -> 'a.b')."""
    if path in ("", "*", "state"):
        return path
    cleaned = path.strip()
    if cleaned.startswith("."):
        cleaned = cleaned[1:]
    # Support JAX keystr style like "['fluid']['rho']" or "[0]"
    if "[" in cleaned and "]" in cleaned:
        cleaned = (
            cleaned.replace("']['", ".")
            .replace('"]["', ".")
            .replace("'][", ".")
            .replace('"][', ".")
            .replace("['", "")
            .replace('["', "")
            .replace("']", "")
            .replace('"]', "")
            .replace("[", ".")
            .replace("]", "")
        )
        if cleaned.startswith("."):
            cleaned = cleaned[1:]
    cleaned = cleaned.replace("/", ".")
    return cleaned


class StateSpace(eqx.Module):
    """Isomorphic mapping between structured float64 PyTrees and flat 1D vectors.

    Attributes:
        example_tree: Template float64 PyTree defining leaf structure and shapes.
        dim: Total flattened state dimension N.
        positive_mask: Boolean 1D JAX array of shape ``(N,)``, True where ``z_i > 0``.
        slices: Mapping from component path names to contiguous ``slice`` objects in ``R^N``.
    """

    example_tree: PyTree
    dim: int = eqx.field(static=True)
    positive_mask: Array
    slices: dict[str, slice] = eqx.field(static=True)

    def __check_init__(self) -> None:
        enable_float64()
        if not isinstance(self.dim, int) or isinstance(self.dim, bool) or self.dim < 1:
            raise ValueError(f"StateSpace.dim must be a positive integer, got {self.dim!r}.")

        assert_float64(self.example_tree, name="example_tree")
        leaves = jax.tree_util.tree_leaves(self.example_tree)
        if not leaves:
            raise ValueError("StateSpace.example_tree must have at least one leaf.")

        total_size = 0
        for idx, leaf in enumerate(leaves):
            if not isinstance(leaf, jax.Array) or leaf.dtype != jnp.float64:
                raise TypeError(
                    f"StateSpace.example_tree leaf[{idx}] must be a float64 JAX Array, "
                    f"got {type(leaf)!r} with dtype {getattr(leaf, 'dtype', None)!r}."
                )
            if not isinstance(leaf, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(leaf))):
                raise ValueError(f"StateSpace.example_tree leaf[{idx}] contains NaN or Inf.")
            total_size += int(leaf.size)

        if total_size != self.dim:
            raise ValueError(
                f"StateSpace.example_tree total leaf size ({total_size}) != dim ({self.dim})."
            )

        if not isinstance(self.positive_mask, jax.Array) or self.positive_mask.dtype != jnp.bool_:
            raise TypeError(
                "StateSpace.positive_mask must be a boolean JAX Array, "
                f"got {type(self.positive_mask)!r} with dtype "
                f"{getattr(self.positive_mask, 'dtype', None)!r}."
            )
        if self.positive_mask.shape != (self.dim,):
            raise ValueError(
                f"StateSpace.positive_mask must have shape ({self.dim},), "
                f"got {self.positive_mask.shape}."
            )

        for name, sl in self.slices.items():
            if not isinstance(sl, slice):
                raise TypeError(f"Slice {name!r} must be a slice instance, got {type(sl)!r}.")
            start, stop, step = sl.indices(self.dim)
            if step != 1 or start < 0 or stop > self.dim or start > stop:
                raise ValueError(
                    f"Slice {name!r}={sl!r} must be a contiguous unit-step range within [0, {self.dim}]."
                )

    def flatten(self, tree: PyTree) -> Array:
        """Flatten a structured float64 PyTree into a 1D float64 vector of shape ``(dim,)``."""
        assert_float64(tree, name="state")
        leaves, treedef = jax.tree_util.tree_flatten(tree)
        tmpl_leaves, tmpl_treedef = jax.tree_util.tree_flatten(self.example_tree)
        if bool(treedef != tmpl_treedef):  # type: ignore[operator]
            raise ValueError(
                f"Input PyTree structure {treedef} does not match StateSpace template {tmpl_treedef}."
            )

        flat_parts: list[Array] = []
        for idx, (leaf, tmpl) in enumerate(zip(leaves, tmpl_leaves, strict=True)):
            arr = as_f64(leaf)
            if arr.shape != tmpl.shape:
                raise ValueError(
                    f"PyTree leaf[{idx}] shape {arr.shape} does not match template shape {tmpl.shape}."
                )
            flat_parts.append(jnp.ravel(arr))

        out = jnp.concatenate(flat_parts, axis=0)
        return assert_float64(out, name="flat_state")

    def unflatten(self, vec: Array) -> PyTree:
        """Reconstruct the structured float64 PyTree from a 1D float64 vector of shape ``(dim,)``."""
        assert_float64(vec, name="vec")
        arr = as_f64(vec)
        if arr.shape != (self.dim,):
            raise ValueError(f"Expected 1D vector of shape ({self.dim},), got {arr.shape}.")

        tmpl_leaves, tmpl_treedef = jax.tree_util.tree_flatten(self.example_tree)
        reconstructed: list[Array] = []
        offset = 0
        for tmpl in tmpl_leaves:
            size = int(tmpl.size)
            part = arr[offset : offset + size].reshape(tmpl.shape)
            reconstructed.append(part)
            offset += size

        return jax.tree_util.tree_unflatten(tmpl_treedef, reconstructed)

    @classmethod
    def vector(
        cls,
        dim: int,
        positive_mask: ArrayLike | Sequence[bool] | None = None,
        slices: dict[str, slice] | None = None,
    ) -> StateSpace:
        """Construct a flat Euclidean ``R^dim`` state space."""
        enable_float64()
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
            raise ValueError(f"dim must be a positive integer, got {dim!r}.")

        example_tree = jnp.zeros((dim,), dtype=jnp.float64)
        if positive_mask is None:
            mask = jnp.zeros((dim,), dtype=jnp.bool_)
        else:
            raw_mask = jnp.asarray(positive_mask)
            if jnp.issubdtype(raw_mask.dtype, jnp.floating) or jnp.issubdtype(
                raw_mask.dtype, jnp.complexfloating
            ):
                raise TypeError(
                    f"positive_mask must have boolean/integer mask values, got dtype {raw_mask.dtype}."
                )
            if raw_mask.shape != (dim,):
                raise ValueError(
                    f"positive_mask must have shape ({dim},), got {raw_mask.shape}."
                )
            mask = jnp.asarray(raw_mask, dtype=jnp.bool_)

        resolved_slices = dict(slices) if slices is not None else {}
        return cls(
            example_tree=example_tree,
            dim=dim,
            positive_mask=mask,
            slices=resolved_slices,
        )

    @classmethod
    def from_pytree(
        cls,
        example_tree: PyTree,
        positive_paths: tuple[str, ...] = (),
    ) -> StateSpace:
        """Construct a ``StateSpace`` from a template PyTree and positivity path specifications."""
        enable_float64()
        assert_float64(example_tree, name="example_tree")
        converted_tree = jax.tree_util.tree_map(as_f64, example_tree)

        path_leaves, _ = jax.tree_util.tree_flatten_with_path(converted_tree)
        if not path_leaves:
            raise ValueError("example_tree must contain at least one array leaf.")

        slices: dict[str, slice] = {}
        prefix_bounds: dict[str, list[int]] = {}
        offset = 0

        for key_path, leaf in path_leaves:
            size = int(leaf.size)
            if size < 1:
                raise ValueError(
                    f"Leaf at path {key_path!r} is empty with shape {leaf.shape}; "
                    "all state leaves must be non-empty."
                )
            start = offset
            end = offset + size
            offset = end

            parts = tuple(_key_entry_to_str(k) for k in key_path)
            if not parts:
                slices["state"] = slice(start, end)
            else:
                full_name = ".".join(parts)
                slices[full_name] = slice(start, end)
                for depth in range(1, len(parts)):
                    prefix = ".".join(parts[:depth])
                    if prefix not in prefix_bounds:
                        prefix_bounds[prefix] = [start, end]
                    else:
                        prefix_bounds[prefix][1] = end

        for prefix, (p_start, p_end) in prefix_bounds.items():
            if prefix not in slices:
                slices[prefix] = slice(p_start, p_end)

        total_dim = offset
        np_mask = np.zeros((total_dim,), dtype=bool)
        for raw_path in positive_paths:
            norm = _normalize_user_path(raw_path)
            if norm in ("", "*"):
                np_mask[:] = True
            elif norm in slices:
                np_mask[slices[norm]] = True
            else:
                raise KeyError(
                    f"Unknown positive_path {raw_path!r} (normalized: {norm!r}); "
                    f"available paths: {sorted(slices.keys())}."
                )

        return cls(
            example_tree=converted_tree,
            dim=total_dim,
            positive_mask=jnp.asarray(np_mask, dtype=jnp.bool_),
            slices=slices,
        )
