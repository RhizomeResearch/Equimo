"""Signal for residual branches that a fresh model starts at zero."""

from collections.abc import Sequence

import equinox as eqx
import jax
import jax.random as jr


def with_signal(module, suffixes: str | Sequence[str], key=None):
    """Add ``normal(0, 0.1)`` noise to the leaves whose path ends with a suffix.

    Many references start residual branches at or near zero, with zero output
    layers or norm scales, or LayerScales of 1e-6. Each such branch is the
    identity at init, so an output of a freshly built model ignores the
    branch's weights, and neither behavior tests nor regression snapshots see
    them. The noise is added rather than substituted, so an init of the
    selected leaves that departs from zero by a sizeable amount (such as a
    LayerScale of 1.0) still moves the output. On a leaf drawn at a small
    scale, such as ``trunc_normal_(std=0.02)``, the noise outweighs the draw,
    so the output stops tracking that leaf's init scale, which the init tests
    must check instead.
    """
    key = jr.PRNGKey(7) if key is None else key
    suffixes = (suffixes,) if isinstance(suffixes, str) else tuple(suffixes)
    params, static = eqx.partition(module, eqx.is_inexact_array)
    path_leaves, treedef = jax.tree.flatten_with_path(params)
    selected = [
        jax.tree_util.keystr(path).endswith(suffixes) for path, _ in path_leaves
    ]
    # Guards against a renamed attribute silently leaving the branches at zero.
    assert any(selected), f"module has no leaf ending with any of {suffixes}"
    leaves = [
        leaf + 0.1 * jr.normal(subkey, leaf.shape, leaf.dtype) if chosen else leaf
        for (_, leaf), chosen, subkey in zip(
            path_leaves, selected, jr.split(key, len(path_leaves)), strict=True
        )
    ]
    return eqx.combine(jax.tree.unflatten(treedef, leaves), static)
