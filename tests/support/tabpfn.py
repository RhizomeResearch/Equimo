"""TabPFN test helper shared by the tabular, core and model-case tests."""

import equinox as eqx
import jax
import jax.random as jr

# Leaves TabPFN v3 initializes to zero: attention out-projections, block
# feed-forward output layers and the query-scaling output layer.
_ZERO_INIT_PATHS = (
    ".proj.weight",
    ".mlp.fc2.weight",
    ".query_mlp.fc2.weight",
    ".query_mlp.fc2.bias",
)


def with_signal(module, key=None):
    """Redraw TabPFN v3's zero-initialized leaves from ``normal(0, 0.1)``.

    Those leaves make every freshly built residual branch the identity, so
    tests of what the branches compute need them nonzero. Other leaves, such as
    the always-zero RMSNorm biases that upstream lacks, keep their values.
    """
    key = jr.PRNGKey(7) if key is None else key
    params, static = eqx.partition(module, eqx.is_inexact_array)
    path_leaves, treedef = jax.tree.flatten_with_path(params)
    redraw = [
        jax.tree_util.keystr(path).endswith(_ZERO_INIT_PATHS) for path, _ in path_leaves
    ]
    # Guards against a renamed attribute silently leaving the branches at zero.
    assert any(redraw), "module has no TabPFN v3 zero-initialized leaves"
    leaves = [
        0.1 * jr.normal(subkey, leaf.shape, leaf.dtype) if selected else leaf
        for (_, leaf), selected, subkey in zip(
            path_leaves, redraw, jr.split(key, len(path_leaves)), strict=True
        )
    ]
    return eqx.combine(jax.tree.unflatten(treedef, leaves), static)
