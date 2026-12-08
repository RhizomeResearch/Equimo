# Adapted from tfc-t0 and modified for JAX/Equinox; see NOTICE.
import equinox as eqx
import jax.random as jr

from meristax.core.layers import Mlp
from meristax.core.layers._apply import _apply_linear

from .registry import register_layer


@register_layer()
class ResidualMlp(eqx.Module):
    """Residual projection backed by Meristax's shared MLP."""

    mlp: Mlp
    residual_layer: eqx.nn.Linear

    def __init__(self, in_features, hidden_features, out_features, *, key):
        key1, key2 = jr.split(key)
        self.mlp = Mlp(
            in_features,
            hidden_dim=hidden_features,
            out_dim=out_features,
            act_layer="relu",
            dropout_rate=0.0,
            key=key1,
        )
        self.residual_layer = eqx.nn.Linear(in_features, out_features, key=key2)

    def __call__(self, x, *, key, inference=None):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        out = self.mlp(flat, key=key, inference=inference)
        # The MLP uses sites 0 and 1 of the same key.
        out += _apply_linear(
            self.residual_layer, flat, key=key, inference=inference, site=2
        )
        return out.reshape(*shape[:-1], -1)
