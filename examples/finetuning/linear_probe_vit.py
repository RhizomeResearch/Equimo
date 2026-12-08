"""Minimal linear-probe example using a local Equinox model."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft


class TinyBackbone(eqx.Module):
    dim: int = eqx.field(static=True)
    head: eqx.Module

    def __init__(self, *, key):
        self.dim = 4
        self.head = eqx.nn.Identity()

    def features(self, x):
        return jnp.stack([x, x + 1.0])


key = jr.PRNGKey(0)
model = TinyBackbone(key=key)
probe = mxft.make_linear_probe(
    model,
    in_features=4,
    out_features=10,
    key=key,
    feature_spec=mxft.FeatureSpec(
        endpoint="features",
        output_layout="BNC",
        token_selection="cls",
        pooling=None,
        normalize="none",
    ),
)
plan = mxft.prepare_finetune(probe, trainable=mxft.TrainableSpec(mode="head"))

print(plan.report)
