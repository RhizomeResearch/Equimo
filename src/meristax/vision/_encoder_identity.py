"""Content identity for frozen vision-encoder parameters."""

from __future__ import annotations

import hashlib
import json

import equinox as eqx
import jax
import jax.tree_util as jtu
import numpy as np

from meristax.core.paths import computed_value_settings


def encoder_array_digest(encoder: eqx.Module) -> str:
    """Hash every array path, shape, dtype, and value outside traced forwards.

    The digest also covers the settings of modules that compute values from
    their configuration, such as RoPE periods, and the number of tokens an
    encoder places after its patches (ViT-5's registers), which reorders the
    same arrays' tokens.
    """
    digest = hashlib.sha256()

    def update(descriptor: list) -> None:
        encoded = json.dumps(descriptor, separators=(",", ":")).encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)

    for path, leaf in jtu.tree_leaves_with_path(encoder):
        if not eqx.is_array(leaf):
            continue
        value = np.asarray(jax.device_get(leaf))
        update([jtu.keystr(path), value.shape, str(value.dtype)])
        digest.update(np.ascontiguousarray(value))
    for path, name, setting in computed_value_settings(encoder):
        update([jtu.keystr(path), name, setting])
    # Only a nonzero count is hashed, so digests recorded for encoders without
    # suffix tokens stay valid.
    num_suffix_tokens = getattr(encoder, "num_suffix_tokens", 0)
    if num_suffix_tokens:
        update(["num_suffix_tokens", num_suffix_tokens])
    return digest.hexdigest()
