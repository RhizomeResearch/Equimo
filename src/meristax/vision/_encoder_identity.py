"""Content identity for frozen vision-encoder parameters."""

from __future__ import annotations

import hashlib
import json

import equinox as eqx
import jax
import jax.tree_util as jtu
import numpy as np

from meristax._legacy_layouts import computed_value_settings, legacy_leaves_with_path


def encoder_array_digest(encoder: eqx.Module, *, legacy_layout: bool = False) -> str:
    """Hash every array path, shape, dtype, and value outside traced forwards.

    The digest also covers the settings of modules that compute values from
    their configuration, such as RoPE periods, and the number of tokens an
    encoder places after its patches (ViT-5's registers), which reorders the
    same arrays' tokens. With *legacy_layout*, hash the
    arrays a pre-2.8 version of *encoder* had, including those values (see
    :mod:`meristax._legacy_layouts`), to check digests recorded by older
    artifacts.
    """
    entries = (
        legacy_leaves_with_path(encoder)
        if legacy_layout
        else jtu.tree_leaves_with_path(encoder)
    )
    digest = hashlib.sha256()

    def update(descriptor: list) -> None:
        encoded = json.dumps(descriptor, separators=(",", ":")).encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)

    for path, leaf in entries:
        if not eqx.is_array(leaf):
            continue
        value = np.asarray(jax.device_get(leaf))
        update([jtu.keystr(tuple(path)), value.shape, str(value.dtype)])
        digest.update(np.ascontiguousarray(value).tobytes())
    if not legacy_layout:
        for path, name, setting in computed_value_settings(encoder):
            update([jtu.keystr(tuple(path)), name, setting])
    # Only a nonzero count is hashed, so digests recorded for encoders without
    # suffix tokens stay valid.
    num_suffix_tokens = getattr(encoder, "num_suffix_tokens", 0)
    if num_suffix_tokens:
        update(["num_suffix_tokens", num_suffix_tokens])
    return digest.hexdigest()
