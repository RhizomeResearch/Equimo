"""Bounded native checkpoints for plain mask transformers."""

from __future__ import annotations

import functools
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu

from meristax._checkpoint_limits import CheckpointLimits
from meristax.serialization import inspect_checkpoint, load_weights, save_model
from meristax.vision._encoder_identity import encoder_array_digest
from meristax.vision.models.pmd import PlainMaskDecoder, PMTMaskState
from meristax.vision.models.pmt import PMT


class _FullCheckpoint(eqx.Module):
    model: PMT
    mask_state: PMTMaskState


class _DecoderCheckpoint(eqx.Module):
    head: PlainMaskDecoder
    mask_state: PMTMaskState


def _base_digest(model: PMT) -> str:
    return encoder_array_digest(model.backbone)


def _model_state(model: PMT, state: eqx.nn.State | None) -> eqx.nn.State | None:
    """Return the state a checkpoint of *model* holds: none when stateless.

    The empty state ``eqx.nn.make_with_state`` returns for a stateless PMT is
    accepted, so callers need not special-case the lateral norm.
    """
    if model.is_stateful():
        if state is None:
            raise ValueError(
                "BatchNorm PMT checkpoints hold the model state; pass state=."
            )
        return state
    if state is not None and jtu.tree_leaves(state):
        raise ValueError("Stateless PMT checkpoints cannot contain model state.")
    return None


def _mask_state(model: PMT, mask_state: PMTMaskState | None) -> PMTMaskState:
    if mask_state is None:
        return PMTMaskState(jnp.ones((model.head.config.num_blocks,)))
    if mask_state.probabilities.shape != (model.head.config.num_blocks,):
        raise ValueError("PMT mask state does not match decoder depth.")
    return mask_state


def _configuration(model: PMT, *, kind: str, base_digest: str) -> dict:
    config = model.head.config
    groups = (
        model.head.lateral[0].norm.groups if config.norm_layer == "groupnorm" else None
    )
    configuration = {
        "schema": 1,
        "kind": kind,
        "architecture": asdict(config),
        "group_count": groups,
        "masked_attention": model.head.masked_attention,
        "backbone_id": model.backbone_id,
        "base_digest": base_digest,
        "input_view": model.input_view,
        "class_ontology": model.class_ontology,
        "feature_endpoint": {
            "name": "intermediate_features",
            "apply_norm": True,
            "layer_indices": config.taps,
            "token_layout": "BNC",
        },
        "prefix_tokens": model.backbone.num_prefix_tokens,
        "patch_size": model.head.patch_size,
        "positional_configuration": model.backbone._feature_position_configuration(),
    }
    # Recorded only for a decoder-owned RoPE, so records of decoders that
    # rotate with the encoder's rotary stay unchanged, and such an artifact
    # cannot load into a decoder that rotates with its own RoPE.
    rope = model.head.rope
    if rope is not None:
        configuration["decoder_rope"] = {
            "base": rope.base,
            "normalize_coords": rope.normalize_coords,
            "rescale_coords": rope.rescale_coords,
        }
    return configuration


def _load[C: eqx.Module](
    path: str | os.PathLike[str],
    snapshot: C,
    state: eqx.nn.State | None,
    *,
    expected: dict[str, Any],
    limits: CheckpointLimits | None,
) -> tuple[C, eqx.nn.State | None]:
    """Load *snapshot* from a checkpoint whose configuration is *expected*.

    ``load_weights`` compares the recorded configuration before reading any
    tensor of the files it loads, so a mismatching checkpoint never loads.
    """
    load = functools.partial(
        load_weights,
        snapshot,
        path=path,
        inference_mode=False,
        expected_model_config=expected,
        limits=limits,
    )
    if state is None:
        return load(), None
    return load(state=state)


def save_pmt_checkpoint(
    path: str | os.PathLike[str],
    model: PMT,
    *,
    state: eqx.nn.State | None = None,
    mask_state: PMTMaskState | None = None,
) -> Path:
    """Save all encoder/decoder parameters and optional BN/mask state."""
    return save_model(
        path,
        _FullCheckpoint(model, _mask_state(model, mask_state)),
        _configuration(model, kind="full", base_digest=_base_digest(model)),
        state=_model_state(model, state),
    )


def load_pmt_checkpoint(
    path: str | os.PathLike[str],
    template: PMT,
    *,
    state: eqx.nn.State | None = None,
    limits: CheckpointLimits | None = None,
) -> tuple[PMT, eqx.nn.State | None, PMTMaskState]:
    """Restore a full native checkpoint into the same architecture template."""
    state = _model_state(template, state)
    recorded = inspect_checkpoint(path, limits=limits).model_config
    # The encoder comes from the checkpoint, so its recorded digest is checked
    # against the loaded arrays rather than the template's.
    base_digest = recorded.get("base_digest", "")
    loaded, loaded_state = _load(
        path,
        _FullCheckpoint(template, _mask_state(template, None)),
        state,
        expected=_configuration(template, kind="full", base_digest=base_digest),
        limits=limits,
    )
    if _base_digest(loaded.model) != base_digest:
        raise ValueError(
            f"{path}: the loaded encoder arrays do not match the base_digest "
            "recorded in config.json."
        )
    model = eqx.tree_at(
        lambda candidate: candidate.backbone_digest, loaded.model, base_digest
    )
    return model, loaded_state, loaded.mask_state


def save_pmt_decoder(
    path: str | os.PathLike[str],
    model: PMT,
    *,
    state: eqx.nn.State | None = None,
    mask_state: PMTMaskState | None = None,
) -> Path:
    """Save decoder parameters and state bound to exact encoder arrays."""
    if model.backbone_id == "unbound":
        raise ValueError("Decoder-only artifacts require a bound backbone_id.")
    return save_model(
        path,
        _DecoderCheckpoint(model.head, _mask_state(model, mask_state)),
        _configuration(model, kind="decoder", base_digest=_base_digest(model)),
        state=_model_state(model, state),
    )


def load_pmt_decoder(
    path: str | os.PathLike[str],
    template: PMT,
    *,
    state: eqx.nn.State | None = None,
    limits: CheckpointLimits | None = None,
) -> tuple[PMT, eqx.nn.State | None, PMTMaskState]:
    """Restore a decoder only when encoder and ontology identities match."""
    if template.backbone_id == "unbound":
        raise ValueError("Decoder-only loading requires a bound backbone_id.")
    state = _model_state(template, state)
    loaded, loaded_state = _load(
        path,
        _DecoderCheckpoint(template.head, _mask_state(template, None)),
        state,
        expected=_configuration(
            template, kind="decoder", base_digest=_base_digest(template)
        ),
        limits=limits,
    )
    model = eqx.tree_at(lambda candidate: candidate.head, template, loaded.head)
    return model, loaded_state, loaded.mask_state


__all__ = [
    "load_pmt_checkpoint",
    "load_pmt_decoder",
    "save_pmt_checkpoint",
    "save_pmt_decoder",
]
