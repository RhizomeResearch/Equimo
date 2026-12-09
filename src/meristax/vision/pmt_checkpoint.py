"""Bounded native checkpoints for plain mask transformers."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import cast

import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu

from meristax._checkpoint_limits import CheckpointLimits, resolve_limits
from meristax.serialization import (
    DEFAULT_REPOSITORY_URL,
    _resolve_weights_dir,
    inspect_checkpoint,
    load_weights,
    save_model,
)
from meristax.vision._encoder_identity import encoder_array_digest
from meristax.vision.models.pmd import (
    PlainMaskDecoder,
    PMTMaskState,
    ReferenceBatchNorm,
)
from meristax.vision.models.pmt import PMT


class _FullCheckpoint(eqx.Module):
    model: PMT
    state: eqx.nn.State | None
    mask_state: PMTMaskState


class _DecoderCheckpoint(eqx.Module):
    head: PlainMaskDecoder
    state: eqx.nn.State | None
    mask_state: PMTMaskState


def _base_digest(model: PMT) -> str:
    return encoder_array_digest(model.backbone)


def _matching_base_digest(model: PMT, recorded: object) -> str | None:
    """Return the digest of *model*'s encoder that *recorded* names, if any.

    Artifacts saved before Equimo 2.8 hashed values Meristax now computes, such
    as RoPE frequencies, so their digest is accepted too.
    """
    for legacy_layout in (False, True):
        digest = encoder_array_digest(model.backbone, legacy_layout=legacy_layout)
        if digest == recorded:
            return digest
    return None


def _check_state(model: PMT, state: eqx.nn.State | None) -> eqx.nn.State | None:
    if model.is_stateful():
        if not isinstance(state, eqx.nn.State):
            raise ValueError("BatchNorm PMT checkpoints require complete model state.")
        for lateral in model.head.lateral:
            norm = lateral.norm
            if not isinstance(norm, ReferenceBatchNorm):
                raise ValueError("PMT BatchNorm configuration disagrees with model.")
            state.get(norm.mean_index)
            state.get(norm.variance_index)
            state.get(norm.count_index)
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


def _recorded_configuration(
    path: str | os.PathLike[str],
    template: eqx.Module,
    *,
    limits: CheckpointLimits | None,
) -> dict:
    info = inspect_checkpoint(path, model=template, allow_legacy=False, limits=limits)
    directory = _resolve_weights_dir(
        None, info.path, DEFAULT_REPOSITORY_URL, None, resolve_limits(limits)
    )
    with (directory / "metadata.json").open("r", encoding="utf-8") as source:
        metadata = json.load(source)
    config = metadata.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("PMT checkpoint is missing its architecture configuration.")
    return config


def _check_configuration(recorded: dict, expected: dict, *, full: bool) -> None:
    if full:
        recorded = {
            key: value for key, value in recorded.items() if key != "base_digest"
        }
        expected = {
            key: value for key, value in expected.items() if key != "base_digest"
        }
    if recorded != json.loads(json.dumps(expected)):
        raise ValueError("PMT checkpoint configuration or base identity mismatch.")


def save_pmt_checkpoint(
    path: str | os.PathLike[str],
    model: PMT,
    *,
    state: eqx.nn.State | None = None,
    mask_state: PMTMaskState | None = None,
) -> Path:
    """Save all encoder/decoder parameters and optional BN/mask state."""
    snapshot = _FullCheckpoint(
        model, _check_state(model, state), _mask_state(model, mask_state)
    )
    return save_model(
        path,
        snapshot,
        _configuration(model, kind="full", base_digest=_base_digest(model)),
    )


def load_pmt_checkpoint(
    path: str | os.PathLike[str],
    template: PMT,
    *,
    state: eqx.nn.State | None = None,
    limits: CheckpointLimits | None = None,
) -> tuple[PMT, eqx.nn.State | None, PMTMaskState]:
    """Restore a full native checkpoint into the same architecture template."""
    snapshot = _FullCheckpoint(
        template, _check_state(template, state), _mask_state(template, None)
    )
    recorded = _recorded_configuration(path, snapshot, limits=limits)
    _check_configuration(
        recorded, _configuration(template, kind="full", base_digest=""), full=True
    )
    loaded = cast(
        _FullCheckpoint,
        load_weights(snapshot, path=path, inference_mode=False, limits=limits),
    )
    if _matching_base_digest(loaded.model, recorded["base_digest"]) is None:
        raise ValueError("Full PMT checkpoint encoder digest mismatch.")
    model = eqx.tree_at(
        lambda candidate: candidate.backbone_digest,
        loaded.model,
        _base_digest(loaded.model),
    )
    return model, loaded.state, loaded.mask_state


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
    snapshot = _DecoderCheckpoint(
        model.head, _check_state(model, state), _mask_state(model, mask_state)
    )
    return save_model(
        path,
        snapshot,
        _configuration(model, kind="decoder", base_digest=_base_digest(model)),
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
    snapshot = _DecoderCheckpoint(
        template.head, _check_state(template, state), _mask_state(template, None)
    )
    recorded = _recorded_configuration(path, snapshot, limits=limits)
    base_digest = _matching_base_digest(template, recorded.get("base_digest"))
    expected = _configuration(
        template, kind="decoder", base_digest=base_digest or _base_digest(template)
    )
    _check_configuration(recorded, expected, full=False)
    loaded = cast(
        _DecoderCheckpoint,
        load_weights(
            snapshot,
            path=path,
            inference_mode=False,
            expected_model_config=expected,
            limits=limits,
        ),
    )
    model = eqx.tree_at(lambda candidate: candidate.head, template, loaded.head)
    return model, loaded.state, loaded.mask_state


__all__ = [
    "load_pmt_checkpoint",
    "load_pmt_decoder",
    "save_pmt_checkpoint",
    "save_pmt_decoder",
]
