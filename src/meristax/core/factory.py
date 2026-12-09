"""Shared factory for building registered model variants."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import equinox as eqx
import jax
from jax.typing import DTypeLike
from jaxtyping import PRNGKeyArray

from meristax import _hub

if TYPE_CHECKING:
    from meristax._checkpoint_limits import CheckpointLimits
    from meristax._hub import VerifyMode
    from meristax.serialization import Placement

# The seed of the key models are built with when none is given.
DEFAULT_SEED = 42


def build_model_variant[M: eqx.Module](
    model_cls: Callable[..., M],
    registry: Mapping[str, tuple[dict, dict]],
    variant: str,
    *,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    deepcopy_cfg: bool = False,
    pretrained_identifiers: Mapping[str, str] | None = None,
    pretrained_label: str | None = None,
    allow_pretrained_overrides: bool = True,
    dtype: DTypeLike | None = None,
    device: Placement | None = None,
    ignore_mismatched_head: bool = False,
    verify: VerifyMode | None = None,
    revision: str | None = None,
    limits: CheckpointLimits | None = None,
    **overrides,
) -> M:
    """Build ``model_cls`` from a variant registry, optionally loading weights.

    With ``pretrained=True`` the model is traced with ``eqx.filter_eval_shape``
    instead of being initialized, and its published weights are streamed
    straight to *device* at *dtype*, so only the loaded weights are allocated.

    Args:
        model_cls: Model class (or factory callable) accepting the merged
            config plus a ``key`` keyword.
        registry: Mapping of variant name to ``(base_cfg, variant_cfg)``.
        variant: A key in ``registry``.
        pretrained: If ``True``, load the weights published for the variant
            at the commit this release pins.
        inference_mode: Return the pretrained model in inference mode
            (dropout off); ignored unless ``pretrained`` is ``True``.
        key: PRNG key for parameter initialisation, and with ``pretrained``
            for the head leaves ``ignore_mismatched_head`` keeps. Defaults to
            ``PRNGKey(DEFAULT_SEED)`` when ``None``.
        deepcopy_cfg: Deep-copy the merged config before construction, for
            models that mutate nested config containers.
        pretrained_identifiers: Optional variant-to-checkpoint-identifier
            overrides; defaults to the variant name itself. ``pretrained=True``
            is accepted exactly for the registry variants whose identifier
            ``_hub_manifest.json`` publishes, so publishing a checkpoint is
            all it takes to enable it.
        pretrained_label: Human-readable family name used in the
            unsupported-pretrained error message.
        allow_pretrained_overrides: Whether configuration overrides are accepted
            when ``pretrained`` is ``True``.
        dtype, device, ignore_mismatched_head, verify, revision, limits:
            Loading options of :func:`meristax.serialization.load_weights`,
            valid only with ``pretrained=True``.
        **overrides: Extra keyword arguments merged into the model config,
            overriding stored defaults (e.g. ``num_classes=10``).

    Raises:
        KeyError: If ``variant`` is not found in ``registry``.
        ValueError: If ``pretrained`` is ``True`` and ``variant`` has no
            published pretrained weights, or configuration overrides are
            disabled for pretrained models, or loading options are given
            without ``pretrained``. All are raised before the model is built.
    """

    if variant not in registry:
        raise KeyError(f"Unknown model variant: {variant!r}.")

    identifiers = pretrained_identifiers or {}
    identifier = identifiers.get(variant, variant)
    if pretrained:
        label = pretrained_label or "model"
        published = _hub.load_manifest()["models"]
        if identifier not in published:
            supported = ", ".join(
                sorted(
                    name
                    for name in registry
                    if identifiers.get(name, name) in published
                )
            )
            if supported:
                detail = f"Supported {label} pretrained variants: {supported}."
            else:
                detail = f"No {label} variant has published pretrained weights."
            raise ValueError(f"{_hub.not_published(variant)} {detail}")
        if not allow_pretrained_overrides and overrides:
            names = ", ".join(sorted(overrides))
            raise ValueError(
                f"Pretrained {label} variants do not accept configuration "
                f"overrides; got: {names}."
            )
    else:
        load_options = {
            "dtype": dtype is not None,
            "device": device is not None,
            "ignore_mismatched_head": ignore_mismatched_head,
            "verify": verify is not None,
            "revision": revision is not None,
            "limits": limits is not None,
        }
        given = [name for name, is_given in load_options.items() if is_given]
        if given:
            raise ValueError(
                f"Loading options ({', '.join(given)}) need pretrained=True."
            )

    model_key = jax.random.PRNGKey(DEFAULT_SEED) if key is None else key
    base_cfg, variant_cfg = registry[variant]

    def make() -> M:
        cfg = base_cfg | variant_cfg | overrides
        return model_cls(**(copy.deepcopy(cfg) if deepcopy_cfg else cfg), key=model_key)

    if not pretrained:
        return make()

    from meristax.serialization import _load_built

    return _load_built(
        make,
        identifier,
        revision=revision,
        verify=verify,
        limits=limits,
        inference_mode=inference_mode,
        dtype=dtype,
        device=device,
        ignore_mismatched_head=ignore_mismatched_head,
    )
