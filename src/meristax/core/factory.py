"""Shared factory for building registered model variants."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import cast

import equinox as eqx
import jax
from jaxtyping import PRNGKeyArray

from meristax._pretrained import PRETRAINED_ARCHIVE_SHA256


def build_model_variant[M: eqx.Module](
    model_cls: Callable[..., M],
    registry: Mapping[str, tuple[dict, dict]],
    variant: str,
    *,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    deepcopy_cfg: bool = False,
    pretrained_variants: frozenset[str] | None = None,
    pretrained_identifiers: Mapping[str, str] | None = None,
    pretrained_label: str | None = None,
    allow_pretrained_overrides: bool = True,
    **overrides,
) -> M:
    """Build ``model_cls`` from a variant registry, optionally loading weights.

    Args:
        model_cls: Model class (or factory callable) accepting the merged
            config plus a ``key`` keyword.
        registry: Mapping of variant name to ``(base_cfg, variant_cfg)``.
        variant: A key in ``registry``.
        pretrained: If ``True``, download and deserialise the pretrained
            checkpoint from the default repository.
        inference_mode: Passed to :func:`meristax.serialization.load_weights`
            when ``pretrained`` is ``True``.
        key: PRNG key for parameter initialisation. Defaults to
            ``PRNGKey(42)`` when ``None``.
        deepcopy_cfg: Deep-copy the merged config before construction, for
            models that mutate nested config containers.
        pretrained_variants: Variants that accept ``pretrained=True``; a
            ``ValueError`` is raised for any other variant. Defaults to the
            registry variants whose checkpoint identifier has a published
            archive at the default repository revision.
        pretrained_identifiers: Optional variant-to-checkpoint-identifier
            overrides; defaults to the variant name itself.
        pretrained_label: Human-readable family name used in the
            unsupported-pretrained error message.
        allow_pretrained_overrides: Whether configuration overrides are accepted
            when ``pretrained`` is ``True``.
        **overrides: Extra keyword arguments merged into the model config,
            overriding stored defaults (e.g. ``num_classes=10``).

    Raises:
        KeyError: If ``variant`` is not found in ``registry``.
        ValueError: If ``pretrained`` is ``True`` and ``variant`` has no
            published pretrained weights, or configuration overrides are
            disabled for pretrained models. Both are raised before the model is
            built.
    """

    if variant not in registry:
        raise KeyError(f"Unknown model variant: {variant!r}.")

    if pretrained:
        label = pretrained_label or "model"
        if pretrained_variants is None:
            # Weights always come from the default repository, so only identifiers
            # pinned at that revision can be downloaded.
            identifiers = pretrained_identifiers or {}
            pretrained_variants = frozenset(
                name
                for name in registry
                if identifiers.get(name, name) in PRETRAINED_ARCHIVE_SHA256
            )
        if variant not in pretrained_variants:
            if pretrained_variants:
                supported = ", ".join(sorted(pretrained_variants))
                detail = f"Supported {label} pretrained variants: {supported}."
            else:
                detail = f"No {label} variant has published pretrained weights."
            raise ValueError(
                f"No pretrained weights are available for {variant!r}. {detail}"
            )
        if not allow_pretrained_overrides and overrides:
            names = ", ".join(sorted(overrides))
            raise ValueError(
                f"Pretrained {label} variants do not accept configuration "
                f"overrides; got: {names}."
            )

    if key is None:
        key = jax.random.PRNGKey(42)
    base_cfg, variant_cfg = registry[variant]
    cfg = base_cfg | variant_cfg | overrides
    if deepcopy_cfg:
        cfg = copy.deepcopy(cfg)
    model = model_cls(**cfg, key=key)

    if pretrained:
        from meristax.serialization import load_weights

        identifier = (pretrained_identifiers or {}).get(variant, variant)
        model = cast(
            "M",
            load_weights(
                model,
                identifier=identifier,
                inference_mode=inference_mode,
            ),
        )

    return model
