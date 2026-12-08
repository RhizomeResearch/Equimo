"""Scale/shift fine-tuning wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr

from meristax.core.layers.norm import (
    DyT,
    LayerNorm2d,
    RMSNorm2d,
    SimpleNorm,
    SimpleNorm2d,
)

from .._typing import Path, PyTree
from ..config import TargetSpec
from ..paths import path_to_str
from ..tags import Tagger
from . import _common
from .base import get_path, iter_wrappers, map_wrappers


@dataclass(frozen=True)
class ScaleShiftConfig:
    """Configuration for feature-axis scale/shift tuning."""

    scale_init: float = 1.0
    shift_init: float = 0.0
    init: Literal["identity", "normal"] = "identity"
    init_std: float = 0.02
    axis: Literal["feature", "channel"] = "feature"
    target: TargetSpec = TargetSpec(tags_any=("attention", "mlp", "norm"))
    train_head: bool = True
    mergeable: bool = True

    @classmethod
    def safe_default(
        cls,
        *,
        scale: float = 1.0,
        shift: float = 0.0,
        target: TargetSpec = TargetSpec(tags_any=("attention", "mlp", "norm")),
        axis: Literal["feature", "channel"] = "feature",
        train_head: bool = True,
        mergeable: bool = True,
    ) -> "ScaleShiftConfig":
        """Return the exact-identity scale/shift preset."""

        return cls(
            scale_init=scale,
            shift_init=shift,
            init="identity",
            axis=axis,
            target=target,
            train_head=train_head,
            mergeable=mergeable,
        )

    @classmethod
    def paper_lian2022_vit(
        cls,
        *,
        target: TargetSpec = TargetSpec(
            tags_any=(
                "embedding.patch",
                "attention.qkv",
                "attention.proj",
                "mlp.hidden",
                "mlp.fc2",
                "norm",
            )
        ),
        train_head: bool = True,
        mergeable: bool = True,
    ) -> "ScaleShiftConfig":
        """Return the SSF ViT paper-profile initialization and insertion tags."""

        # SSF scales each embedding channel. The conv patch embedding returns a
        # channels-first map; the other targets run per token, where both axes agree.
        return cls(
            scale_init=1.0,
            shift_init=0.0,
            init="normal",
            init_std=0.02,
            axis="channel",
            target=target,
            train_head=train_head,
            mergeable=mergeable,
        )

    @classmethod
    def convnet(
        cls,
        *,
        target: TargetSpec = TargetSpec(tags_any=("conv", "stage.block", "norm")),
        axis: Literal["feature", "channel"] = "channel",
        scale_init: float = 1.0,
        shift_init: float = 0.0,
        init: Literal["identity", "normal"] = "identity",
        init_std: float = 0.02,
        train_head: bool = True,
        mergeable: bool = True,
    ) -> "ScaleShiftConfig":
        """Return the ConvNet scale/shift preset."""

        return cls(
            target=target,
            axis=axis,
            scale_init=scale_init,
            shift_init=shift_init,
            init=init,
            init_std=init_std,
            train_head=train_head,
            mergeable=mergeable,
        )


class ScaleShift(eqx.Module):
    """Trainable affine feature transform."""

    scale: jax.Array
    shift: jax.Array
    axis: Literal["feature", "channel"] = eqx.field(static=True)

    def __init__(
        self,
        dim: int,
        *,
        scale_init: float = 1.0,
        shift_init: float = 0.0,
        axis: Literal["feature", "channel"] = "feature",
        init: Literal["identity", "normal"] = "identity",
        init_std: float = 0.02,
        key: jax.Array | None = None,
        scale: jax.Array | None = None,
        shift: jax.Array | None = None,
    ):
        scale_key, shift_key = _scale_shift_keys(init, key, scale=scale, shift=shift)
        self.scale = (
            _init_parameter(
                dim, scale_init, init=init, init_std=init_std, key=scale_key
            )
            if scale is None
            else scale
        )
        self.shift = (
            _init_parameter(
                dim, shift_init, init=init, init_std=init_std, key=shift_key
            )
            if shift is None
            else shift
        )
        self.axis = axis

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.axis == "channel" and x.ndim > 1:
            shape = (self.scale.shape[0],) + (1,) * (x.ndim - 1)
            out = x * self.scale.reshape(shape) + self.shift.reshape(shape)
        else:
            out = x * self.scale + self.shift
        # Scale and shift are float32 parameters; keep the activation dtype.
        return out.astype(x.dtype)


class ScaleShiftWrapper(eqx.Module):
    """Wrap a module output with a trainable scale/shift transform."""

    base: eqx.Module
    scale_shift: ScaleShift
    mergeable: bool = eqx.field(static=True, default=True)

    @property
    def _needs_key(self) -> bool:
        # A base that needs the key and mode gets them through this wrapper.
        return _common.needs_key(self.base)

    def __call__(
        self,
        x: jax.Array,
        *args,
        key: jax.Array | None = None,
        inference: bool | None = None,
        **kwargs,
    ):
        y = _common.call_with_mode(
            self.base, x, *args, key=key, inference=inference, **kwargs
        )
        return self.scale_shift(y)


def apply_scale_shift(
    model: PyTree,
    config: ScaleShiftConfig | None = None,
    *,
    tagger: Tagger | None = None,
    key: jax.Array | None = None,
) -> PyTree:
    """Apply scale/shift wrappers to selected modules.

    Raises ``ValueError`` when ``config.axis`` contradicts the output axis a
    selected layer's type was registered with in :func:`register_affine_output`,
    such as the ``"feature"`` axis on a convolution or a 2-D norm, whose output
    channels come first.
    """

    config = ScaleShiftConfig() if config is None else config
    module_paths = _target_module_paths(model, config.target, tagger=tagger)
    keys = _module_keys(config, key, len(module_paths))
    updated = model

    for module_path, module_key in zip(module_paths, keys, strict=True):
        module = get_path(updated, module_path)
        if _common.inside_wrapper(updated, module_path, ScaleShiftWrapper):
            continue
        _check_output_axis(module, config.axis, module_path)
        dim = _infer_output_dim(module)
        wrapper = ScaleShiftWrapper(
            module,
            ScaleShift(
                dim,
                scale_init=config.scale_init,
                shift_init=config.shift_init,
                axis=config.axis,
                init=config.init,
                init_std=config.init_std,
                key=module_key,
            ),
            mergeable=config.mergeable,
        )
        updated = eqx.tree_at(
            lambda tree, p=module_path: get_path(tree, p), updated, wrapper
        )

    return updated


def merge_scale_shift(model: PyTree) -> PyTree:
    """Fold scale/shift wrappers into their affine-output base modules.

    A base folds when its type was declared with :func:`register_affine_output`;
    any other base raises ``ValueError``. A base without a bias takes only a
    shift that is concretely zero, so a nonzero shift, or any shift under
    tracing (``jax.jit``, ``eqx.filter_eval_shape``), raises ``ValueError``.
    """

    return map_wrappers(model, ScaleShiftWrapper, _fold_scale_shift)


AffineAxis = Literal["feature", "channel"] | None

_AFFINE_OUTPUTS: dict[type, AffineAxis] = {}


def register_affine_output(module_type: type, *, axis: AffineAxis) -> type:
    """Declare that *module_type* ends with ``out * weight + bias``.

    ``weight`` and the optional ``bias`` hold one entry per output channel
    along their first axis, as in linear and conv layers and affine norms, so
    :func:`merge_scale_shift` folds a ``ScaleShift`` into them. *axis* is the
    ``ScaleShift`` axis of those channels: ``"feature"`` for channels-last
    outputs, ``"channel"`` for channels-first outputs (convs, 2-D norms), and
    ``None`` for vector outputs, where the two coincide. Returns *module_type*,
    so the function can decorate a class.

    Norms such as ``GRN`` (which adds its input back) or ``LayerScale`` (a
    weight without the layer it scales) do not qualify.
    """

    _AFFINE_OUTPUTS[module_type] = axis
    return module_type


for _module_type, _axis in (
    (eqx.nn.Linear, None),
    (eqx.nn.LayerNorm, None),
    (eqx.nn.RMSNorm, None),
    (eqx.nn.Conv, "channel"),
    (eqx.nn.GroupNorm, "channel"),
    (DyT, None),
    (SimpleNorm, None),
    (LayerNorm2d, "channel"),
    (RMSNorm2d, "channel"),
    (SimpleNorm2d, "channel"),
):
    register_affine_output(_module_type, axis=_axis)


def _registered_affine_type(module: object) -> type | None:
    """Return the nearest type in *module*'s MRO declared as an affine output."""

    return next((cls for cls in type(module).__mro__ if cls in _AFFINE_OUTPUTS), None)


def _check_output_axis(
    module: object, axis: Literal["feature", "channel"], path: Path
) -> None:
    registered = _registered_affine_type(module)
    if registered is None:
        return
    expected = _AFFINE_OUTPUTS[registered]
    if expected is not None and axis != expected:
        raise ValueError(
            f"Cannot apply a {axis!r}-axis scale/shift to "
            f"{type(module).__name__} at {path_to_str(path)}, whose output "
            f"channels lie on the {expected!r} axis; use axis={expected!r}."
        )


def _fold_scale_shift(wrapper: ScaleShiftWrapper) -> eqx.Module:
    """Return the base of *wrapper* with its scale and shift folded in."""

    if not wrapper.mergeable:
        raise ValueError("This scale/shift module is not mergeable.")
    base = wrapper.base
    name = type(base).__name__
    registered = _registered_affine_type(base)
    if registered is None:
        raise ValueError(
            f"Cannot merge scale/shift into {name}: register its type with "
            "register_affine_output if it ends with out * weight + bias, or "
            "fold it with merge_peft if it is another method's PEFT wrapper."
        )
    axis = _AFFINE_OUTPUTS[registered]
    if axis is not None and wrapper.scale_shift.axis != axis:
        raise ValueError(
            f"Cannot merge a {wrapper.scale_shift.axis!r}-axis scale/shift into "
            f"{name}, whose output channels lie on the {axis!r} axis."
        )
    weight = getattr(base, "weight", None)
    if weight is None:
        raise ValueError(f"Cannot merge scale/shift into a weightless {name}.")
    # A vector-output layer other than a linear has one weight entry per
    # output; a multi-axis norm weight has no single channel axis to scale.
    if axis is None and weight.ndim != 1 and not isinstance(base, eqx.nn.Linear):
        raise ValueError(f"Cannot merge scale/shift into a multi-axis {name}.")
    scale = wrapper.scale_shift.scale.astype(weight.dtype)
    shift = wrapper.scale_shift.shift.astype(weight.dtype)
    merged = eqx.tree_at(
        lambda module: module.weight, base, weight * _channels_first(scale, weight)
    )
    bias = getattr(base, "bias", None)
    if bias is not None:
        bias = bias * _channels_first(scale, bias) + _channels_first(shift, bias)
        return eqx.tree_at(lambda module: module.bias, merged, bias)
    # Only a shift known to be zero folds into a bias-free layer, and a traced
    # shift may hold any value training reaches.
    if isinstance(shift, jax.core.Tracer):
        raise ValueError(
            f"Cannot merge a traced shift into a bias-free {name}: only a "
            "concrete zero shift folds without a bias."
        )
    if bool(jnp.any(shift != 0)):
        raise ValueError(f"Cannot merge a nonzero shift into a bias-free {name}.")
    return merged


def _channels_first(values: jax.Array, like: jax.Array) -> jax.Array:
    return values.reshape((-1,) + (1,) * (like.ndim - 1))


def _scale_shift_keys(
    init: Literal["identity", "normal"],
    key: jax.Array | None,
    *,
    scale: jax.Array | None,
    shift: jax.Array | None,
) -> tuple[jax.Array | None, jax.Array | None]:
    if init == "identity":
        return None, None
    if init != "normal":
        raise ValueError("ScaleShift init must be 'identity' or 'normal'.")
    if key is None and (scale is None or shift is None):
        raise ValueError("ScaleShift normal initialization requires a PRNG key.")
    if key is None:
        return None, None
    scale_key, shift_key = jr.split(key, 2)
    return scale_key, shift_key


def _module_keys(
    config: ScaleShiftConfig,
    key: jax.Array | None,
    count: int,
) -> tuple[jax.Array | None, ...]:
    if config.init != "normal":
        return (None,) * count
    if key is None:
        raise ValueError("ScaleShiftConfig(init='normal') requires a PRNG key.")
    return tuple(jr.split(key, count))


def _init_parameter(
    dim: int,
    mean: float,
    *,
    init: Literal["identity", "normal"],
    init_std: float,
    key: jax.Array | None,
) -> jax.Array:
    value = jnp.full((dim,), mean, dtype=jnp.float32)
    if init == "identity":
        return value
    if init == "normal" and key is not None:
        return value + jr.normal(key, (dim,), dtype=jnp.float32) * init_std
    raise ValueError("ScaleShift init must be 'identity' or 'normal'.")


def iter_scale_shift_wrappers(
    model: PyTree,
) -> tuple[tuple[Path, ScaleShiftWrapper], ...]:
    """Return path/module pairs for scale/shift wrappers in ``model``."""

    return iter_wrappers(model, ScaleShiftWrapper)


def _target_module_paths(
    model: PyTree, target: TargetSpec, *, tagger: Tagger | None
) -> tuple[Path, ...]:
    return _common.resolve_module_targets(
        model,
        target,
        tagger=tagger,
        rewrites=("weight", "bias"),
        owners=("weight", "bias", "scale"),
    ).paths


def _infer_output_dim(module: eqx.Module) -> int:
    if isinstance(module, eqx.nn.Linear):
        return int(module.out_features)
    shape = getattr(module, "shape", None)
    if isinstance(shape, int):
        return shape
    if isinstance(shape, tuple) and shape and isinstance(shape[0], int):
        return shape[0]
    weight = getattr(module, "weight", None)
    if weight is not None and eqx.is_array(weight) and weight.ndim > 0:
        return weight.shape[0]
    scale = getattr(module, "scale", None)
    if scale is not None and eqx.is_array(scale) and scale.ndim > 0:
        return scale.shape[0]
    raise ValueError(
        f"Could not infer scale/shift dimension for {type(module).__name__}."
    )


__all__ = (
    "ScaleShift",
    "ScaleShiftConfig",
    "ScaleShiftWrapper",
    "apply_scale_shift",
    "iter_scale_shift_wrappers",
    "merge_scale_shift",
    "register_affine_output",
)
