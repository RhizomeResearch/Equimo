"""Fine-tuning strategy inventories shared by integration tests."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any

import jax
import jax.random as jr

import meristax.finetune as mxft
from cases.model_cases import MODEL_CASES, ModelInvocation


def build_model_invocation(name: str, key: jax.Array) -> ModelInvocation:
    return next(case for case in MODEL_CASES if case.registry_name == name).build(key)


@cache
def shared_model_invocation(name: str, seed: int) -> ModelInvocation:
    """Build a model case once per process.

    Invocations hold immutable PyTrees, so tests can share them, and building
    the larger cases costs more than most of the tests that use them.
    """
    return build_model_invocation(name, jr.PRNGKey(seed))


def _identity(model: Any, key: jax.Array) -> Any:
    del key
    return model


def _scale_shift(model: Any, key: jax.Array) -> Any:
    del key
    return mxft.apply_scale_shift(
        model,
        mxft.ScaleShiftConfig(
            target=mxft.TargetSpec(tags_any=("norm",)),
            train_head=False,
        ),
    )


def _lora(model: Any, key: jax.Array) -> Any:
    return mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=key,
    )


def _lora_encoder_and_detector(model: Any, key: jax.Array) -> Any:
    return mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2,
            target=mxft.TargetSpec(
                tags_any=(
                    "attention.q",
                    "attention.k",
                    "attention.v",
                    "attention.proj",
                ),
                exclude=("interactive", "tracker"),
            ),
        ),
        key=key,
    )


@dataclass(frozen=True)
class FineTuneModeCase:
    mode: str
    model_name: str
    spec: mxft.TrainableSpec
    adapt: Callable[[Any, jax.Array], Any] = _identity


FINETUNE_MODE_CASES = (
    FineTuneModeCase(
        "frozen", "text_transformer_encoder", mxft.TrainableSpec(mode="frozen")
    ),
    FineTuneModeCase("head", "tabpfn", mxft.TrainableSpec(mode="head")),
    FineTuneModeCase(
        "head_plus_norm", "ast", mxft.TrainableSpec(mode="head_plus_norm")
    ),
    FineTuneModeCase(
        "norm",
        "text_transformer_encoder",
        mxft.TrainableSpec(mode="norm", train_head=False),
    ),
    FineTuneModeCase(
        "bias", "convnext", mxft.TrainableSpec(mode="bias", train_head=False)
    ),
    FineTuneModeCase(
        "scale_shift",
        "vit",
        mxft.TrainableSpec(mode="scale_shift", train_head=False),
        _scale_shift,
    ),
    FineTuneModeCase(
        "partial",
        "convnext",
        mxft.TrainableSpec(mode="partial", depth_range=(0, 1), train_head=False),
    ),
    FineTuneModeCase(
        "surgical",
        "ast",
        mxft.TrainableSpec(mode="surgical", method_name="input", train_head=False),
    ),
    FineTuneModeCase("full", "t0", mxft.TrainableSpec(mode="full")),
    FineTuneModeCase(
        "peft",
        "vit",
        mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False),
        _lora,
    ),
    FineTuneModeCase("head", "sam3", mxft.TrainableSpec(mode="head")),
    FineTuneModeCase(
        "peft",
        "sam3",
        mxft.TrainableSpec(mode="peft", method_name="lora", train_head=False),
        _lora_encoder_and_detector,
    ),
)


@dataclass(frozen=True)
class PEFTCase:
    config_type: type[Any]
    config: Any
    apply: Callable[[Any, Any, jax.Array], Any]


def _with_key(function):
    return lambda model, config, key: function(model, config, key=key)


def _without_key(function):
    return lambda model, config, key: function(model, config)


PEFT_CASES = (
    PEFTCase(mxft.LoRAConfig, mxft.LoRAConfig(rank=2), _with_key(mxft.apply_lora)),
    PEFTCase(mxft.DoRAConfig, mxft.DoRAConfig(rank=2), _with_key(mxft.apply_dora)),
    PEFTCase(
        mxft.AdapterConfig,
        mxft.AdapterConfig(bottleneck=2),
        _with_key(mxft.apply_adapters),
    ),
    PEFTCase(
        mxft.OrthogonalAdapterConfig,
        mxft.OrthogonalAdapterConfig(),
        _without_key(mxft.apply_orthogonal_adapters),
    ),
    PEFTCase(
        mxft.FourierFTConfig,
        mxft.FourierFTConfig(
            num_coefficients=4,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        _with_key(mxft.apply_fourierft),
    ),
    PEFTCase(
        mxft.PromptConfig,
        mxft.PromptConfig(num_tokens=2),
        _with_key(mxft.apply_prompts),
    ),
    PEFTCase(
        mxft.PrefixConfig,
        mxft.PrefixConfig(num_prefix_tokens=2, prefix_projection=False),
        _with_key(mxft.apply_prefixes),
    ),
    PEFTCase(
        mxft.ScaleShiftConfig,
        mxft.ScaleShiftConfig(target=mxft.TargetSpec(tags_any=("norm",))),
        _without_key(mxft.apply_scale_shift),
    ),
    PEFTCase(mxft.IA3Config, mxft.IA3Config(), _without_key(mxft.apply_ia3)),
    PEFTCase(mxft.VeRAConfig, mxft.VeRAConfig(rank=2), _with_key(mxft.apply_vera)),
)
