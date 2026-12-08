"""BitFit mask configuration helpers."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import ParamInfo, TargetSpec, TrainableSpec


@dataclass(frozen=True)
class BitFitConfig:
    """Configuration for BitFit trainability masks."""

    train_bias: bool = True
    train_head: bool = True
    include_norm_bias: bool = True
    include_linear_bias: bool = True
    include_conv_bias: bool = True
    include_positional_parameters: bool = False


def bitfit_trainable_spec(config: BitFitConfig | None = None) -> TrainableSpec:
    """Return a ``TrainableSpec`` for BitFit-style fine-tuning.

    The mask reads each leaf's resolved tags (``bias``, ``norm``, ``conv``),
    so the tagger given to ``prepare_finetune`` decides which biases it trains.
    """

    config = BitFitConfig() if config is None else config
    if config.train_bias or config.include_positional_parameters:
        return TrainableSpec(
            mode="surgical",
            target=TargetSpec(
                info_predicate=lambda info: _bitfit_predicate(info, config)
            ),
            train_head=config.train_head,
        )
    if config.train_head:
        return TrainableSpec(mode="head")
    return TrainableSpec(mode="frozen")


def _bitfit_predicate(info: ParamInfo, config: BitFitConfig) -> bool:
    tags = info.tags
    if config.include_positional_parameters and "embedding.position" in tags:
        return True
    if not config.train_bias or "bias" not in tags:
        return False
    if "norm" in tags:
        return config.include_norm_bias
    if "conv" in tags:
        return config.include_conv_bias
    return config.include_linear_bias


__all__ = (
    "BitFitConfig",
    "bitfit_trainable_spec",
)
