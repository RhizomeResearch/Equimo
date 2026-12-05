__all__ = [
    "TabPFN",
    "tabpfn",
    "tabpfn_regressor",
    "tabpfn_v3_classifier_default",
    "tabpfn_v3_classifier_binary",
    "tabpfn_v3_classifier_multiclass",
    "tabpfn_v3_classifier_ood",
    "tabpfn_v3_regressor_default",
    "tabpfn_v3_regressor_mediumdata",
    "tabpfn_v3_regressor_ood",
    "tabpfn_v3_regressor_timeseries",
]

from collections.abc import Callable, Sequence
from typing import Optional, Tuple

import equinox as eqx
import jax
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from equimo.core._prng import site_key, split_for_mode
from equimo.core.layers._apply import _apply_linear
from equimo.core.intermediates import intermediate_indices
from equimo.core.layers.activation import get_act
from equimo.core.layers.generic import BlockChunk, count_chunk_blocks
from equimo.core.layers.norm import get_norm
from equimo.registry import register_model
from equimo.tabular.layers import (
    ColumnAggregator,
    FeatureDistributionEncoder,
    get_attn_block,
    get_decoder,
    get_embedding,
    get_preprocessor,
)
from equimo.utils import make_drop_path_schedule, to_list
from equimo.core.factory import build_model_variant


@register_model("tabpfn", modality="tabular")
class TabPFN(eqx.Module):
    """TabPFN-style in-context predictor for a single tabular dataset.

    Inputs are unbatched. Use ``jax.vmap`` over datasets if a batch dimension is
    needed.
    """

    preprocessor: eqx.Module
    x_embed: eqx.nn.Linear
    column_label_embedding: eqx.Module
    context_label_embedding: eqx.Module
    feature_encoder: FeatureDistributionEncoder
    column_aggregator: ColumnAggregator
    blocks: Tuple[BlockChunk, ...]
    norm: eqx.Module
    head: eqx.Module

    num_classes: int = eqx.field(static=True)
    num_buckets: int = eqx.field(static=True)
    task_type: str = eqx.field(static=True)
    dim: int = eqx.field(static=True)
    context_dim: int = eqx.field(static=True)
    depths: Tuple[int, ...] = eqx.field(static=True)
    num_heads: Tuple[int, ...] = eqx.field(static=True)
    feature_group_size: int = eqx.field(static=True)
    num_cls_tokens: int = eqx.field(static=True)
    use_nan_indicators: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        num_classes: int = 160,
        num_buckets: int = 5000,
        task_type: str = "classification",
        dim: int = 128,
        depths: Sequence[int] = (3, 3, 24),
        num_heads: int | Sequence[int] = (8, 8, 8),
        mlp_ratio: float = 2.0,
        feature_group_size: int = 3,
        num_inducing_points: int = 128,
        num_cls_tokens: int = 4,
        num_kv_heads_test: int | None = 1,
        decoder_head_dim: int = 64,
        decoder_num_heads: int = 6,
        decoder_use_softmax_scaling: bool = True,
        use_rope: bool = True,
        rope_base: float = 100_000.0,
        scaling_mlp_hidden_dim: int = 64,
        use_nan_indicators: bool = True,
        drop_path_rate: float = 0.0,
        drop_path_uniform: bool = False,
        context_block: str | type[eqx.Module] = "incontextattentionblock",
        preprocessor_layer: str | type[eqx.Module] = "preprocessor",
        label_embedding_layer: str | type[eqx.Module] = "labelembedding",
        decoder_layer: str | type[eqx.Module] = "attentiondecoder",
        act_layer: str | Callable = "exactgelu",
        norm_layer: str | type[eqx.Module] = "rmsnorm",
        eps: float = 1e-5,
        key: PRNGKeyArray,
    ) -> None:
        if task_type not in ("classification", "regression"):
            raise ValueError("task_type must be 'classification' or 'regression'.")
        if len(depths) != 3:
            raise ValueError("TabPFN expects three depths: feature, column, context.")

        heads = tuple(int(head) for head in to_list(num_heads, 3))
        depths = tuple(int(depth) for depth in depths)
        context_dim = dim * num_cls_tokens
        if dim % heads[0] != 0 or dim % heads[1] != 0:
            raise ValueError("dim must be divisible by feature and column heads.")
        if context_dim % heads[2] != 0:
            raise ValueError("dim * num_cls_tokens must be divisible by context heads.")

        context_block = get_attn_block(context_block)
        preprocessor_layer = get_preprocessor(preprocessor_layer)
        label_embedding_layer = get_embedding(label_embedding_layer)
        decoder_layer = get_decoder(decoder_layer)
        act_layer = get_act(act_layer)
        norm_layer = get_norm(norm_layer)

        key_x, key_col_y, key_ctx_y, key_feature, key_column, key_blocks, key_head = (
            jr.split(key, 7)
        )

        self.preprocessor = preprocessor_layer(
            feature_group_size=feature_group_size,
            use_nan_indicators=use_nan_indicators,
        )
        in_features = feature_group_size * (2 if use_nan_indicators else 1)
        self.x_embed = eqx.nn.Linear(in_features, dim, key=key_x)
        num_outputs = num_classes if task_type == "classification" else num_buckets
        self.column_label_embedding = label_embedding_layer(
            num_outputs,
            dim,
            key=key_col_y,
        )
        self.context_label_embedding = label_embedding_layer(
            num_outputs,
            context_dim,
            key=key_ctx_y,
        )
        self.feature_encoder = FeatureDistributionEncoder(
            dim,
            heads[0],
            depths[0],
            num_inducing_points=num_inducing_points,
            mlp_ratio=mlp_ratio,
            scaling_mlp_hidden_dim=scaling_mlp_hidden_dim,
            act_layer=act_layer,
            norm_layer=norm_layer,
            eps=eps,
            key=key_feature,
        )
        self.column_aggregator = ColumnAggregator(
            dim,
            heads[1],
            depths[1],
            num_cls_tokens=num_cls_tokens,
            mlp_ratio=mlp_ratio,
            use_rope=use_rope,
            rope_base=rope_base,
            act_layer=act_layer,
            norm_layer=norm_layer,
            eps=eps,
            key=key_column,
        )
        dpr = make_drop_path_schedule(
            drop_path_rate,
            [depths[2]],
            uniform=drop_path_uniform,
        )
        self.blocks = (
            BlockChunk(
                depth=depths[2],
                module=context_block,
                module_kwargs={
                    "dim": context_dim,
                    "num_heads": heads[2],
                    "mlp_ratio": mlp_ratio,
                    "num_kv_heads_test": num_kv_heads_test,
                    "scaling_mlp_hidden_dim": scaling_mlp_hidden_dim,
                    "act_layer": act_layer,
                    "norm_layer": norm_layer,
                    "eps": eps,
                },
                drop_path=dpr,
                key=key_blocks,
            ),
        )
        self.norm = norm_layer(context_dim, eps=eps)
        self.head = decoder_layer(
            num_outputs,
            context_dim,
            head_dim=decoder_head_dim,
            num_heads=decoder_num_heads,
            use_softmax_scaling=decoder_use_softmax_scaling,
            scaling_mlp_hidden_dim=scaling_mlp_hidden_dim,
            mlp_ratio=mlp_ratio,
            act_layer=act_layer,
            key=key_head,
        )

        self.num_classes = num_classes
        self.num_buckets = num_buckets
        self.task_type = task_type
        self.dim = dim
        self.context_dim = context_dim
        self.depths = depths
        self.num_heads = heads
        self.feature_group_size = feature_group_size
        self.num_cls_tokens = num_cls_tokens
        self.use_nan_indicators = use_nan_indicators

    def features(
        self,
        x: Float[Array, "rows columns"],
        y: Array,
        n_train: int,
        key: PRNGKeyArray | None = None,
        inference: Optional[bool] = None,
        **kwargs,
    ) -> Float[Array, "rows dim"]:
        key_feature, key_column, *block_keys = split_for_mode(
            key, len(self.blocks) + 2, inference=inference
        )

        x = self.preprocessor(x, n_train)
        x = _apply_linear(self.x_embed, x, key=key, inference=inference, site=0)

        x = x.at[:n_train].add(
            self.column_label_embedding(
                y[:n_train],
                key=site_key(key, 1, inference=inference),
                inference=inference,
            )[:, None, :]
        )
        x = self.feature_encoder(
            x,
            n_train,
            key=key_feature,
            inference=inference,
        )

        cls = self.column_aggregator(x, key=key_column, inference=inference)
        x_context = cls.reshape(cls.shape[0], -1)
        x_context = x_context.at[:n_train].add(
            self.context_label_embedding(
                y[:n_train],
                key=site_key(key, 2, inference=inference),
                inference=inference,
            )
        )

        for block, block_key in zip(self.blocks, block_keys):
            x_context = block(
                x_context,
                n_train=n_train,
                key=block_key,
                inference=inference,
            )
        return x_context

    def intermediate_features(
        self,
        x: Float[Array, "rows columns"],
        y: Array,
        n_train: int,
        key: PRNGKeyArray | None = None,
        inference: Optional[bool] = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
        **kwargs,
    ) -> tuple[Float[Array, "rows dim"], ...]:
        """Return selected native context block outputs."""

        total = count_chunk_blocks(self.blocks)
        wanted = intermediate_indices(
            total, indices=indices, n_last_blocks=n_last_blocks
        )
        key_feature, key_column, *block_keys = split_for_mode(
            key, len(self.blocks) + 2, inference=inference
        )

        x = self.preprocessor(x, n_train)
        x = _apply_linear(self.x_embed, x, key=key, inference=inference, site=0)

        x = x.at[:n_train].add(
            self.column_label_embedding(
                y[:n_train],
                key=site_key(key, 1, inference=inference),
                inference=inference,
            )[:, None, :]
        )
        x = self.feature_encoder(
            x,
            n_train,
            key=key_feature,
            inference=inference,
        )

        cls = self.column_aggregator(x, key=key_column, inference=inference)
        x_context = cls.reshape(cls.shape[0], -1)
        x_context = x_context.at[:n_train].add(
            self.context_label_embedding(
                y[:n_train],
                key=site_key(key, 2, inference=inference),
                inference=inference,
            )
        )

        outputs = []
        offset = 0
        for block, block_key in zip(self.blocks, block_keys):
            blocks = block.blocks
            n_blocks = 0 if blocks is None else len(blocks)
            local_indices = tuple(
                i - offset for i in sorted(wanted) if offset <= i < offset + n_blocks
            )
            if local_indices:
                x_context, block_outputs = block.intermediate_features(
                    x_context,
                    n_train=n_train,
                    key=block_key,
                    inference=inference,
                    indices=local_indices,
                )
                outputs.extend(block_outputs)
            else:
                x_context = block(
                    x_context,
                    n_train=n_train,
                    key=block_key,
                    inference=inference,
                )
            offset += n_blocks

        return tuple(outputs)

    def forward_features(
        self,
        x: Float[Array, "rows columns"],
        y: Array,
        n_train: int,
        key: PRNGKeyArray | None = None,
        inference: Optional[bool] = None,
        **kwargs,
    ) -> dict:
        x = self.features(x, y, n_train, key=key, inference=inference, **kwargs)
        x_norm = jax.vmap(self.norm)(x)
        return {
            "x_norm_train": x_norm[:n_train],
            "x_norm_test": x_norm[n_train:],
            "x_prenorm": x,
        }

    def __call__(
        self,
        x: Float[Array, "rows columns"],
        y: Array,
        n_train: int,
        key: PRNGKeyArray | None = None,
        inference: Optional[bool] = None,
        **kwargs,
    ) -> Float[Array, "test classes"]:
        x = self.features(x, y, n_train, key=key, inference=inference, **kwargs)
        x = jax.vmap(self.norm)(x)
        # Sites 0 to 2 of the same key are used by the features.
        return self.head(
            x[:n_train],
            x[n_train:],
            y[:n_train],
            n_train,
            key=site_key(key, 3, inference=inference),
            inference=inference,
        )


_TABPFN_BASE_CFG: dict = {
    "task_type": "classification",
    "num_classes": 160,
    "num_buckets": 5000,
    "dim": 128,
    "depths": (3, 3, 24),
    "num_heads": (8, 8, 8),
    "mlp_ratio": 2.0,
    "feature_group_size": 3,
    "num_inducing_points": 128,
    "num_cls_tokens": 4,
    "num_kv_heads_test": 1,
    "decoder_head_dim": 64,
    "decoder_num_heads": 6,
    "decoder_use_softmax_scaling": True,
    "use_rope": True,
    "rope_base": 100_000.0,
    "scaling_mlp_hidden_dim": 64,
    "use_nan_indicators": True,
    "context_block": "incontextattentionblock",
    "preprocessor_layer": "preprocessor",
    "label_embedding_layer": "labelembedding",
    "decoder_layer": "attentiondecoder",
    "act_layer": "exactgelu",
    "norm_layer": "rmsnorm",
    "eps": 1e-5,
}

_TABPFN_REGRESSOR_CFG: dict = {
    "task_type": "regression",
    "num_classes": 0,
    "label_embedding_layer": "linearlabelembedding",
    "decoder_layer": "regressiondecoder",
    "decoder_use_softmax_scaling": False,
}

_TABPFN_REGISTRY: dict[str, tuple[dict, dict]] = {
    "tabpfn": (_TABPFN_BASE_CFG, {}),
    "tabpfn_v3_classifier_default": (_TABPFN_BASE_CFG, {}),
    "tabpfn_v3_classifier_binary": (_TABPFN_BASE_CFG, {}),
    "tabpfn_v3_classifier_multiclass": (_TABPFN_BASE_CFG, {}),
    "tabpfn_v3_classifier_ood": (_TABPFN_BASE_CFG, {}),
    "tabpfn_regressor": (_TABPFN_BASE_CFG, _TABPFN_REGRESSOR_CFG),
    "tabpfn_v3_regressor_default": (_TABPFN_BASE_CFG, _TABPFN_REGRESSOR_CFG),
    "tabpfn_v3_regressor_mediumdata": (_TABPFN_BASE_CFG, _TABPFN_REGRESSOR_CFG),
    "tabpfn_v3_regressor_ood": (_TABPFN_BASE_CFG, _TABPFN_REGRESSOR_CFG),
    "tabpfn_v3_regressor_timeseries": (_TABPFN_BASE_CFG, _TABPFN_REGRESSOR_CFG),
}

_TABPFN_PRETRAINED_IDENTIFIERS = {
    "tabpfn": "tabpfn_v3_classifier_default",
    "tabpfn_regressor": "tabpfn_v3_regressor_default",
}


def _catalog_model_variants():
    """Derive the representative catalog entry from the TabPFN authority."""
    from equimo.catalog import (
        ModelInput,
        ModelProvenance,
        ModelVariant,
        PretrainedWeights,
    )

    variant = "tabpfn_v3_classifier_default"
    base_cfg, variant_cfg = _TABPFN_REGISTRY[variant]
    cfg = base_cfg | variant_cfg
    identifier = _TABPFN_PRETRAINED_IDENTIFIERS.get(variant, variant)
    return (
        ModelVariant(
            key=f"tabular/{variant}",
            modality="tabular",
            family="tabpfn3",
            variant=variant,
            model_registry_key="tabpfn",
            constructor=f"{__name__}.{variant}",
            inputs=(
                ModelInput(
                    name="x",
                    shape=("rows", "columns"),
                    axes=("rows", "columns"),
                    dtype="float32",
                    description="One unbatched feature matrix.",
                ),
                ModelInput(
                    name="y",
                    shape=("rows",),
                    axes=("rows",),
                    dtype="int32",
                    description=(
                        f"Classification labels with up to {cfg['num_classes']} classes."
                    ),
                ),
                ModelInput(
                    name="n_train",
                    shape=(),
                    axes=(),
                    dtype="int32",
                    description="Number of leading rows used as in-context training data.",
                ),
            ),
            pretrained=PretrainedWeights(available=True, identifier=identifier),
            provenance=ModelProvenance(
                conversion="models/tabpfn3.py",
                reference=(
                    "tests/data/reference_provenance.json#"
                    "tabpfn_v3_classifier_default_reference.npz"
                ),
            ),
            notes=(
                "Pretrained TabPFN-3 weights use the tabpfn-3-license-v1.0 license.",
            ),
            field_status=(
                ("inputs", "complete"),
                ("pretrained", "complete"),
                ("provenance", "complete"),
                ("notes", "complete"),
            ),
        ),
    )


def _build_tabpfn(
    variant: str,
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **overrides,
) -> TabPFN:
    return build_model_variant(
        TabPFN,
        _TABPFN_REGISTRY,
        variant,
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        pretrained_identifiers=_TABPFN_PRETRAINED_IDENTIFIERS,
        **overrides,
    )


def tabpfn(
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **kwargs,
) -> TabPFN:
    """Build the default TabPFN v3 classifier."""
    return _build_tabpfn(
        "tabpfn",
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        **kwargs,
    )


def tabpfn_regressor(
    pretrained: bool = False,
    inference_mode: bool = True,
    key: PRNGKeyArray | None = None,
    **kwargs,
) -> TabPFN:
    """Build the default TabPFN v3 regressor."""
    return _build_tabpfn(
        "tabpfn_regressor",
        pretrained=pretrained,
        inference_mode=inference_mode,
        key=key,
        **kwargs,
    )


def tabpfn_v3_classifier_default(pretrained: bool = False, **kwargs) -> TabPFN:
    """Build the default TabPFN-3 classifier variant."""

    return _build_tabpfn(
        "tabpfn_v3_classifier_default",
        pretrained=pretrained,
        **kwargs,
    )


def tabpfn_v3_classifier_binary(pretrained: bool = False, **kwargs) -> TabPFN:
    """Build the TabPFN-3 classifier variant tuned for binary tasks."""

    return _build_tabpfn(
        "tabpfn_v3_classifier_binary",
        pretrained=pretrained,
        **kwargs,
    )


def tabpfn_v3_classifier_multiclass(pretrained: bool = False, **kwargs) -> TabPFN:
    """Build the TabPFN-3 classifier variant tuned for multiclass tasks."""

    return _build_tabpfn(
        "tabpfn_v3_classifier_multiclass",
        pretrained=pretrained,
        **kwargs,
    )


def tabpfn_v3_classifier_ood(pretrained: bool = False, **kwargs) -> TabPFN:
    """Build the TabPFN-3 classifier variant tuned for OOD robustness."""

    return _build_tabpfn(
        "tabpfn_v3_classifier_ood",
        pretrained=pretrained,
        **kwargs,
    )


def tabpfn_v3_regressor_default(pretrained: bool = False, **kwargs) -> TabPFN:
    """Build the default TabPFN-3 regressor variant."""

    return _build_tabpfn(
        "tabpfn_v3_regressor_default",
        pretrained=pretrained,
        **kwargs,
    )


def tabpfn_v3_regressor_mediumdata(pretrained: bool = False, **kwargs) -> TabPFN:
    """Build the TabPFN-3 regressor variant for medium-data tasks."""

    return _build_tabpfn(
        "tabpfn_v3_regressor_mediumdata",
        pretrained=pretrained,
        **kwargs,
    )


def tabpfn_v3_regressor_ood(pretrained: bool = False, **kwargs) -> TabPFN:
    """Build the TabPFN-3 regressor variant tuned for OOD robustness."""

    return _build_tabpfn(
        "tabpfn_v3_regressor_ood",
        pretrained=pretrained,
        **kwargs,
    )


def tabpfn_v3_regressor_timeseries(pretrained: bool = False, **kwargs) -> TabPFN:
    """Build the TabPFN-3 regressor variant for time-series tasks."""

    return _build_tabpfn(
        "tabpfn_v3_regressor_timeseries",
        pretrained=pretrained,
        **kwargs,
    )
