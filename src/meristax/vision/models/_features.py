"""Field-free forward-pass mixins shared by staged vision models.

These mixins define methods only — no fields and no ``__init__`` — so mixing
them into a concrete ``eqx.Module`` leaves its PyTree structure, and therefore
its saved-checkpoint signature, unchanged.
"""

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from einops import reduce
from jaxtyping import Array, Float, PRNGKeyArray

from meristax.core._prng import site_key, split_for_mode
from meristax.core.intermediates import intermediate_indices
from meristax.core.layers._apply import _apply_linear


def _run_stages(
    blocks: Sequence[Any],
    x: jax.Array,
    keys: Sequence[PRNGKeyArray],
    *,
    inference: bool | None,
    indices: Collection[int] = (),
    checkpoint: bool = False,
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Run every stage, retaining only the requested native outputs."""
    outputs = []
    stage_kwargs = {"checkpoint": True} if checkpoint else {}
    for i, (block, key) in enumerate(zip(blocks, keys)):
        x = block(x, inference=inference, key=key, **stage_kwargs)
        if i in indices:
            outputs.append(x)
    return x, tuple(outputs)


class DenseStageFeatures:
    """Forward pass for dense (channel-first) staged models.

    Requires ``blocks``, ``dropout``, ``norm``, and ``head`` attributes.
    """

    # Type-checking-only declarations: these must not be runtime annotations,
    # or Equinox would collect them as dataclass fields on subclasses.
    if TYPE_CHECKING:
        blocks: Any
        dropout: Any
        norm: Any
        head: Any

    def features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        *,
        checkpoint: bool = False,
        **kwargs,
    ) -> Float[Array, "dim height width"]:
        _, *key_blocks = split_for_mode(key, len(self.blocks) + 1, inference=inference)

        x, _ = _run_stages(
            self.blocks, x, key_blocks, inference=inference, checkpoint=checkpoint
        )

        return x

    def intermediate_features(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
        *,
        checkpoint: bool = False,
        **kwargs,
    ) -> tuple[Float[Array, "dim height width"], ...]:
        """Return selected native stage outputs."""

        wanted = intermediate_indices(
            len(self.blocks),
            indices=indices,
            n_last_blocks=n_last_blocks,
        )
        _, *key_blocks = split_for_mode(key, len(self.blocks) + 1, inference=inference)
        _, outputs = _run_stages(
            self.blocks,
            x,
            key_blocks,
            inference=inference,
            indices=wanted,
            checkpoint=checkpoint,
        )
        return outputs

    def __call__(
        self,
        x: Float[Array, "channels height width"],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        *,
        checkpoint: bool = False,
        **kwargs,
    ) -> Float[Array, "num_classes"]:  # noqa: F821
        x = self.features(
            x, inference=inference, key=key, checkpoint=checkpoint, **kwargs
        )
        acc_dtype = jnp.promote_types(x.dtype, jnp.float32)
        pooled = jnp.mean(x, axis=(1, 2), dtype=acc_dtype).astype(x.dtype)
        x = self.norm(pooled)
        # ``dropout`` is the pre-classifier dropout of timm's ConvNeXt head
        # (pool -> norm -> drop -> fc), not a dropout of the feature map.
        x = self.dropout(
            x, inference=inference, key=site_key(key, 1, inference=inference)
        )
        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x


class TokenStemFeatures:
    """Forward pass for token models with a patch stem and dropout.

    Requires ``patch_embed``, ``pos_drop``, ``blocks``, ``norm``, and
    ``head`` attributes.
    """

    if TYPE_CHECKING:
        patch_embed: Any
        pos_drop: Any
        blocks: Any
        norm: Any
        head: Any

    def features(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        key_pd, *keys = split_for_mode(key, 1 + len(self.blocks), inference=inference)

        x = self.patch_embed(x)
        x = self.pos_drop(x, inference=inference, key=key_pd)
        x, _ = _run_stages(self.blocks, x, keys, inference=inference)

        return x

    def intermediate_features(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
        indices: Sequence[int] | None = None,
        n_last_blocks: int | None = None,
    ) -> tuple[Float[Array, "..."], ...]:
        """Return selected native stage outputs."""

        wanted = intermediate_indices(
            len(self.blocks),
            indices=indices,
            n_last_blocks=n_last_blocks,
        )
        key_pd, *keys = split_for_mode(key, 1 + len(self.blocks), inference=inference)
        x = self.patch_embed(x)
        x = self.pos_drop(x, inference=inference, key=key_pd)
        _, outputs = _run_stages(
            self.blocks, x, keys, inference=inference, indices=wanted
        )
        return outputs

    def __call__(
        self,
        x: Float[Array, "..."],
        key: PRNGKeyArray | None = None,
        inference: bool | None = None,
    ) -> Float[Array, "..."]:
        """Features, token-mean pooling, and classification head."""

        x = self.features(x, inference=inference, key=key)
        x = jax.vmap(self.norm)(x)
        x = reduce(x, "s d -> d", "mean")
        x = _apply_linear(self.head, x, key=key, inference=inference)

        return x
