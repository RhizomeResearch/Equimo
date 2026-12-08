"""Pytest fixtures for fine-tuning tests.

Models are immutable PyTrees, so each worker builds every fixture model once.
"""

from __future__ import annotations

import jax.random as jr
import pytest

from finetune.fixtures import (
    DeclaredFlatGraphModel,
    FlatGraphModel,
    TinyASTLikeEncoder,
    TinyConvNeXtLike,
    TinyLinearMLP,
    TinyTextEncoder,
    TinyVisionTransformer,
)


@pytest.fixture(scope="session")
def finetune_key():
    return jr.PRNGKey(0)


@pytest.fixture(scope="session")
def flat_graph_model(finetune_key):
    return FlatGraphModel(key=finetune_key)


@pytest.fixture(scope="session")
def declared_flat_graph_model(finetune_key):
    return DeclaredFlatGraphModel(key=finetune_key)


@pytest.fixture(scope="session")
def tiny_ast_like_encoder(finetune_key):
    return TinyASTLikeEncoder(key=finetune_key)


@pytest.fixture(scope="session")
def tiny_convnext_like(finetune_key):
    return TinyConvNeXtLike(key=finetune_key)


@pytest.fixture(scope="session")
def tiny_linear_mlp(finetune_key):
    return TinyLinearMLP(key=finetune_key)


@pytest.fixture(scope="session")
def tiny_text_encoder(finetune_key):
    return TinyTextEncoder(key=finetune_key)


@pytest.fixture(scope="session")
def tiny_vision_transformer(finetune_key):
    return TinyVisionTransformer(key=finetune_key)
