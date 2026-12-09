"""Shared typing helpers for fine-tuning infrastructure."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from meristax.core.tags import Path

type PyTree = Any
type FilterSpec = Any
type LeafPredicate = Callable[[Path, Any], bool]
# Lives here rather than in `heads` so PEFT modules can name it without importing `heads`.
ActivationName = Literal["gelu", "relu", "silu", "tanh", "identity"]

__all__ = ("FilterSpec", "LeafPredicate", "Path", "PyTree")
