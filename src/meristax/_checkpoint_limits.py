"""Caller-selected resource limits for checkpoint readers."""

from __future__ import annotations

from dataclasses import dataclass, fields

_GIB = 1024**3
_MIB = 1024**2


@dataclass(frozen=True)
class CheckpointLimits:
    """Maximum resources a checkpoint reader may consume.

    Every limit is checked against file sizes and ``safetensors`` headers
    before any tensor payload is read or allocated. Smaller values can be
    supplied at each reader call.
    """

    max_file_bytes: int = 64 * _GIB
    max_shard_count: int = 1024
    max_metadata_bytes: int = 16 * _MIB
    max_tensor_count: int = 1_000_000
    max_tensor_rank: int = 64
    max_tensor_dimension: int = 2**31 - 1
    max_tensor_bytes: int = 64 * _GIB
    max_total_array_bytes: int = 64 * _GIB

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field.name} must be a positive integer.")


DEFAULT_CHECKPOINT_LIMITS = CheckpointLimits()


def limit_error(label: str, field: str, actual: int, limit: int) -> ValueError:
    """The error for *label*, whose *actual* size exceeds ``CheckpointLimits.<field>``.

    It names the field to raise, since a legitimately large checkpoint, such
    as a 7B model, is refused by the same check as a hostile one.
    """

    return ValueError(
        f"{label} exceeds CheckpointLimits.{field}={limit} with {actual}; pass "
        f"limits=CheckpointLimits({field}=...) if the source is trusted."
    )


def resolve_limits(limits: CheckpointLimits | None) -> CheckpointLimits:
    """Return the caller's limits, or the defaults when *limits* is ``None``."""

    if limits is None:
        return DEFAULT_CHECKPOINT_LIMITS
    if not isinstance(limits, CheckpointLimits):
        raise TypeError("limits must be a CheckpointLimits instance.")
    return limits
