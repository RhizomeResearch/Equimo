from typing import TYPE_CHECKING

__version__ = "3.0.0"

if TYPE_CHECKING:
    from meristax.serialization import from_pretrained, from_pretrained_with_state

__all__ = ["__version__", "from_pretrained", "from_pretrained_with_state"]


def __getattr__(name: str) -> object:
    # Only the lazy loaders reach here, since __version__ is a module global.
    # They import JAX and Equinox, which `import meristax` alone should not pay for.
    if name in __all__:
        from meristax import serialization

        return getattr(serialization, name)
    raise AttributeError(f"module 'meristax' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
