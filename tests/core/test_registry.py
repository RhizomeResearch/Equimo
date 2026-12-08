"""Tests for the layer-registry helpers in meristax.core.layers._registry."""

import equinox as eqx
import pytest

from meristax.core.layers._registry import (
    _resolve_from_registries,
    make_get,
    make_register,
)


class _Alpha(eqx.Module):
    pass


class _Beta(eqx.Module):
    pass


def test_register_names_classes_and_guards_collisions():
    registry = {}
    register = make_register(registry)

    # The decorator returns the class itself, under its lowercased name by default.
    assert register()(_Alpha) is _Alpha
    assert register(name="Shared")(_Beta) is _Beta
    assert registry == {"_alpha": _Alpha, "shared": _Beta}

    with pytest.raises(ValueError, match="already registered"):
        register(name="shared")(_Alpha)
    assert registry["shared"] is _Beta
    register(name="shared", force=True)(_Alpha)
    assert registry["shared"] is _Alpha

    with pytest.raises(TypeError, match="subclass of eqx.Module"):
        register(name="plain")(object)
    assert "plain" not in registry


def test_get_resolves_names_case_insensitively_and_passes_classes_through():
    get = make_get({"alpha": _Alpha}, kind="widget", plural="widgets")

    assert get("ALPHA") is _Alpha
    assert get(_Beta) is _Beta
    with pytest.raises(
        ValueError,
        match=r"unknown widget string: 'beta'\. Available widgets: \['alpha'\]",
    ):
        get("beta")


def test_resolve_passes_classes_through_and_normalizes_case():
    registries = (("test", {"alpha": _Alpha}),)

    assert _resolve_from_registries(_Beta, registries, scope="test layer") is _Beta
    assert _resolve_from_registries("ALPHA", registries, scope="test layer") is _Alpha


def test_resolve_collision_requires_an_explicit_policy():
    registries = (("first", {"shared": _Alpha}), ("second", {"shared": _Beta}))

    with pytest.raises(ValueError, match="ambiguous.*first.*second"):
        _resolve_from_registries("shared", registries, scope="test layer")

    assert (
        _resolve_from_registries(
            "shared", registries, scope="test layer", collision_policy="first"
        )
        is _Alpha
    )


def test_resolve_unknown_name_lists_only_supplied_registries():
    registries = (("first", {"alpha": _Alpha}), ("second", {"beta": _Beta}))

    with pytest.raises(ValueError, match=r"Available: \['alpha', 'beta'\]"):
        _resolve_from_registries("missing", registries, scope="test layer")
