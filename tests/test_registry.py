"""Contracts for the model registry and every public layer registry."""

import equinox as eqx
import pytest

import meristax.registry as registry
from meristax.registry import get_model_cls, register_model
from cases.layer_cases import LAYER_REGISTRY_CASES


@pytest.fixture
def model_registry(monkeypatch):
    """Give the test a copy of the model registry, dropping its registrations."""
    # Built-ins register at import time, which happens only once per process: import them into the real registry
    # first so an import triggered inside the test cannot strand them in the throwaway copy.
    registry._import_builtin_models(None)
    copy = {name: dict(entries) for name, entries in registry._MODEL_REGISTRY.items()}
    monkeypatch.setattr(registry, "_MODEL_REGISTRY", copy)
    return copy


@pytest.mark.parametrize(
    ("name", "key"),
    [(None, "custommodel"), ("My_Custom_Net", "my_custom_net")],
    ids=["class-name", "custom-name"],
)
def test_register_model_stores_lowercased_names(model_registry, name, key):
    @register_model(name)
    class CustomModel(eqx.Module):
        pass

    assert model_registry[key] == {None: CustomModel}
    assert get_model_cls(key.upper()) is CustomModel


def test_register_model_rejects_non_modules(model_registry):
    with pytest.raises(TypeError, match="must be a subclass of eqx.Module"):

        @register_model()
        class NotAModule:
            pass


def test_register_model_rejects_duplicate_names(model_registry):
    @register_model()
    class UniqueModel(eqx.Module):
        pass

    with pytest.raises(ValueError, match="already registered"):

        @register_model(name="UniqueModel")
        class AnotherModel(eqx.Module):
            pass


def test_same_name_in_two_modalities_needs_a_modality(model_registry):
    @register_model("shared_test_model", modality="vision")
    class SharedVisionModel(eqx.Module):
        pass

    @register_model("shared_test_model", modality="Language")
    class SharedLanguageModel(eqx.Module):
        pass

    assert get_model_cls("shared_test_model", modality="vision") is SharedVisionModel
    assert (
        get_model_cls("shared_test_model", modality="LANGUAGE") is SharedLanguageModel
    )
    with pytest.raises(ValueError, match="Ambiguous model class"):
        get_model_cls("shared_test_model")
    with pytest.raises(ValueError, match="Unknown modality 'audio'"):
        get_model_cls("shared_test_model", modality="audio")


@pytest.mark.parametrize(
    "name",
    [
        "vit",
        "VIT",
        "mlla",
        "vssd",
        "shvit",
        "fastervit",
        "partialformer",
        "iformer",
        "mobilenetv3",
        "reduceformer",
    ],
)
def test_get_model_cls_resolves_builtin_models(name):
    import meristax.vision.models as mxvm

    cls = get_model_cls(name)

    assert issubclass(cls, eqx.Module)
    assert cls.__module__.startswith("meristax.vision.models.")
    assert getattr(mxvm, cls.__name__) is cls


def test_get_model_cls_passes_classes_through():
    assert get_model_cls(eqx.nn.Linear) is eqx.nn.Linear


def test_get_model_cls_lists_available_names_for_unknown_ones():
    with pytest.raises(ValueError, match="Unknown model class.*Available: .*'vit'"):
        get_model_cls("nonexistent_model_xyz")


REGISTERING_CASES = tuple(
    case for case in LAYER_REGISTRY_CASES if case.register is not None
)


@pytest.mark.parametrize("case", LAYER_REGISTRY_CASES, ids=lambda case: case.scope)
def test_every_layer_alias_resolves_case_insensitively(case):
    assert case.registry, f"{case.scope} unexpectedly has no registered layers"

    for alias, implementation in case.registry.items():
        assert alias == alias.lower()
        assert case.resolve(alias.upper()) is implementation
        assert case.resolve(implementation) is implementation


@pytest.fixture(params=REGISTERING_CASES, ids=lambda case: case.scope)
def registering_case(request):
    """Yield a registry case and drop the test's registrations afterwards."""
    case = request.param
    snapshot = dict(case.registry)
    yield case
    case.registry.clear()
    case.registry.update(snapshot)


def test_register_uses_lowercased_class_name(registering_case):
    @registering_case.register()
    class CustomLayer(eqx.Module):
        pass

    assert registering_case.registry["customlayer"] is CustomLayer
    assert registering_case.resolve("customlayer") is CustomLayer


def test_register_uses_lowercased_custom_name(registering_case):
    @registering_case.register(name="MySuperLayer")
    class CustomLayer(eqx.Module):
        pass

    assert registering_case.registry["mysuperlayer"] is CustomLayer
    assert registering_case.resolve("mysuperlayer") is CustomLayer


def test_register_rejects_non_modules(registering_case):
    with pytest.raises(TypeError, match="must be a subclass of eqx.Module"):

        @registering_case.register()
        class NotAModule:
            pass


def test_register_rejects_duplicate_names(registering_case):
    @registering_case.register()
    class DuplicateLayer(eqx.Module):
        pass

    with pytest.raises(ValueError, match="already registered"):

        @registering_case.register(name="DuplicateLayer")
        class AnotherLayer(eqx.Module):
            pass
