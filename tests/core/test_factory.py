import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from meristax._pretrained import PRETRAINED_ARCHIVE_SHA256
from meristax.core.factory import build_model_variant
from meristax.core.layers.activation import get_act


class _ToyModel(eqx.Module):
    width: int = eqx.field(static=True)

    def __init__(self, width: int, *, key):
        del key
        self.width = width


def test_rejects_unsupported_pretrained_variant_before_construction():
    constructed = False

    def model_cls(**kwargs):
        nonlocal constructed
        constructed = True
        return _ToyModel(**kwargs)

    with pytest.raises(ValueError, match="Supported Toy pretrained variants: other"):
        build_model_variant(
            model_cls,
            {"tiny": ({"width": 1}, {})},
            "tiny",
            pretrained=True,
            pretrained_variants=frozenset({"other"}),
            pretrained_label="Toy",
        )

    assert not constructed


@pytest.mark.parametrize(
    ("published", "message"),
    [
        ({"other"}, "Supported Toy pretrained variants: other"),
        (set(), "No Toy variant has published pretrained weights"),
    ],
)
def test_defaults_pretrained_variants_to_published_archives(
    monkeypatch, published, message
):
    constructed = False

    def model_cls(**kwargs):
        nonlocal constructed
        constructed = True
        return _ToyModel(**kwargs)

    for name in published:
        monkeypatch.setitem(PRETRAINED_ARCHIVE_SHA256, name, "0" * 64)
    with pytest.raises(ValueError, match=message):
        build_model_variant(
            model_cls,
            {"tiny": ({"width": 1}, {}), "other": ({"width": 2}, {})},
            "tiny",
            pretrained=True,
            pretrained_label="Toy",
        )

    assert not constructed


def test_rejects_pretrained_overrides_before_construction():
    constructed = False

    def model_cls(**kwargs):
        nonlocal constructed
        constructed = True
        return _ToyModel(**kwargs)

    with pytest.raises(ValueError, match=r"overrides; got: depth, width\."):
        build_model_variant(
            model_cls,
            {"tiny": ({"width": 1}, {})},
            "tiny",
            pretrained=True,
            pretrained_variants=frozenset({"tiny"}),
            pretrained_label="Toy",
            allow_pretrained_overrides=False,
            depth=3,
            width=2,
        )

    assert not constructed


def test_maps_pretrained_identifier_and_allows_overrides_by_default(monkeypatch):
    loaded = {}

    def fake_load_weights(model, *, identifier, inference_mode):
        loaded.update(identifier=identifier, inference_mode=inference_mode)
        return model

    monkeypatch.setattr("meristax.serialization.load_weights", fake_load_weights)
    monkeypatch.setitem(PRETRAINED_ARCHIVE_SHA256, "published", "0" * 64)
    model = build_model_variant(
        _ToyModel,
        {"default": ({"width": 1}, {})},
        "default",
        pretrained=True,
        inference_mode=False,
        pretrained_identifiers={"default": "published"},
        width=2,
    )

    assert model.width == 2
    assert loaded == {"identifier": "published", "inference_mode": False}


@pytest.mark.parametrize(
    ("factory_name", "identifier"),
    [
        ("convnext_a", "convnext_atto"),
        ("convnextv2_a", "convnextv2_atto"),
        ("convnext_z_ols", "convnext_zepto_rms_ols"),
    ],
)
def test_convnext_pretrained_factories_preserve_exact_gelu(
    monkeypatch, factory_name, identifier
):
    import meristax.vision.models as models

    loaded = {}

    def load_weights(model, **kwargs):
        loaded.update(kwargs)
        return model

    monkeypatch.setattr("meristax.serialization.load_weights", load_weights)
    factory = getattr(models, factory_name)
    dimensions = {"depths": [1, 1, 1, 1], "dims": [8, 16, 32, 64]}
    # Abstract builds keep the static activation fields without allocating weights.
    model = eqx.filter_eval_shape(
        factory, pretrained=True, inference_mode=False, **dimensions
    )
    arr = jnp.array([-2.0, -1.0, 1.0, 2.0])
    expected = get_act("exactgelu")(arr)

    assert loaded == {"identifier": identifier, "inference_mode": False}
    np.testing.assert_array_equal(model.blocks[0].blocks[0].act(arr), expected)
    if identifier.endswith("_ols"):
        np.testing.assert_array_equal(model.blocks[0].downsample.act(arr), expected)

    # Random initialization retains the existing approximate GELU default.
    untrained = eqx.filter_eval_shape(factory, pretrained=False, **dimensions)
    np.testing.assert_array_equal(
        untrained.blocks[0].blocks[0].act(arr), get_act("gelu")(arr)
    )


@pytest.mark.parametrize(
    ("factory_name", "label"),
    [
        ("convnext_xxlarge", "ConvNeXt"),
        ("vit_tiny_patch16_224", "ViT"),
        ("vit5_small", "ViT"),
        ("mobilenetv3_small", "MobileNetV3"),
        ("lowformer_backbone_b0", "LowFormer"),
        ("reduceformer_backbone_b1", "ReduceFormer"),
        ("attnet_xxs", "AttNet"),
        ("deq_convnext_t", "DEQ"),
        ("iformer_t", "IFormer"),
    ],
)
def test_unpublished_factories_reject_pretrained_without_download(
    monkeypatch, factory_name, label
):
    import meristax.vision.models as models

    def load_weights(model, **kwargs):
        pytest.fail(f"unexpected download of {kwargs.get('identifier')!r}")

    monkeypatch.setattr("meristax.serialization.load_weights", load_weights)
    with pytest.raises(
        ValueError, match=rf"No pretrained weights are available.* {label} "
    ):
        getattr(models, factory_name)(pretrained=True)


def test_mapped_published_identifier_loads_with_default_guard(monkeypatch):
    from meristax.tabular.models import tabpfn

    loaded = {}

    def load_weights(model, **kwargs):
        loaded.update(kwargs)
        return model

    monkeypatch.setattr("meristax.serialization.load_weights", load_weights)
    eqx.filter_eval_shape(tabpfn, pretrained=True)

    assert loaded == {
        "identifier": "tabpfn_v3_classifier_default",
        "inference_mode": True,
    }


@pytest.mark.parametrize(
    ("identifier", "num_classes"),
    [
        ("convnextv2_atto_fcmae", 0),
        ("convnext_nano_in12k", 11821),
        ("convnext_tiny_fb_in22k", 21841),
        ("convnextv2_nano_fcmae_ft_in22k_in1k_384", 1000),
    ],
)
def test_convnext_tagged_factories_select_checkpoint_heads(
    monkeypatch, identifier, num_classes
):
    import meristax.vision.models as models

    def load_weights(model, **kwargs):
        assert kwargs["identifier"] == identifier
        return model

    monkeypatch.setattr("meristax.serialization.load_weights", load_weights)
    model = eqx.filter_eval_shape(
        getattr(models, identifier),
        pretrained=True,
        depths=[1, 1, 1, 1],
        dims=[8, 16, 32, 64],
    )
    if num_classes == 0:
        assert isinstance(model.head, eqx.nn.Identity)
    else:
        assert model.head.weight.shape == (num_classes, 64)
    arr = jnp.array([-2.0, 2.0])
    np.testing.assert_array_equal(
        model.blocks[0].blocks[0].act(arr), get_act("exactgelu")(arr)
    )


@pytest.mark.parametrize(
    ("identifier", "expected_depths", "expected_dims"),
    [
        ("dinov3_convnext_tiny_pretrain_lvd1689m", [3, 3, 9, 3], [96, 192, 384, 768]),
        ("dinov3_convnext_small_pretrain_lvd1689m", [3, 3, 27, 3], [96, 192, 384, 768]),
        (
            "dinov3_convnext_base_pretrain_lvd1689m",
            [3, 3, 27, 3],
            [128, 256, 512, 1024],
        ),
        (
            "dinov3_convnext_large_pretrain_lvd1689m",
            [3, 3, 27, 3],
            [192, 384, 768, 1536],
        ),
    ],
)
def test_dinov3_convnext_factories_build_headless_exactgelu_backbones(
    monkeypatch, identifier, expected_depths, expected_dims
):
    import meristax.vision.models as models

    factory = getattr(models, identifier)
    abstract = eqx.filter_eval_shape(factory, pretrained=False)
    assert [len(stage.blocks) for stage in abstract.blocks] == expected_depths
    assert [stage.downsample.conv.out_channels for stage in abstract.blocks] == (
        expected_dims
    )
    assert isinstance(abstract.head, eqx.nn.Identity)
    assert abstract.norm.shape == (expected_dims[-1],)

    loaded = {}

    def fake_load_weights(model, **kwargs):
        loaded.update(kwargs)
        return model

    monkeypatch.setattr("meristax.serialization.load_weights", fake_load_weights)
    tiny = eqx.filter_eval_shape(
        factory,
        pretrained=True,
        inference_mode=False,
        depths=[1, 1, 1, 1],
        dims=[8, 16, 32, 64],
    )
    assert loaded == {"identifier": identifier, "inference_mode": False}
    assert isinstance(tiny.head, eqx.nn.Identity)
    arr = jnp.array([-2.0, 2.0])
    np.testing.assert_array_equal(
        tiny.blocks[0].blocks[0].act(arr), get_act("exactgelu")(arr)
    )

    classified = eqx.filter_eval_shape(
        factory,
        pretrained=False,
        num_classes=10,
        drop_path_rate=0.1,
        depths=[1, 1, 1, 1],
        dims=[8, 16, 32, 64],
    )
    assert isinstance(classified.head, eqx.nn.Linear)
    assert classified.head.weight.shape == (10, 64)
