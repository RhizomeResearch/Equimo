import importlib

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from meristax.core.factory import build_model_variant
from meristax.core.layers.activation import get_act
from meristax.serialization import CheckpointLimits, save_model
from support.hub import install_fake_hub, use_manifest


class _ToyModel(eqx.Module):
    width: int = eqx.field(static=True)

    def __init__(self, width: int, *, key):
        del key
        self.width = width


class _ToyClassifier(eqx.Module):
    backbone: eqx.nn.Linear
    head: eqx.nn.Linear

    def __init__(self, width: int, num_classes: int, *, key):
        backbone_key, head_key = jr.split(key)
        self.backbone = eqx.nn.Linear(width, width, key=backbone_key)
        self.head = eqx.nn.Linear(width, num_classes, key=head_key)


@pytest.fixture
def loads(monkeypatch):
    """Record pretrained loads instead of downloading, returning the built model."""

    calls = []

    def load_built(make, identifier, **options):
        calls.append((identifier, options))
        return make()

    monkeypatch.setattr("meristax.serialization._load_built", load_built)
    return calls


@pytest.mark.parametrize(
    ("published", "message"),
    [
        ({"other"}, "Supported Toy pretrained variants: other"),
        ({"other", "published"}, "Supported Toy pretrained variants: mapped, other"),
        (set(), "No Toy variant has published pretrained weights"),
    ],
)
def test_rejects_variants_the_manifest_does_not_publish_before_construction(
    monkeypatch, published, message
):
    constructed = False

    def model_cls(**kwargs):
        nonlocal constructed
        constructed = True
        return _ToyModel(**kwargs)

    use_manifest(monkeypatch, {name: {} for name in published})
    with pytest.raises(ValueError, match=message):
        build_model_variant(
            model_cls,
            {
                "tiny": ({"width": 1}, {}),
                "other": ({"width": 2}, {}),
                "mapped": ({"width": 3}, {}),
            },
            "tiny",
            pretrained=True,
            pretrained_identifiers={"mapped": "published"},
            pretrained_label="Toy",
        )

    assert not constructed


def test_rejects_pretrained_overrides_before_construction(monkeypatch):
    constructed = False

    def model_cls(**kwargs):
        nonlocal constructed
        constructed = True
        return _ToyModel(**kwargs)

    use_manifest(monkeypatch, {"tiny": {}})
    with pytest.raises(ValueError, match=r"overrides; got: depth, width\."):
        build_model_variant(
            model_cls,
            {"tiny": ({"width": 1}, {})},
            "tiny",
            pretrained=True,
            pretrained_label="Toy",
            allow_pretrained_overrides=False,
            depth=3,
            width=2,
        )

    assert not constructed


def test_maps_pretrained_identifier_and_allows_overrides_by_default(monkeypatch, loads):
    use_manifest(monkeypatch, {"published": {}})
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
    assert [identifier for identifier, _ in loads] == ["published"]
    assert loads[0][1]["inference_mode"] is False


def test_forwards_loading_options(monkeypatch, loads):
    use_manifest(monkeypatch, {"tiny": {}})
    options = {
        "dtype": jnp.bfloat16,
        "device": jax.devices("cpu")[0],
        "ignore_mismatched_head": True,
        "verify": "strict",
        "revision": "main",
        "limits": CheckpointLimits(max_tensor_count=7),
    }

    build_model_variant(
        _ToyModel, {"tiny": ({"width": 1}, {})}, "tiny", pretrained=True, **options
    )

    assert loads == [("tiny", options | {"inference_mode": True})]


@pytest.mark.parametrize(
    "option",
    [
        {"dtype": jnp.bfloat16},
        {"device": jax.devices("cpu")[0]},
        {"ignore_mismatched_head": True},
        {"verify": "fast"},
        {"revision": "main"},
        {"limits": CheckpointLimits()},
    ],
)
def test_loading_options_require_pretrained(option):
    with pytest.raises(
        ValueError,
        match=rf"Loading options \({next(iter(option))}\) need pretrained=True",
    ):
        build_model_variant(_ToyModel, {"tiny": ({"width": 1}, {})}, "tiny", **option)


def test_pretrained_variant_streams_published_weights_into_a_traced_model(
    tmp_path, monkeypatch
):
    hub = install_fake_hub(tmp_path, monkeypatch)
    trained = _ToyClassifier(4, 3, key=jr.PRNGKey(1))
    hub.publish("RhizomeResearch/toy", save_model(tmp_path / "toy", trained, {}))
    use_manifest(monkeypatch, {"toy": hub.manifest_entry("RhizomeResearch/toy")})
    registry = {"toy": ({"width": 4}, {"num_classes": 3})}
    built = []

    def model_cls(**kwargs):
        built.append(kwargs)
        return _ToyClassifier(**kwargs)

    model = build_model_variant(
        model_cls, registry, "toy", pretrained=True, dtype=jnp.bfloat16
    )

    assert model.backbone.weight.dtype == jnp.bfloat16
    np.testing.assert_array_equal(
        model.head.weight, trained.head.weight.astype(jnp.bfloat16)
    )
    resized = build_model_variant(
        model_cls,
        registry,
        "toy",
        pretrained=True,
        num_classes=5,
        ignore_mismatched_head=True,
        key=jr.PRNGKey(7),
    )
    np.testing.assert_array_equal(resized.backbone.weight, trained.backbone.weight)
    np.testing.assert_array_equal(
        resized.head.weight, _ToyClassifier(4, 5, key=jr.PRNGKey(7)).head.weight
    )


def test_family_factory_forwards_loading_options_to_a_resized_head(
    tmp_path, monkeypatch
):
    from meristax.vision.models import convnext_atto

    hub = install_fake_hub(tmp_path, monkeypatch)
    dimensions = {"depths": [1, 1, 1, 1], "dims": [8, 16, 32, 64]}
    trained = convnext_atto(**dimensions, num_classes=3, key=jr.PRNGKey(1))
    hub.publish("RhizomeResearch/atto", save_model(tmp_path / "atto", trained, {}))
    use_manifest(
        monkeypatch, {"convnext_atto": hub.manifest_entry("RhizomeResearch/atto")}
    )

    model = convnext_atto(
        pretrained=True,
        **dimensions,
        num_classes=10,
        ignore_mismatched_head=True,
        dtype=jnp.bfloat16,
        verify="strict",
    )

    assert model.head.weight.shape == (10, 64)
    assert model.head.weight.dtype == jnp.bfloat16
    np.testing.assert_array_equal(
        model.norm.weight, trained.norm.weight.astype(jnp.bfloat16)
    )
    with pytest.raises(ValueError, match="ignore_mismatched_head"):
        convnext_atto(pretrained=True, **dimensions, num_classes=10)


def test_pretrained_variant_ignores_a_local_directory_of_the_same_name(
    tmp_path, monkeypatch
):
    hub = install_fake_hub(tmp_path, monkeypatch)
    published = _ToyClassifier(4, 3, key=jr.PRNGKey(1))
    hub.publish(
        "RhizomeResearch/toy", save_model(tmp_path / "published", published, {})
    )
    use_manifest(monkeypatch, {"toy": hub.manifest_entry("RhizomeResearch/toy")})
    monkeypatch.chdir(tmp_path)
    save_model(tmp_path / "toy", _ToyClassifier(4, 3, key=jr.PRNGKey(2)), {})

    model = build_model_variant(
        _ToyClassifier,
        {"toy": ({"width": 4}, {"num_classes": 3})},
        "toy",
        pretrained=True,
    )

    np.testing.assert_array_equal(model.head.weight, published.head.weight)
    assert [name for _, name, _, _ in hub.downloads] == [
        "config.json",
        "model.safetensors",
    ]


@pytest.mark.parametrize(
    ("factory_name", "identifier"),
    [
        ("convnext_a", "convnext_atto"),
        ("convnextv2_a", "convnextv2_atto"),
        ("convnext_z_ols", "convnext_zepto_rms_ols"),
    ],
)
def test_convnext_pretrained_factories_preserve_exact_gelu(
    monkeypatch, loads, factory_name, identifier
):
    from meristax.vision import models

    use_manifest(monkeypatch, {identifier: {}})
    factory = getattr(models, factory_name)
    dimensions = {"depths": [1, 1, 1, 1], "dims": [8, 16, 32, 64]}
    # Abstract builds keep the static activation fields without allocating weights.
    model = eqx.filter_eval_shape(
        factory, pretrained=True, inference_mode=False, **dimensions
    )
    arr = jnp.array([-2.0, -1.0, 1.0, 2.0])
    expected = get_act("exactgelu")(arr)

    assert [(name, options["inference_mode"]) for name, options in loads] == [
        (identifier, False)
    ]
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
    loads, factory_name, label
):
    from meristax.vision import models

    with pytest.raises(
        ValueError, match=rf"not published in this release of Meristax .*{label} "
    ):
        getattr(models, factory_name)(pretrained=True)
    assert loads == []


@pytest.mark.parametrize(
    ("module", "factory_name", "variant", "label"),
    [
        ("meristax.vision.models", "convnext_atto", "convnext_atto", "ConvNeXt"),
        ("meristax.vision.models", "dinov2_vits14_reg", "dinov2_vits14_reg", "ViT"),
        ("meristax.vision.models", "sam31_multiplex", "sam31_multiplex", "SAM 3.1"),
        ("meristax.language", "sam31_text", "sam31_text", "SAM 3.1 text"),
        (
            "meristax.audio.models",
            "ast_base_patch16_audioset_10_10_0_4593",
            "ast_base_patch16_audioset_10_10_0_4593",
            "AST",
        ),
        ("meristax.tabular.models", "tabpfn", "tabpfn", "TabPFN"),
        ("meristax.timeseries.models", "t0", "t0", "T0"),
    ],
)
def test_published_families_reject_variants_missing_from_the_manifest(
    monkeypatch, loads, module, factory_name, variant, label
):
    factory = getattr(importlib.import_module(module), factory_name)
    use_manifest(monkeypatch)

    with pytest.raises(
        ValueError,
        match=rf"Pretrained weights for '{variant}' are not published in this "
        rf"release .* No {label} variant has published pretrained weights\.",
    ):
        factory(pretrained=True, dtype=jnp.bfloat16)
    assert loads == []


def test_mapped_published_identifier_loads_with_default_guard(monkeypatch, loads):
    from meristax.tabular.models import tabpfn

    use_manifest(monkeypatch, {"tabpfn_v3_classifier_default": {}})
    eqx.filter_eval_shape(tabpfn, pretrained=True)

    assert [identifier for identifier, _ in loads] == ["tabpfn_v3_classifier_default"]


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
    monkeypatch, loads, identifier, num_classes
):
    from meristax.vision import models

    use_manifest(monkeypatch, {identifier: {}})
    model = eqx.filter_eval_shape(
        getattr(models, identifier),
        pretrained=True,
        depths=[1, 1, 1, 1],
        dims=[8, 16, 32, 64],
    )
    assert [name for name, _ in loads] == [identifier]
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
    monkeypatch, loads, identifier, expected_depths, expected_dims
):
    from meristax.vision import models

    use_manifest(monkeypatch, {identifier: {}})
    factory = getattr(models, identifier)
    abstract = eqx.filter_eval_shape(factory, pretrained=False)
    assert [len(stage.blocks) for stage in abstract.blocks] == expected_depths
    assert [stage.downsample.conv.out_channels for stage in abstract.blocks] == (
        expected_dims
    )
    assert isinstance(abstract.head, eqx.nn.Identity)
    assert abstract.norm.shape == (expected_dims[-1],)

    tiny = eqx.filter_eval_shape(
        factory,
        pretrained=True,
        inference_mode=False,
        depths=[1, 1, 1, 1],
        dims=[8, 16, 32, 64],
    )
    assert [(name, options["inference_mode"]) for name, options in loads] == [
        (identifier, False)
    ]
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
