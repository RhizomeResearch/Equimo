"""PEFT delta save/load tests: LoRA family, other methods, and compatibility errors."""

from __future__ import annotations

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import pytest

import meristax.finetune as mxft
from meristax.vision.models import VisionTransformer

from finetune.fixtures import TinyVisionTransformer


def _trained_like_lora(model):
    lora = mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    module = lora.blocks[0].attn.proj
    module = eqx.tree_at(
        lambda m: m.lora_B,
        module,
        jnp.ones_like(module.lora_B) * 0.01,
    )
    return eqx.tree_at(lambda m: m.blocks[0].attn.proj, lora, module)


@pytest.mark.parametrize(
    "spec, needs_base",
    (
        (mxft.TrainableSpec(mode="peft", train_head=False), False),
        (mxft.TrainableSpec(mode="peft"), True),
        (mxft.TrainableSpec(mode="peft", train_head=False, train_bias=True), True),
        (mxft.TrainableSpec(mode="full"), True),
    ),
    ids=("adapters-only", "head", "bias", "full"),
)
def test_save_delta_requires_base_model_only_for_unrepresentable_trainables(
    tmp_path, spec, needs_base
):
    lora = _trained_like_lora(TinyVisionTransformer(key=jr.PRNGKey(0)))
    path = tmp_path / "delta.eqft"

    if needs_base:
        with pytest.raises(ValueError, match="requires base_model"):
            mxft.save_delta(lora, path, spec=spec)
    else:
        mxft.save_delta(lora, path, spec=spec)
        assert path.exists()


def test_lora_delta_roundtrip(tmp_path):
    model = TinyVisionTransformer(key=jr.PRNGKey(0))
    lora = _trained_like_lora(model)
    x = jnp.ones((2, 3))
    path = tmp_path / "delta.eqft"

    mxft.save_delta(lora, path)
    loaded = mxft.load_delta(model, path)

    assert jnp.allclose(lora(x), loaded(x), atol=1e-6)


class _StoredFreqs(eqx.Module):
    """``VisionRoPE`` as models before Equimo 2.8 held it."""

    freqs: jax.Array


def _rope_vision_transformer(*, base: float = 100.0):
    return VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=16,
        patch_size=8,
        num_heads=2,
        depths=[1],
        num_classes=2,
        use_local_pos_embed=True,
        local_pos_embed_config_patch={
            "strategy": "period",
            "base": base,
            "normalize_coords": "separate",
            "dtype": jnp.float32,
        },
        key=jr.PRNGKey(0),
    )


def test_lora_delta_saved_with_stored_rope_frequencies_loads(tmp_path):
    model = _rope_vision_transformer()
    old_base = eqx.tree_at(
        lambda base: base.local_pos_embed.patch_rope,
        model,
        _StoredFreqs(model.local_pos_embed.patch_rope.freqs),
    )
    old_lora = mxft.apply_lora(old_base, mxft.LoRAConfig(rank=2), key=jr.PRNGKey(1))
    path = tmp_path / "delta.eqft"
    bundle = mxft.save_delta(old_lora, path)
    assert bundle.architecture_hash and bundle.base_checkpoint_id

    loaded = mxft.load_delta(model, path)

    assert jnp.array_equal(
        loaded.blocks[0].blocks[0].attn.qkv.lora_A,
        old_lora.blocks[0].blocks[0].attn.qkv.lora_A,
    )


def test_delta_that_changed_stored_rope_frequencies_raises_targeted_error(tmp_path):
    model = _rope_vision_transformer()
    freqs = model.local_pos_embed.patch_rope.freqs
    old_base = eqx.tree_at(
        lambda base: base.local_pos_embed.patch_rope, model, _StoredFreqs(freqs)
    )
    # Weight decay shrank the stored frequencies during a full fine-tune.
    old_trained = eqx.tree_at(
        lambda trained: trained.local_pos_embed.patch_rope.freqs, old_base, freqs * 0.9
    )
    path = tmp_path / "full.eqft"
    mxft.save_delta(
        old_trained, path, base_model=old_base, spec=mxft.TrainableSpec(mode="full")
    )

    with pytest.raises(
        mxft.FineTuneBundleError,
        match=r"local_pos_embed\.patch_rope\.freqs.*equimo<2\.8",
    ):
        mxft.load_delta(model, path)


def test_lora_delta_incompatible_shape_raises(tmp_path):
    model = TinyVisionTransformer(key=jr.PRNGKey(0))
    lora = _trained_like_lora(model)
    incompatible = TinyVisionTransformer(dim=5, hidden_dim=10, key=jr.PRNGKey(1))
    path = tmp_path / "delta.eqft"
    mxft.save_delta(lora, path)

    with pytest.raises(mxft.FineTuneBundleError, match="architecture hash mismatch"):
        mxft.load_delta(incompatible, path)


def test_lora_delta_rejects_a_base_with_other_rope_periods(tmp_path):
    model = _rope_vision_transformer()
    other = _rope_vision_transformer(base=1000.0)
    lora = mxft.apply_lora(model, mxft.LoRAConfig(rank=2), key=jr.PRNGKey(1))
    path = tmp_path / "delta.eqft"
    mxft.save_delta(lora, path)

    arrays = [
        jtu.tree_leaves(eqx.filter(base, eqx.is_array)) for base in (model, other)
    ]
    assert all(jnp.array_equal(a, b) for a, b in zip(*arrays, strict=True))
    with pytest.raises(mxft.FineTuneBundleError, match="base checkpoint mismatch"):
        mxft.load_delta(other, path)


@pytest.mark.parametrize("method", ("adalora", "lora_fa", "fourierft"))
def test_lora_family_delta_roundtrip(method, tmp_path):
    model = TinyVisionTransformer(key=jr.PRNGKey(0))
    target = mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0)

    if method == "adalora":
        adapted = mxft.apply_adalora(
            model,
            mxft.AdaLoRAConfig(rank=2, target=target),
            key=jr.PRNGKey(1),
        )
        module = adapted.blocks[0].attn.proj
        module = eqx.tree_at(
            lambda item: item.singular,
            module,
            jnp.asarray([0.1, -0.2], dtype=module.singular.dtype),
        )
        adapted = eqx.tree_at(lambda item: item.blocks[0].attn.proj, adapted, module)
        expected_type = mxft.AdaLoRAModule
        trained_leaf = "singular"
    elif method == "lora_fa":
        adapted = mxft.apply_lora_fa(
            model,
            mxft.LoRAFAConfig(rank=2, target=target),
            key=jr.PRNGKey(1),
        )
        module = adapted.blocks[0].attn.proj
        module = eqx.tree_at(
            lambda item: item.lora_fa_B,
            module,
            jnp.full_like(module.lora_fa_B, 0.05),
        )
        adapted = eqx.tree_at(lambda item: item.blocks[0].attn.proj, adapted, module)
        expected_type = mxft.LoRAFALinear
        trained_leaf = "lora_fa_B"
    else:
        adapted = mxft.apply_fourierft(
            model,
            mxft.FourierFTConfig(
                num_coefficients=2,
                target=target,
                frequency_selection="low_frequency",
            ),
        )
        module = adapted.blocks[0].attn.proj
        module = eqx.tree_at(
            lambda item: item.coefficients_real,
            module,
            jnp.asarray([0.25, -0.125], dtype=module.coefficients_real.dtype),
        )
        adapted = eqx.tree_at(lambda item: item.blocks[0].attn.proj, adapted, module)
        expected_type = mxft.FourierFTLinear
        trained_leaf = "coefficients_real"

    path = tmp_path / f"{method}.eqft"
    bundle = mxft.save_delta(adapted, path, method="lora")
    loaded = mxft.load_delta(model, path)

    loaded_module = loaded.blocks[0].attn.proj
    assert bundle.adapter_config["entries"]
    assert isinstance(loaded_module, expected_type)
    assert jnp.array_equal(
        getattr(loaded_module, trained_leaf),
        getattr(adapted.blocks[0].attn.proj, trained_leaf),
    )
    assert jnp.allclose(
        loaded(jnp.ones((2, 3))),
        adapted(jnp.ones((2, 3))),
        atol=1e-6,
    )


def test_delta_roundtrip_preserves_trainable_head_and_base_weight(tmp_path):
    base = TinyVisionTransformer(key=jr.PRNGKey(0))
    adapted = mxft.apply_lora(
        base,
        mxft.LoRAConfig(
            rank=2,
            train_base=True,
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
        key=jr.PRNGKey(1),
    )
    adapted = eqx.tree_at(
        lambda model: model.head.weight,
        adapted,
        adapted.head.weight + 0.25,
    )
    adapted = eqx.tree_at(
        lambda model: model.blocks[0].attn.proj.base.weight,
        adapted,
        adapted.blocks[0].attn.proj.base.weight - 0.125,
    )
    spec = mxft.TrainableSpec(
        mode="peft",
        method_name="lora",
        train_head=True,
    )
    path = tmp_path / "trained-base-and-head.eqft"

    bundle = mxft.save_delta(adapted, path, base_model=base, spec=spec, method="lora")
    loaded = mxft.load_delta(base, path)

    assert bundle.delta_tree
    assert jnp.array_equal(loaded.head.weight, adapted.head.weight)
    assert jnp.array_equal(
        loaded.blocks[0].attn.proj.base.weight,
        adapted.blocks[0].attn.proj.base.weight,
    )


@pytest.mark.parametrize(
    "spec",
    (None, mxft.TrainableSpec(mode="peft", train_head=False)),
    ids=("no-spec", "spec-without-head"),
)
def test_save_delta_rejects_changed_leaves_that_spec_does_not_select(tmp_path, spec):
    base = TinyVisionTransformer(key=jr.PRNGKey(0))
    lora = _trained_like_lora(base)
    # A non-constant change: a constant shift is cancelled by the zero-mean norm
    # before the head and would hide a dropped head in the logits.
    trained = eqx.tree_at(
        lambda model: model.head.weight,
        lora,
        lora.head.weight + jr.normal(jr.PRNGKey(2), lora.head.weight.shape),
    )
    path = tmp_path / "delta.eqft"

    with pytest.raises(ValueError, match=r"not selected by spec.*head\.weight"):
        mxft.save_delta(trained, path, base_model=base, spec=spec)
    assert not path.exists()


@pytest.fixture(scope="module")
def merged_pissa():
    # Wide enough that the PiSSA principal product is not tiny next to the
    # residual, so unmerging a merged wrapper does not round-trip exactly.
    base = VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=64,
        patch_size=8,
        num_heads=[4],
        depths=[2],
        num_classes=10,
        key=jr.PRNGKey(0),
    )
    adapted = mxft.apply_lora(base, mxft.PiSSAConfig(rank=4), key=jr.PRNGKey(1))
    noise = iter(jr.split(jr.PRNGKey(2), 64))
    adapted = jtu.tree_map_with_path(
        lambda path, leaf: (
            leaf + 0.3 * jr.normal(next(noise), leaf.shape, leaf.dtype)
            if "lora_B" in jtu.keystr(path)
            else leaf
        ),
        adapted,
    )
    return base, mxft.merge_lora(adapted)


def test_save_delta_accepts_merged_pissa_with_a_base_model(tmp_path, merged_pissa):
    base, merged = merged_pissa
    path = tmp_path / "delta.eqft"

    bundle = mxft.save_delta(merged, path, base_model=base)
    loaded = mxft.load_delta(base, path)

    assert bundle.delta_tree is None
    x = jr.normal(jr.PRNGKey(3), (3, 32, 32))
    assert jnp.allclose(
        loaded(x, key=None, inference=True),
        merged(x, key=None, inference=True),
        atol=1e-5,
    )


def test_save_delta_rejects_a_changed_head_on_merged_pissa(tmp_path, merged_pissa):
    base, merged = merged_pissa
    trained = eqx.tree_at(
        lambda model: model.head.weight,
        merged,
        merged.head.weight + jr.normal(jr.PRNGKey(4), merged.head.weight.shape),
    )

    with pytest.raises(ValueError, match="not selected by spec") as excinfo:
        mxft.save_delta(trained, tmp_path / "delta.eqft", base_model=base)
    assert excinfo.value.args[0].count("head.weight") == 1
    assert ".base.weight" not in excinfo.value.args[0]


def test_save_delta_without_spec_accepts_a_base_model_when_only_adapters_changed(
    tmp_path,
):
    base = TinyVisionTransformer(key=jr.PRNGKey(0))
    lora = _trained_like_lora(base)
    path = tmp_path / "delta.eqft"

    bundle = mxft.save_delta(lora, path, base_model=base)
    loaded = mxft.load_delta(base, path)

    assert bundle.delta_tree is None
    x = jnp.ones((2, 3))
    assert jnp.allclose(loaded(x), lora(x), atol=1e-6)


def test_soft_prompt_delta_preserves_config_subclass(tmp_path, tiny_text_encoder):
    model = mxft.apply_prompts(
        tiny_text_encoder,
        mxft.SoftPromptConfig(num_tokens=2),
        key=jr.PRNGKey(0),
    )
    path = tmp_path / "soft_prompt.eqft"

    mxft.save_delta(model, path, method="prompt")
    loaded = mxft.load_delta(tiny_text_encoder, path)

    assert isinstance(loaded.config, mxft.SoftPromptConfig)
    assert loaded.config.prepend_to == "input"
    assert jnp.array_equal(loaded.prompts[0], model.prompts[0])


def test_scale_shift_delta_roundtrip(tmp_path, tiny_vision_transformer):
    model = mxft.apply_scale_shift(
        tiny_vision_transformer,
        mxft.ScaleShiftConfig(
            target=mxft.TargetSpec(include=("*.norm",)),
            mergeable=False,
        ),
    )
    wrapper = model.norm
    scale_shift = eqx.tree_at(
        lambda m: m.shift,
        wrapper.scale_shift,
        jnp.ones_like(wrapper.scale_shift.shift) * 0.25,
    )
    model = eqx.tree_at(lambda m: m.norm.scale_shift, model, scale_shift)
    path = tmp_path / "scale_shift.eqft"

    mxft.save_delta(model, path, method="scale_shift")
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert jnp.array_equal(loaded.norm.scale_shift.shift, scale_shift.shift)
    assert loaded.norm.mergeable is False


def test_scale_shift_delta_incompatible_shape_raises_bundle_error(
    tmp_path, tiny_vision_transformer
):
    model = mxft.apply_scale_shift(
        tiny_vision_transformer,
        mxft.ScaleShiftConfig(target=mxft.TargetSpec(include=("*.norm",))),
    )
    path = tmp_path / "scale_shift.eqft"
    bundle = mxft.save_delta(model, path, method="scale_shift")
    entries = [dict(entry) for entry in bundle.adapter_config["entries"]]
    entries[0]["scale"] = jnp.ones((5,), dtype=jnp.float32)
    entries[0]["shift"] = jnp.zeros((5,), dtype=jnp.float32)
    bad_bundle = replace(bundle, adapter_config={"entries": entries})

    with pytest.raises(mxft.FineTuneBundleError, match="feature dimension"):
        mxft.load_delta(tiny_vision_transformer, bad_bundle)


def test_legacy_merged_orthogonal_delta_raises_targeted_error(
    tiny_vision_transformer,
):
    model = mxft.apply_orthogonal_adapters(
        tiny_vision_transformer,
        mxft.OrthogonalAdapterConfig(
            target=mxft.TargetSpec(tags_any=("attention.proj",), max_depth=0),
        ),
    )
    module = model.blocks[0].attn.proj
    trained_module = eqx.tree_at(
        lambda m: m.skew,
        module,
        module.skew.at[0, 1].set(0.05),
    )
    trained = eqx.tree_at(lambda m: m.blocks[0].attn.proj, model, trained_module)
    bundle = mxft.extract_adapter_delta(trained)
    entries = [dict(entry) for entry in bundle.adapter_config["entries"]]
    orthogonal = dict(entries[0]["orthogonal"])
    orthogonal["merged"] = True
    entries[0]["orthogonal"] = orthogonal
    legacy_bundle = replace(bundle, adapter_config={"entries": entries})

    with pytest.raises(mxft.FineTuneBundleError, match="merged=True"):
        mxft.load_adapter_delta(tiny_vision_transformer, legacy_bundle)


def test_ia3_delta_roundtrip(tmp_path, tiny_vision_transformer):
    model = mxft.apply_ia3(
        tiny_vision_transformer,
        mxft.IA3Config(
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
            mergeable=False,
        ),
    )
    ia3 = jnp.arange(4, dtype=jnp.float32) + 1.0
    model = eqx.tree_at(lambda m: m.blocks[0].attn.proj.ia3, model, ia3)
    path = tmp_path / "ia3.eqft"

    mxft.save_delta(model, path, method="ia3")
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert jnp.array_equal(loaded.blocks[0].attn.proj.ia3, ia3)
    assert loaded.blocks[0].attn.proj.mergeable is False


def test_ia3_segment_delta_roundtrip(tmp_path, tiny_vision_transformer):
    model = mxft.apply_ia3(tiny_vision_transformer)
    ia3 = jnp.arange(model.blocks[0].attn.qkv.ia3.shape[0], dtype=jnp.float32) + 1.0
    model = eqx.tree_at(lambda m: m.blocks[0].attn.qkv.ia3, model, ia3)
    path = tmp_path / "ia3_segments.eqft"

    bundle = mxft.save_delta(model, path, method="ia3")
    loaded = mxft.load_delta(tiny_vision_transformer, path)
    qkv_entry = next(
        entry
        for entry in bundle.adapter_config["entries"]
        if entry["path"].endswith("attn.qkv")
    )

    assert tuple(item["name"] for item in qkv_entry["projection_segments"]) == (
        "k",
        "v",
    )
    assert tuple(
        segment.name for segment in loaded.blocks[0].attn.qkv.projection_segments
    ) == (
        "k",
        "v",
    )
    assert jnp.array_equal(loaded.blocks[0].attn.qkv.ia3, ia3)


class _ScaledFeatures(eqx.Module):
    scale: jax.Array

    def __call__(self, x):
        return x * self.scale


class _ScaledModel(eqx.Module):
    features: _ScaledFeatures


def test_scale_shift_delta_roundtrip_on_a_layer_sized_by_its_scale(tmp_path):
    base = _ScaledModel(_ScaledFeatures(jnp.full((3,), 2.0)))
    scale_shift = mxft.ScaleShift(3)
    scale_shift = eqx.tree_at(lambda m: m.shift, scale_shift, jnp.full((3,), 0.5))
    model = eqx.tree_at(
        lambda m: m.features,
        base,
        mxft.ScaleShiftWrapper(base.features, scale_shift),
    )
    path = tmp_path / "scale_shift.eqft"

    mxft.save_delta(model, path, method="scale_shift")
    loaded = mxft.load_delta(base, path)

    assert jnp.array_equal(loaded.features.scale_shift.shift, jnp.full((3,), 0.5))


def test_vera_delta_roundtrip(tmp_path, tiny_vision_transformer):
    model = mxft.apply_vera(
        tiny_vision_transformer,
        mxft.VeRAConfig(
            rank=3,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    output_scale = jnp.arange(4, dtype=jnp.float32) * 0.1
    model = eqx.tree_at(
        lambda m: m.blocks[0].attn.proj.vera_output_scale,
        model,
        output_scale,
    )
    path = tmp_path / "vera.eqft"

    bundle = mxft.save_delta(model, path, method="vera")
    entry = bundle.adapter_config["entries"][0]
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert bundle.method == "vera"
    assert bundle.metadata["trainable_params"] == 14
    assert entry["basis_generation"] == "jax.random.PRNGKey_split"
    assert entry["basis_key_data"]
    assert entry["basis_pool_key"]
    assert entry["share_scope"] == "shape_compatible"
    assert entry["input_scale_axis"] == "rank"
    assert entry["output_scale_axis"] == "logical_output"
    assert jnp.array_equal(
        loaded.blocks[0].attn.proj.vera_A, model.blocks[0].attn.proj.vera_A
    )
    assert jnp.array_equal(
        loaded.blocks[0].attn.proj.vera_B, model.blocks[0].attn.proj.vera_B
    )
    assert jnp.array_equal(loaded.blocks[0].attn.proj.vera_output_scale, output_scale)
    assert loaded.blocks[0].attn.proj.basis_key_data == entry["basis_key_data"]
    assert loaded.blocks[0].attn.proj.basis_pool_key == entry["basis_pool_key"]
    assert jnp.allclose(
        loaded(jnp.ones((2, 3))),
        model(jnp.ones((2, 3))),
        atol=1e-6,
    )


def test_dora_delta_incompatible_architecture_raises(tmp_path):
    model = TinyVisionTransformer(key=jr.PRNGKey(0))
    dora = mxft.apply_dora(
        model,
        mxft.DoRAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
        ),
        key=jr.PRNGKey(0),
    )
    incompatible = TinyVisionTransformer(dim=5, hidden_dim=10, key=jr.PRNGKey(1))
    path = tmp_path / "dora.eqft"
    mxft.save_delta(dora, path, method="dora")

    with pytest.raises(
        mxft.FineTuneBundleError, match="DoRA delta architecture hash mismatch"
    ):
        mxft.load_delta(incompatible, path)
