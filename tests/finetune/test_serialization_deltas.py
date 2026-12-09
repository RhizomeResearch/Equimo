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
from finetune.fixtures import TinyVisionTransformer
from meristax.vision.models import VisionTransformer


def _trained_like_lora(model, *, train_base=False):
    lora = mxft.apply_lora(
        model,
        mxft.LoRAConfig(
            rank=2,
            alpha=4.0,
            target=mxft.TargetSpec(tags_any=("attention.proj",)),
            train_base=train_base,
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


_NO_TRAINABLE_SPEC = "needs spec= to be the FineTunePlan or TrainableSpec"


_ADAPTERS_ONLY = mxft.TrainableSpec(mode="peft", train_head=False)


@pytest.mark.parametrize(
    "spec, train_base, error",
    (
        (lambda lora: _ADAPTERS_ONLY, False, None),
        (
            lambda lora: replace(
                _ADAPTERS_ONLY, target=mxft.TargetSpec(tags_any=("lora",))
            ),
            False,
            None,
        ),
        # Without a TrainableSpec the head may have been trained
        # (TrainableSpec(mode="peft") trains it by default), and nothing can
        # tell it apart from the base.
        (lambda lora: None, False, _NO_TRAINABLE_SPEC),
        # A plan records the leaves it trains: adapters alone need no base,
        # a trained head (TrainableSpec(mode="peft")'s default) does.
        (
            lambda lora: mxft.prepare_finetune(lora, trainable=_ADAPTERS_ONLY),
            False,
            None,
        ),
        (
            lambda lora: mxft.prepare_finetune(
                lora, trainable=mxft.TrainableSpec(mode="peft", method_name="lora")
            ),
            False,
            r"'lora' delta does not store: head\.bias, head\.weight\.$",
        ),
        (
            lambda lora: mxft.TargetSpec(tags_any=("attention.proj",)),
            False,
            _NO_TRAINABLE_SPEC,
        ),
        (lambda lora: mxft.TrainableSpec(mode="peft"), False, "requires base_model"),
        (
            lambda lora: replace(_ADAPTERS_ONLY, train_bias=True),
            False,
            "requires base_model",
        ),
        (
            lambda lora: replace(
                _ADAPTERS_ONLY, target=mxft.TargetSpec(tags_any=("peft", "head"))
            ),
            False,
            r"'lora' delta does not store: head\.bias, head\.weight\.$",
        ),
        # The depth-2 fixture has ten LayerNorm leaves (two per norm1/norm2 in
        # each block plus the final norm); the message lists eight.
        (
            lambda lora: replace(
                _ADAPTERS_ONLY, target=mxft.TargetSpec(tags_any=("lora", "norm"))
            ),
            False,
            r"'lora' delta does not store: blocks\.0\.norm1\.bias, .*, and 2 more\.$",
        ),
        (lambda lora: mxft.TrainableSpec(mode="full"), False, "requires base_model"),
        # A train_base wrapper needs base_model whatever the spec, so the error
        # must not suggest an adapters-only spec that would fail as well.
        (lambda lora: None, True, "requires base_model.*train_base=True"),
        (lambda lora: _ADAPTERS_ONLY, True, "requires base_model.*train_base=True"),
    ),
    ids=(
        "adapters-only",
        "adapters-only-target",
        "no-spec",
        "plan-adapters-only",
        "plan-with-head",
        "target-spec",
        "head",
        "bias",
        "target-reaches-head",
        "target-reaches-norms",
        "full",
        "train-base-no-spec",
        "train-base-adapters-only",
    ),
)
def test_save_delta_without_base_model_stores_only_declared_adapter_trainables(
    tmp_path, spec, train_base, error
):
    lora = _trained_like_lora(
        TinyVisionTransformer(key=jr.PRNGKey(0)), train_base=train_base
    )
    spec = spec(lora)
    path = tmp_path / "delta.eqft"

    if error is not None:
        with pytest.raises(ValueError, match=error):
            mxft.save_delta(lora, path, spec=spec)
        assert not path.exists()
    else:
        mxft.save_delta(lora, path, spec=spec)
        assert path.exists()


def test_lora_delta_roundtrip(tmp_path):
    model = TinyVisionTransformer(key=jr.PRNGKey(0))
    lora = _trained_like_lora(model)
    x = jnp.ones((2, 3))
    path = tmp_path / "delta.eqft"

    mxft.save_delta(lora, path, base_model=model)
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
    bundle = mxft.save_delta(old_lora, path, base_model=old_base)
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
        match=r"local_pos_embed\.patch_rope\.freqs.*version that saved it",
    ):
        mxft.load_delta(model, path)


def test_lora_delta_incompatible_shape_raises(tmp_path):
    model = TinyVisionTransformer(key=jr.PRNGKey(0))
    lora = _trained_like_lora(model)
    incompatible = TinyVisionTransformer(dim=5, hidden_dim=10, key=jr.PRNGKey(1))
    path = tmp_path / "delta.eqft"
    mxft.save_delta(lora, path, base_model=model)

    with pytest.raises(mxft.FineTuneBundleError, match="architecture hash mismatch"):
        mxft.load_delta(incompatible, path)


def test_lora_delta_rejects_a_base_with_other_rope_periods(tmp_path):
    model = _rope_vision_transformer()
    other = _rope_vision_transformer(base=1000.0)
    lora = mxft.apply_lora(model, mxft.LoRAConfig(rank=2), key=jr.PRNGKey(1))
    path = tmp_path / "delta.eqft"
    mxft.save_delta(lora, path, base_model=model)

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
    bundle = mxft.save_delta(adapted, path, base_model=model, method="lora")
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


def _final_norm_as_head(path, leaf):
    tags = set(mxft.canonical_tags_for_path(path, leaf))
    if path and path[0] == "norm":
        tags.add("head")
    return tags


def test_save_delta_with_a_plan_keeps_the_leaves_its_tagger_selected(tmp_path):
    base = TinyVisionTransformer(key=jr.PRNGKey(0))
    lora = _trained_like_lora(base)
    # The custom tagger reads the final norm as part of the head, so the plan
    # trains it with the head; the canonical tagger would not select it.
    plan = mxft.prepare_finetune(
        lora,
        trainable=mxft.TrainableSpec(mode="peft", method_name="lora"),
        tagger=_final_norm_as_head,
    )
    head_step = jr.normal(jr.PRNGKey(1), base.head.weight.shape)
    norm_step = jr.normal(jr.PRNGKey(2), base.norm.weight.shape)
    trained = eqx.tree_at(
        lambda model: (model.head.weight, model.norm.weight),
        plan.combine(),
        (lora.head.weight + head_step, lora.norm.weight + norm_step),
    )
    path = tmp_path / "delta.eqft"

    bundle = mxft.save_delta(trained, path, base_model=base, spec=plan)
    loaded = mxft.load_delta(base, path)

    assert {entry["path"] for entry in bundle.delta_tree["entries"]} == {
        "head.weight",
        "norm.weight",
    }
    assert bundle.metadata["spec"]["plan_fingerprint"] == plan.report.plan_fingerprint
    assert jnp.allclose(loaded.head.weight, base.head.weight + head_step)
    assert jnp.allclose(loaded.norm.weight, base.norm.weight + norm_step)
    with pytest.raises(ValueError, match=r"not selected by spec.*norm\.weight"):
        mxft.save_delta(
            trained,
            tmp_path / "spec.eqft",
            base_model=base,
            spec=mxft.TrainableSpec(mode="peft", method_name="lora"),
        )


@pytest.mark.parametrize("with_base", [False, True], ids=("no-base", "base"))
def test_save_delta_rejects_a_plan_prepared_for_another_model(tmp_path, with_base):
    base = TinyVisionTransformer(key=jr.PRNGKey(0))
    lora = _trained_like_lora(base)
    # Prompts add a base wrapper, so none of the plan's paths are LoRA's.
    other = mxft.apply_prompts(base, mxft.PromptConfig(num_tokens=2), key=jr.PRNGKey(5))
    plan = mxft.prepare_finetune(other, trainable=mxft.TrainableSpec(mode="peft"))
    path = tmp_path / "delta.eqft"

    with pytest.raises(ValueError, match="plan prepared for this model"):
        mxft.save_delta(lora, path, base_model=base if with_base else None, spec=plan)
    assert not path.exists()


@pytest.mark.parametrize(
    ("method", "error"),
    (("prompt", None), ("lora", r"'lora' delta does not store: prompts\.0\.$")),
)
def test_save_delta_without_base_model_requires_the_method_that_stores_the_adapters(
    tmp_path, method, error
):
    # A LoRA bundle holds LoRA wrappers only, so prompts trained by the plan
    # would be lost if saved under method="lora".
    prompted = mxft.apply_prompts(
        TinyVisionTransformer(key=jr.PRNGKey(0)),
        mxft.PromptConfig(num_tokens=2),
        key=jr.PRNGKey(5),
    )
    plan = mxft.prepare_finetune(prompted, trainable=_ADAPTERS_ONLY)
    path = tmp_path / "delta.eqft"

    if error is not None:
        with pytest.raises(ValueError, match=error):
            mxft.save_delta(prompted, path, spec=plan, method=method)
        assert not path.exists()
    else:
        mxft.save_delta(prompted, path, spec=plan, method=method)
        assert path.exists()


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

    mxft.save_delta(model, path, base_model=tiny_text_encoder, method="prompt")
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

    mxft.save_delta(
        model, path, base_model=tiny_vision_transformer, method="scale_shift"
    )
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
    bundle = mxft.save_delta(
        model, path, base_model=tiny_vision_transformer, method="scale_shift"
    )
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

    mxft.save_delta(model, path, base_model=tiny_vision_transformer, method="ia3")
    loaded = mxft.load_delta(tiny_vision_transformer, path)

    assert jnp.array_equal(loaded.blocks[0].attn.proj.ia3, ia3)
    assert loaded.blocks[0].attn.proj.mergeable is False


def test_ia3_segment_delta_roundtrip(tmp_path, tiny_vision_transformer):
    model = mxft.apply_ia3(tiny_vision_transformer)
    ia3 = jnp.arange(model.blocks[0].attn.qkv.ia3.shape[0], dtype=jnp.float32) + 1.0
    model = eqx.tree_at(lambda m: m.blocks[0].attn.qkv.ia3, model, ia3)
    path = tmp_path / "ia3_segments.eqft"

    bundle = mxft.save_delta(
        model, path, base_model=tiny_vision_transformer, method="ia3"
    )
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

    mxft.save_delta(model, path, base_model=base, method="scale_shift")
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

    bundle = mxft.save_delta(
        model, path, base_model=tiny_vision_transformer, method="vera"
    )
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
    mxft.save_delta(dora, path, base_model=model, method="dora")

    with pytest.raises(
        mxft.FineTuneBundleError, match="DoRA delta architecture hash mismatch"
    ):
        mxft.load_delta(incompatible, path)
