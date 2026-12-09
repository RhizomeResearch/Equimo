"""Saving and loading models with an ``eqx.nn.State``.

State tensors are named by the path of their ``StateIndex`` in the saved
model, so they reload into any template with the same layout, whatever
Equinox markers its process assigned.
"""

import json
import subprocess
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from safetensors import safe_open

from meristax import serialization
from meristax.registry import register_model
from meristax.serialization import (
    from_pretrained,
    from_pretrained_with_state,
    inspect_checkpoint,
    load_weights,
    save_model,
)
from meristax.vision.models import VisionTransformer
from meristax.vision.models.pmd import PlainMaskDecoder, ReferenceBatchNorm
from meristax.vision.models.pmt import PMT, PMTConfig

KEY = jr.PRNGKey(0)


@register_model("stateful_counter_test_model", modality="test")
class _Counter(eqx.Module):
    """A stateful model whose state mixes a float pair with integer and bool counters."""

    linear: eqx.nn.Linear
    stats: eqx.nn.StateIndex
    steps: eqx.nn.StateIndex

    def __init__(self, features: int, *, key):
        self.linear = eqx.nn.Linear(features, features, key=key)
        self.stats = eqx.nn.StateIndex((jnp.zeros((features,)), jnp.ones((features,))))
        self.steps = eqx.nn.StateIndex((jnp.asarray(0, jnp.int32), jnp.asarray(False)))


def _trained_counter(features=3):
    model, state = eqx.nn.make_with_state(_Counter)(features, key=KEY)
    mean = jnp.arange(features, dtype=jnp.float32) + 0.5
    state = state.set(model.stats, (mean, jnp.full((features,), 2.0, jnp.float32)))
    state = state.set(model.steps, (jnp.asarray(7, jnp.int32), jnp.asarray(True)))
    return model, state


def _state_leaves(state):
    return jax.tree.leaves(state.tree_flatten()[0])


def _assert_same_state(actual, expected):
    for got, want in zip(_state_leaves(actual), _state_leaves(expected), strict=True):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


def _tiny_pmt(seed):
    backbone = VisionTransformer(
        img_size=16,
        in_channels=3,
        dim=8,
        patch_size=8,
        num_heads=2,
        depths=[2],
        num_classes=0,
        dynamic_img_size=True,
        key=jr.PRNGKey(seed),
    )
    config = PMTConfig.small(
        dim=8,
        num_heads=2,
        hidden_dim=8,
        taps=(0, 1),
        num_blocks=2,
        num_queries=2,
        norm_layer="batchnorm",
    )
    return PMT(backbone, 3, key=jr.PRNGKey(seed + 1), config=config)


def test_batchnorm_state_round_trips_into_an_abstract_template(tmp_path):
    model, state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(4, "batch", mode="batch")
    path = save_model(tmp_path / "bn", model, {}, state=state)

    template, template_state = eqx.filter_eval_shape(
        eqx.nn.make_with_state(eqx.nn.BatchNorm), 4, "batch", mode="batch"
    )
    loaded, loaded_state = load_weights(template, path=path, state=template_state)

    assert eqx.tree_equal(
        eqx.filter(loaded, eqx.is_array), eqx.filter(model, eqx.is_array)
    )
    _assert_same_state(loaded_state, state)


def test_state_file_is_keyed_by_state_index_path(tmp_path):
    model, state = _trained_counter()
    path = save_model(tmp_path / "counter", model, {"features": 3}, state=state)

    with safe_open(path / "state.safetensors", framework="np") as handle:
        assert sorted(handle.keys()) == [
            "stats.0",
            "stats.1",
            "steps.0",
            "steps.1",
        ]
        assert handle.metadata()["format"] == "meristax.state"
    assert json.loads((path / "config.json").read_text())["has_state"] is True
    info = inspect_checkpoint(path, model=model, state=state)
    assert info.has_state
    assert info.total_weight_bytes == sum(
        (path / name).stat().st_size
        for name in ("model.safetensors", "state.safetensors")
    )


def test_state_reloads_into_indices_with_other_markers(tmp_path):
    model, state = _trained_counter()
    path = save_model(tmp_path / "counter", model, {"features": 3}, state=state)
    # A plain constructor gives each StateIndex a fresh object() marker, as
    # another process would give other markers.
    fresh = _Counter(3, key=jr.PRNGKey(1))
    fresh_state = eqx.nn.State(fresh)
    assert fresh.stats.marker != model.stats.marker

    loaded, loaded_state = load_weights(fresh, path=path, state=fresh_state)

    _assert_same_state(loaded_state, state)
    np.testing.assert_array_equal(loaded_state.get(loaded.steps)[0], 7)
    np.testing.assert_array_equal(loaded_state.get(fresh.stats)[0], [0.5, 1.5, 2.5])


def test_state_reloads_in_a_fresh_process(tmp_path):
    model, state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(2, "batch", mode="batch")
    trained = state.set(
        model.batch_state_index,
        (jnp.asarray([1.0, 2.0], jnp.float32), jnp.asarray([3.0, 4.0], jnp.float32)),
    )
    path = save_model(tmp_path / "bn", model, {}, state=trained)
    script = f"""
import equinox as eqx
from meristax.serialization import load_weights
template, state = eqx.nn.make_with_state(eqx.nn.BatchNorm)(2, "batch", mode="batch")
model, state = load_weights(template, path={str(path)!r}, state=state)
mean, variance = state.get(model.batch_state_index)
assert mean.tolist() == [1.0, 2.0] and variance.tolist() == [3.0, 4.0]
"""

    subprocess.run([sys.executable, "-c", script], check=True)


def test_pmt_head_state_reloads_into_a_standalone_decoder(tmp_path):
    pmt, state = eqx.nn.make_with_state(lambda: _tiny_pmt(0))()
    norm = pmt.head.lateral[0].norm
    assert isinstance(norm, ReferenceBatchNorm)
    state = state.set(norm.count_index, jnp.asarray(5, jnp.int32))
    path = save_model(tmp_path / "head", pmt.head, {}, state=state.substate(pmt.head))

    decoder, decoder_state = eqx.nn.make_with_state(lambda: _tiny_pmt(9).head)()
    assert isinstance(decoder, PlainMaskDecoder)
    assert decoder.lateral[0].norm.count_index.marker != norm.count_index.marker
    loaded, loaded_state = load_weights(decoder, path=path, state=decoder_state)

    np.testing.assert_array_equal(
        loaded_state.get(loaded.lateral[0].norm.count_index), 5
    )
    _assert_same_state(loaded_state, state.substate(pmt.head))


def test_floating_dtype_cast_keeps_integer_and_bool_state(tmp_path):
    model, state = _trained_counter()
    path = save_model(tmp_path / "counter", model, {"features": 3}, state=state)

    loaded, loaded_state = load_weights(
        model, path=path, state=state, dtype=jnp.bfloat16
    )

    mean, variance = loaded_state.get(loaded.stats)
    step, flag = loaded_state.get(loaded.steps)
    assert (mean.dtype, variance.dtype) == (jnp.bfloat16, jnp.bfloat16)
    assert (step.dtype, flag.dtype) == (jnp.int32, jnp.bool_)
    assert loaded.linear.weight.dtype == jnp.bfloat16
    assert (int(step), bool(flag)) == (7, True)


def test_from_pretrained_with_state_rebuilds_a_registered_model(tmp_path):
    model, state = _trained_counter()
    path = save_model(tmp_path / "counter", model, {"features": 3}, state=state)

    loaded, loaded_state = from_pretrained_with_state(path)

    assert isinstance(loaded, _Counter)
    np.testing.assert_array_equal(loaded.linear.weight, model.linear.weight)
    _assert_same_state(loaded_state, state)
    with pytest.raises(ValueError, match="from_pretrained_with_state"):
        from_pretrained(path)


def test_from_pretrained_with_state_rejects_a_stateless_checkpoint(tmp_path):
    path = save_model(tmp_path / "plain", eqx.nn.Linear(2, 2, key=KEY), {})

    with pytest.raises(ValueError, match="has no eqx.nn.State"):
        from_pretrained_with_state(path)


def test_stateful_checkpoint_requires_state_or_ignore_state(tmp_path):
    model, state = _trained_counter()
    path = save_model(tmp_path / "counter", model, {"features": 3}, state=state)

    with pytest.raises(ValueError, match="ignore_state=True"):
        load_weights(model, path=path)
    loaded = load_weights(model, path=path, ignore_state=True)

    np.testing.assert_array_equal(loaded.linear.weight, model.linear.weight)


def test_state_passed_for_a_stateless_checkpoint_is_rejected(tmp_path):
    model, state = _trained_counter()
    path = save_model(tmp_path / "counter", model.linear, {})

    with pytest.raises(ValueError, match="stores no eqx.nn.State"):
        load_weights(model.linear, path=path, state=state)


def test_save_requires_the_state_of_a_stateful_model(tmp_path):
    model, _ = _trained_counter()

    with pytest.raises(ValueError, match="pass its state="):
        save_model(tmp_path / "counter", model, {})


def test_save_rejects_state_for_a_model_without_state_indices(tmp_path):
    model = eqx.nn.Linear(2, 2, key=KEY)

    with pytest.raises(
        ValueError, match="holds no eqx.nn.StateIndex leaves; omit state="
    ):
        save_model(tmp_path / "linear", model, {}, state=eqx.nn.State(model))
    assert not (tmp_path / "linear").exists()


class _Holder(eqx.Module):
    index: eqx.nn.StateIndex

    def __init__(self, value):
        self.index = eqx.nn.StateIndex(value)


_SHARED = jnp.ones(2)


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (jnp.zeros(2, jnp.complex64), TypeError, "'index' has dtype complex64"),
        ((_SHARED, _SHARED), ValueError, "'index.0' and 'index.1' are the same array"),
    ],
    ids=("complex", "aliased"),
)
def test_state_leaves_are_checked_like_model_leaves(tmp_path, value, error, message):
    model, state = eqx.nn.make_with_state(_Holder)(value)

    with pytest.raises(error, match=message):
        save_model(tmp_path / "holder", model, {}, state=state)


def test_shared_state_index_is_rejected(tmp_path):
    model, state = _trained_counter()
    shared = eqx.tree_at(lambda m: m.steps, model, model.stats)

    with pytest.raises(ValueError, match="hold the same eqx.nn.StateIndex"):
        save_model(tmp_path / "shared", shared, {}, state=state)


def test_state_entries_outside_the_model_are_rejected(tmp_path):
    pmt, state = eqx.nn.make_with_state(lambda: _tiny_pmt(0))()
    lateral = pmt.head.lateral[0]

    with pytest.raises(ValueError, match=r"state.substate\(model\)"):
        save_model(tmp_path / "lateral", lateral, {}, state=state)


def test_state_missing_an_index_is_rejected(tmp_path):
    pmt, state = eqx.nn.make_with_state(lambda: _tiny_pmt(0))()

    with pytest.raises(ValueError, match="no entry for the StateIndex"):
        save_model(tmp_path / "pmt", pmt, {}, state=state.substate(pmt.head.lateral[0]))


def test_state_with_other_shapes_is_rejected(tmp_path):
    model, state = _trained_counter(features=3)
    path = save_model(tmp_path / "counter", model, {"features": 3}, state=state)
    values, markers = state.tree_flatten()
    widened = jax.tree.map(lambda leaf: jnp.zeros((4,) * leaf.ndim, leaf.dtype), values)
    template_state = eqx.nn.State.tree_unflatten(markers, widened)

    with pytest.raises(
        ValueError, match=r"does not match the state: .*stats\.0 \(stored \[3\]"
    ):
        load_weights(model, path=path, state=template_state)


def test_state_mismatch_is_rejected_before_any_weight_is_read(tmp_path, monkeypatch):
    model, state = _trained_counter(features=3)
    path = save_model(tmp_path / "counter", model, {"features": 3}, state=state)
    _, wider_state = eqx.nn.make_with_state(_Counter)(4, key=KEY)
    reads = []
    read = serialization._Checkpoint.read
    monkeypatch.setattr(
        serialization._Checkpoint,
        "read",
        lambda self, file, *args: reads.append(file) or read(self, file, *args),
    )

    with pytest.raises(ValueError, match="does not match the state"):
        load_weights(model, path=path, state=wider_state)
    assert reads == []


def test_state_must_be_an_eqx_state(tmp_path):
    model, state = _trained_counter()
    path = save_model(tmp_path / "counter", model, {"features": 3}, state=state)
    arrays = dict(enumerate(state.tree_flatten()[0]))

    with pytest.raises(TypeError, match="state= must be an eqx.nn.State.*not dict"):
        save_model(tmp_path / "dict", model, {}, state=arrays)
    with pytest.raises(TypeError, match="state= must be an eqx.nn.State.*not dict"):
        load_weights(model, path=path, state=arrays)
    assert not (tmp_path / "dict").exists()
