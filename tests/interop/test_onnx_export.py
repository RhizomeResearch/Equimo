"""ONNX export coverage for every registered Meristax model family."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from jax2onnx import to_onnx
from onnxruntime.capi.onnxruntime_pybind11_state import Fail as OrtFail

import meristax.vision.models as mxvm
from cases.model_cases import MODEL_CASES, extract_features
from meristax.core.ops import softmax
from meristax.vision.layers.posemb import (
    DinoRoPE,
    PosEmbMLPSwinv1D,
    PosEmbMLPSwinv2D,
    RoPE,
    VisionRoPE,
)

# MODEL_CASES covers every registered built-in family; that completeness is
# enforced by tests/finetune/test_feature_spec_model_coverage.py.


@pytest.mark.parametrize("variant", ["plain", "vmap", "where"])
def test_softmax_exports_the_jax_softmax_graph(variant):
    x = jnp.array([[30.0, 0.0, 0.0], [0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])
    mask = jnp.array([[True, True, False], [False, True, True], [False] * 3])

    def call(fn):
        if variant == "vmap":
            return jax.vmap(lambda z: fn(z))
        if variant == "where":
            return lambda z: fn(z, where=mask)
        return lambda z: fn(z)

    # jax2onnx swaps in its own jax.nn.softmax during export, so the reference
    # must look it up at call time, as Meristax's softmax does.
    model, reference = (
        to_onnx(call(fn), inputs=[x], opset=18, input_names=["x"], output_names=["y"])
        for fn in (softmax, lambda z, **kwargs: jax.nn.softmax(z, **kwargs))
    )
    onnx.checker.check_model(model)
    # The custom derivative must not add anything to an inference graph.
    assert [node.op_type for node in model.graph.node] == [
        node.op_type for node in reference.graph.node
    ]
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(["y"], {"x": np.asarray(x)})
    np.testing.assert_allclose(actual, call(jax.nn.softmax)(x), rtol=1e-6, atol=0)


_SWIN_V2 = {"window_size": (4, 4), "pretrained_window_size": (0, 0), "num_heads": 2}


@pytest.mark.parametrize(
    ("cls", "kwargs", "table"),
    [
        (RoPE, {"shape": (4, 3, 16)}, "rotations"),
        (DinoRoPE, {"dim": 64, "num_heads": 2}, "periods"),
        (VisionRoPE, {"strategy": "period", "dim": 64, "num_heads": 2}, "freqs"),
        (
            VisionRoPE,
            {
                "strategy": "period",
                "dim": 64,
                "num_heads": 2,
                "base": None,
                "min_period": 1.0,
                "max_period": 50.0,
            },
            "freqs",
        ),
        (VisionRoPE, {"strategy": "mode", "dim": 64, "num_heads": 2}, "freqs"),
        (
            PosEmbMLPSwinv1D,
            {"dim": 8, "rank": 2, "seq_len": 16},
            "relative_coords_table",
        ),
        (PosEmbMLPSwinv2D, dict(_SWIN_V2, seq_len=16), "relative_coords_table"),
        (PosEmbMLPSwinv2D, dict(_SWIN_V2, seq_len=16), "relative_position_index"),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_posemb_tables_export_as_constants(cls, kwargs, table):
    if cls in (PosEmbMLPSwinv1D, PosEmbMLPSwinv2D):
        kwargs = dict(kwargs, key=jr.PRNGKey(0))
    module = cls(**kwargs)
    expected = getattr(module, table)

    model = to_onnx(
        lambda x: x + getattr(module, table),
        inputs=[jnp.zeros_like(expected)],
        opset=18,
    )

    # The table follows from static fields, so no graph op may recompute it.
    assert [node.op_type for node in model.graph.node] == ["Add"]
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(
        None, {model.graph.input[0].name: np.zeros(expected.shape, expected.dtype)}
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("case", MODEL_CASES, ids=lambda case: case.registry_name)
def test_builtin_model_family_exports_to_onnx_with_runtime_parity(case):
    invocation = case.build(jr.PRNGKey(40))
    export_args = (
        [jnp.expand_dims(value, 0) for value in invocation.args]
        if case.onnx_batched
        else list(invocation.args)
    )

    def inference(*args):
        if case.onnx_batched:
            return jax.vmap(
                lambda *sample: extract_features(
                    invocation,
                    *sample,
                    key=invocation.key,
                )
            )(*args)
        return extract_features(invocation, *args, key=invocation.key)

    input_names = [f"input_{index}" for index in range(len(invocation.args))]
    model_proto = to_onnx(
        inference,
        inputs=export_args,
        opset=18,
        input_names=input_names,
        output_names=["features"],
    )
    onnx.checker.check_model(model_proto)

    session = ort.InferenceSession(
        model_proto.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    (actual,) = session.run(
        ["features"],
        {
            name: np.asarray(value)
            for name, value in zip(input_names, export_args, strict=True)
        },
    )
    # Compiled rather than eager: eager vmap dispatch costs more than the export.
    expected = np.asarray(jax.jit(inference)(*export_args))

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


_RESAMPLING = [
    ("bicubic", True, 0.0),  # timm vit_*, dinov2_*_reg
    ("bicubic", False, 0.1),  # dinov2_*
    ("bicubic", False, 0.0),  # siglip2_*, vit5_*
    ("bilinear", True, 0.0),  # tips_*
]


@pytest.mark.parametrize(
    ("mode", "antialias", "offset", "size"),
    # At the native size (32) the table is used as is, whatever the mode.
    [(*resampling, size) for resampling in _RESAMPLING for size in (16, 48)]
    + [(*_RESAMPLING[0], 32)],
)
def test_learned_pos_embed_vit_exports_at_native_and_resampled_sizes(
    mode, antialias, offset, size
):
    model = mxvm.VisionTransformer(
        img_size=32,
        in_channels=3,
        dim=32,
        patch_size=8,
        num_heads=[2],
        depths=[1],
        num_classes=0,
        dynamic_img_size=True,
        interpolate_mode=mode,
        interpolate_antialias=antialias,
        interpolate_offset=offset,
        key=jr.PRNGKey(0),
    )
    images = jr.normal(jr.PRNGKey(1), (1, 3, size, size))

    def inference(x):
        return jax.vmap(lambda image: model.features(image, key=None, inference=True))(
            x
        )

    exported = to_onnx(inference, inputs=[images], opset=18)
    onnx.checker.check_model(exported)
    # jax2onnx lowers jax.image.resize to an ONNX Resize that fails for bicubic
    # or antialiased resampling, so the table must export as dense contractions.
    assert "Resize" not in {node.op_type for node in exported.graph.node}
    session = ort.InferenceSession(
        exported.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {exported.graph.input[0].name: np.asarray(images)})
    np.testing.assert_allclose(actual, jax.jit(inference)(images), rtol=1e-5, atol=1e-5)


def _jax2onnx_resize_bug(reason, raises):
    # Strict, so the case fails loudly once jax2onnx fixes its Resize lowering
    # and docs/export.md can drop the limitation.
    return pytest.mark.xfail(
        strict=True, raises=raises, reason=f"jax2onnx 0.19.0 resize lowering: {reason}"
    )


@pytest.mark.parametrize(
    ("in_shape", "out_shape", "method", "antialias"),
    [
        # Layouts and methods that Meristax layers export today.
        ((4, 4, 8), (6, 6, 8), "linear", False),
        ((4, 4, 8), (8, 8, 8), "nearest", False),
        # Below jax2onnx's 1e6-weight cap (input elements times output
        # elements), these methods lower to an exact dense MatMul.
        ((4, 4, 8), (6, 6, 8), "cubic-pytorch", False),
        ((4, 4, 8), (3, 3, 8), "area", True),
        pytest.param(
            (37, 37, 64),
            (16, 16, 64),
            "cubic-pytorch",
            False,
            marks=_jax2onnx_resize_bug(
                "above the exact-MatMul cap, cubic-pytorch falls back to a cubic "
                "Resize that ONNX Runtime rejects on 3-D inputs",
                OrtFail,
            ),
        ),
        pytest.param(
            (4, 4, 8),
            (6, 6, 8),
            "cubic",
            False,
            marks=_jax2onnx_resize_bug(
                "ONNX Runtime runs cubic Resize only on 2-D or 4-D inputs", OrtFail
            ),
        ),
        pytest.param(
            (1, 8, 4, 4),
            (1, 8, 6, 6),
            "cubic",
            False,
            marks=_jax2onnx_resize_bug(
                "Resize omits exclude_outside=1, so border values differ from JAX",
                AssertionError,
            ),
        ),
        pytest.param(
            (8, 8),
            (5, 5),
            "linear",
            True,
            marks=_jax2onnx_resize_bug(
                "antialias=True raises NotImplementedError", NotImplementedError
            ),
        ),
        # The SAM 3 tracker's mask upsampling: antialias changes nothing when
        # upsampling, yet jax2onnx still rejects it.
        pytest.param(
            (2, 8, 8),
            (2, 16, 16),
            "bilinear",
            True,
            marks=_jax2onnx_resize_bug(
                "antialias=True raises NotImplementedError", NotImplementedError
            ),
        ),
    ],
    ids=[
        "linear-hwc",
        "nearest-hwc",
        "cubic-pytorch-hwc",
        "area-antialias-hwc",
        "cubic-pytorch-hwc-above-cap",
        "cubic-hwc",
        "cubic-nchw",
        "linear-antialias-downsample",
        "bilinear-antialias-upsample",
    ],
)
def test_image_resize_exports_with_runtime_parity(
    in_shape, out_shape, method, antialias
):
    image = jr.normal(jr.PRNGKey(0), in_shape)

    def resize(x):
        return jax.image.resize(x, out_shape, method, antialias=antialias)

    exported = to_onnx(resize, inputs=[image], opset=18)
    session = ort.InferenceSession(
        exported.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    (actual,) = session.run(None, {exported.graph.input[0].name: np.asarray(image)})
    np.testing.assert_allclose(actual, resize(image), rtol=1e-5, atol=1e-5)
