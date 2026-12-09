"""Convert and numerically validate the official T0-alpha checkpoint."""
# Adapted from tfc-t0 and modified for JAX/Equinox; see NOTICE.

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
from dataclasses import asdict
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from models._conversion import (
    ROOT,
    Tolerance,
    add_output_arguments,
    pending_variants,
    resolved_path,
    save_converted,
    to_numpy,
    variant_config,
    verify_upstream,
)

from meristax.conversion.utils import stringify_name
from meristax.timeseries.models.t0 import _T0_REGISTRY, T0

IDENTIFIER = "t0_alpha"
MODEL_ID = "theforecastingcompany/t0-alpha"
REVISION = "f8727c2357e0d81f1d9f56fe3aaac43068b5fc72"
CHECKPOINT_SHA256 = "16c030d3fd70f06dc4238e9a8356e9b5a631d07f80f1bc76ba539991aed5897f"
REFERENCE_PATH = Path("t0_alpha_reference.npz")
# The fixture arrays the model takes, in argument order.
FIXTURE_INPUTS = ("values", "mask", "group_ids", "variate_type")
REFERENCE_DIR = ROOT / "tests" / "data"
TOLERANCE = Tolerance(atol=2e-4, rtol=2e-4)


def _checkpoint_name(name: str) -> str:
    name = name.replace("blocks.0.blocks.", "transformer.layers.")
    name = name.replace(
        "patch_encoder.projection.mlp.fc1.",
        "patch_encoder.projection.mlp.hidden_layer.",
    )
    name = name.replace(
        "patch_encoder.projection.mlp.fc2.",
        "patch_encoder.projection.mlp.output_layer.",
    )
    name = name.replace("decoder.mlp.fc1.", "decoder.mlp.hidden_layer.")
    name = name.replace("decoder.mlp.fc2.", "decoder.mlp.output_layer.")
    name = name.replace(".attn_norm.w", ".attention_block.norm.scale")
    name = name.replace(".attn.attention.qkv.", ".attention_block.attention.wQKV.")
    name = name.replace(".attn.attention.proj.", ".attention_block.attention.wO.")
    name = name.replace(
        ".attn.attention.q_norm.w", ".attention_block.attention.q_norm.scale"
    )
    name = name.replace(
        ".attn.attention.k_norm.w", ".attention_block.attention.k_norm.scale"
    )
    name = name.replace(".ffn_norm.w", ".norm.scale")
    name = name.replace(".ffn.w12.", ".mlp.0.")
    name = name.replace(".ffn.w3.", ".mlp.2.")
    return name.replace("out_norm.w", "transformer.out_norm.scale")


def _model_config(torch_model) -> dict:
    upstream = asdict(torch_model.config)
    if upstream.pop("scaler_use_arcsinh") is not True:
        raise ValueError(
            "T0-alpha must use the published arcsinh scaler configuration."
        )
    upstream["quantile_levels"] = list(upstream["quantile_levels"])
    expected = variant_config(_T0_REGISTRY, IDENTIFIER)
    if upstream != expected:
        raise ValueError(
            "Upstream T0-alpha configuration does not match Meristax's registered "
            f"architecture: expected {expected}, got {upstream}."
        )
    return upstream


def convert_torch_to_meristax(model: T0, torch_model) -> T0:
    state = torch_model.state_dict()
    dynamic, static = eqx.partition(model, eqx.is_array)
    flat, treedef = jax.tree_util.tree_flatten_with_path(dynamic)

    converted = []
    used = set()
    for tree_path, leaf in flat:
        meristax_name = stringify_name(tree_path)
        torch_name = _checkpoint_name(meristax_name)
        if torch_name not in state:
            raise KeyError(
                f"No T0 checkpoint tensor maps to Meristax parameter {meristax_name!r}; "
                f"expected {torch_name!r}."
            )
        array = to_numpy(state[torch_name])
        if array.dtype != np.float32:
            raise ValueError(
                f"{torch_name}: expected float32 checkpoint data, got {array.dtype}."
            )
        if tuple(array.shape) != tuple(leaf.shape):
            raise ValueError(
                f"{torch_name}: expected shape {tuple(leaf.shape)}, got {array.shape}."
            )
        converted_leaf = jnp.asarray(array)
        np.testing.assert_array_equal(np.asarray(converted_leaf), array)
        converted.append(converted_leaf)
        used.add(torch_name)

    quantile_name = "head.quantile_levels"
    if quantile_name not in state:
        raise KeyError(f"Missing T0 checkpoint tensor {quantile_name!r}.")
    np.testing.assert_array_equal(
        to_numpy(state[quantile_name]),
        np.asarray(model.quantile_levels, dtype=np.float32),
    )
    used.add(quantile_name)

    leftover = set(state) - used
    if leftover:
        raise KeyError(f"Unconverted T0 checkpoint tensors: {sorted(leftover)}")

    converted_tree = jax.tree_util.tree_unflatten(treedef, converted)
    return eqx.nn.inference_mode(
        eqx.combine(converted_tree, static),
        value=True,
    )


def make_fixture(torch, TimeSeries, *, seed: int):
    rng = np.random.default_rng(seed)
    context = rng.standard_normal((2, 2, 64)).astype(np.float32)
    future = rng.standard_normal((2, 1, 97)).astype(np.float32)

    context[0, 0, 5] = np.nan
    context[0, 1, 31:34] = np.nan
    context[1, 0, 63] = np.nan
    future[1, 0, 70] = np.nan

    series = TimeSeries.from_array(
        torch.from_numpy(context),
        torch.from_numpy(future),
    )
    arrays = {
        "values": to_numpy(series.variates),
        "mask": to_numpy(series.mask),
        "group_ids": to_numpy(series.group_ids),
        "variate_type": to_numpy(series.variate_type),
    }
    return series, arrays


def _assert_exact(name: str, jax_value, torch_value) -> None:
    np.testing.assert_array_equal(to_numpy(jax_value), to_numpy(torch_value))
    print(f"{name}: exact")


def forward(model: T0, arrays: dict, *, seed: int):
    """Run *model* on the fixture *arrays*."""
    return model(
        *(jnp.asarray(arrays[name]) for name in FIXTURE_INPUTS),
        key=jax.random.PRNGKey(seed),
        inference=True,
    )


def validate_stages(
    model: T0, torch_model, series, arrays: dict, *, seed: int
) -> dict[str, dict[str, float]]:
    """Compare every stage of *model* with *torch_model*; return the errors.

    Integer stages, the patches and attention masks, must match exactly.
    """
    import torch
    from t0.mask import compute_patch_attention_mask

    key = jax.random.PRNGKey(seed)
    values, mask, group_ids, variate_type = (
        jnp.asarray(arrays[name]) for name in FIXTURE_INPUTS
    )
    jax_patches = model._patch(values, mask, group_ids, variate_type)

    padded = torch_model.patcher.pad(series)
    torch_value_patches = torch_model.patcher.patch(padded.variates)
    torch_mask_patches = torch_model.patcher.patch(padded.mask)
    torch_type_patches = torch_model.patcher.patch(padded.variate_type)
    torch_group_patches = torch_model.patcher.patch(padded.group_ids)

    for name, jax_value, torch_value in zip(
        ("patched values", "patched mask", "patched groups", "patched types"),
        jax_patches,
        (
            torch_value_patches,
            torch_mask_patches,
            torch_group_patches,
            torch_type_patches,
        ),
    ):
        _assert_exact(name, jax_value, torch_value)

    jax_x = model.patch_encoder(
        jax_patches[0],
        jax_patches[1],
        jax_patches[3],
        key=key,
        inference=True,
    )
    with torch.inference_mode():
        torch_x = torch_model.patch_encoder(
            torch_value_patches,
            torch_mask_patches,
            torch_type_patches,
        )
    validation = {"patch encoder": TOLERANCE.check(jax_x, torch_x, "patch encoder")}

    jax_time_mask, jax_group_mask = model._masks(
        jax_patches[2],
        jax_patches[3],
        jax_patches[1],
    )
    torch_patch_groups = torch_group_patches[:, :, 0]
    torch_patch_types = torch_type_patches[:, :, 0]
    attendable = compute_patch_attention_mask(torch_mask_patches)
    padding_mask = ~attendable if not bool(attendable.all()) else None
    mask_builder = torch_model.transformer.mask_builder
    torch_time_mask = mask_builder.build_time_mask(
        torch_patch_groups,
        torch_patch_types,
        padding_mask,
    )
    torch_group_mask = mask_builder.expand_group_mask(
        mask_builder.build_group_mask(torch_patch_groups)
    )
    _assert_exact("time mask", jax_time_mask, torch_time_mask.squeeze(1))
    _assert_exact("group mask", jax_group_mask, torch_group_mask.squeeze(1))

    _, jax_blocks = model.blocks[0].intermediate_features(
        jax_x,
        time_attn_mask=jax_time_mask,
        group_attn_mask=jax_group_mask,
        key=key,
        inference=True,
        indices=tuple(range(model.num_layers)),
    )
    torch_blocks = []
    with torch.inference_mode():
        for layer in torch_model.transformer.layers:
            torch_x = layer(
                torch_x,
                time_attn_mask=torch_time_mask,
                group_attn_mask=torch_group_mask,
            )
            torch_blocks.append(torch_x)

    if len(jax_blocks) != len(torch_blocks):
        raise ValueError(
            f"Expected {len(torch_blocks)} Meristax block outputs, got {len(jax_blocks)}."
        )
    for index, (jax_block, torch_block) in enumerate(
        zip(jax_blocks, torch_blocks, strict=True)
    ):
        attention_type = model.blocks[0].blocks[index].attention_type
        label = f"transformer block {index:02d} ({attention_type})"
        validation[label] = TOLERANCE.check(jax_block, torch_block, label)

    jax_norm = model.out_norm(jax_blocks[-1])
    with torch.inference_mode():
        torch_norm = torch_model.transformer.out_norm(torch_blocks[-1])
    validation["transformer output norm"] = TOLERANCE.check(
        jax_norm, torch_norm, "transformer output norm"
    )

    jax_decoded = model.decoder(jax_norm, key=key, inference=True).reshape(
        *jax_norm.shape[:-1],
        model.patch_size,
        len(model.quantile_levels),
    )
    with torch.inference_mode():
        torch_decoded = torch_model.decoder(torch_norm).unflatten(
            -1,
            (torch_model.patch_size, torch_model.head.n_quantiles),
        )
        torch_quantiles = torch_model.head(torch_decoded)
    validation["decoder"] = TOLERANCE.check(jax_decoded, torch_decoded, "decoder")

    first = jax_decoded[..., :1]
    jax_quantiles = jnp.concatenate(
        (
            first,
            first + jnp.cumsum(jax.nn.softplus(jax_decoded[..., 1:]), axis=-1),
        ),
        axis=-1,
    )
    validation["quantile head"] = TOLERANCE.check(
        jax_quantiles, torch_quantiles, "quantile head"
    )
    return validation


def save_reference(path: Path, arrays: dict, output) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays, output=to_numpy(output))
    print(f"Saved T0-alpha reference to {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert and validate the official T0-alpha checkpoint."
    )
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    add_output_arguments(parser)
    parser.add_argument(
        "--reference-dir",
        type=resolved_path,
        default=REFERENCE_DIR,
        help="Directory to write the reference arrays into.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-sha256", default=CHECKPOINT_SHA256)
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved work without importing Torch or accessing the Hub.",
    )
    args = parser.parse_args(argv)
    if not args.references_only and not pending_variants(parser, args, [IDENTIFIER]):
        parser.exit()
    return args


def main(argv=None):
    args = parse_args(argv)
    reference_path = args.reference_dir / REFERENCE_PATH
    print(
        f"{IDENTIFIER}: model={args.model_id} revision={args.revision} "
        f"checkpoint_sha256={args.checkpoint_sha256} seed={args.seed} "
        f"reference={reference_path} output={args.output_dir / IDENTIFIER}"
    )
    if args.dry_run:
        return

    try:
        import torch
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError
        from t0 import T0Forecaster
        from t0.data import TimeSeries
    except ImportError as exc:
        raise ImportError(
            "T0 conversion requires the `reference` dependency group; run "
            "`uv sync --group dev --group reference`."
        ) from exc

    try:
        snapshot = Path(
            snapshot_download(
                repo_id=args.model_id,
                revision=args.revision,
                allow_patterns=("config.json", "model.safetensors"),
            )
        )
    except GatedRepoError as exc:
        raise RuntimeError(
            "T0-alpha is gated. Accept its Hugging Face terms and authenticate "
            "with `hf auth login` or HF_TOKEN before running this script."
        ) from exc

    verify_upstream(snapshot / "model.safetensors", args.checkpoint_sha256)

    torch_model = T0Forecaster.from_pretrained(str(snapshot)).cpu().eval()
    model_config = _model_config(torch_model)
    series, arrays = make_fixture(torch, TimeSeries, seed=args.seed)
    with torch.inference_mode():
        official_output = torch_model(series)

    if args.references_only:
        save_reference(reference_path, arrays, official_output)
        return

    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        model = T0(**model_config, key=jax.random.PRNGKey(args.seed))
        model = convert_torch_to_meristax(model, torch_model)
        validation = validate_stages(model, torch_model, series, arrays, seed=args.seed)
        probe = partial(forward, arrays=arrays, seed=args.seed)
        outputs = probe(model)
        validation["public backbone forward"] = TOLERANCE.check(
            outputs, official_output, "public backbone forward"
        )
        save_converted(
            args.output_dir,
            IDENTIFIER,
            model,
            model_config,
            provenance={
                "upstream_repo": args.model_id,
                "upstream_revision": args.revision,
                "checkpoint": "model.safetensors",
                "checkpoint_sha256": args.checkpoint_sha256,
                "torch_version": torch.__version__,
                "validation": validation,
                "tolerance": asdict(TOLERANCE),
            },
            probe=probe,
            outputs=outputs,
        )

    save_reference(reference_path, arrays, official_output)


if __name__ == "__main__":
    main()
