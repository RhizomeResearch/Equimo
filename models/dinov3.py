# ruff: noqa: E402
import argparse
import gc
import hashlib
import os
import tempfile
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == SCRIPT_DIR:
    sys.path.pop(0)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from einops import rearrange
from jax.tree_util import GetAttrKey, SequenceKey

import meristax.vision.models as mxvm
from meristax.conversion.utils import (
    convert_torch_to_equinox,
    expand_torch_tensor,
    torch_parameter_name,
)
from meristax.serialization import load_weights, save_model

DINOV3_LOCAL_ROPE_CFG = {
    "strategy": "period",
    "base": 100.0,
    "normalize_coords": "separate",
    "rescale_coords": 2.0,
    "dtype": "float32",
    "periods_dtype": "float32",
}


def compare(j, t) -> float:
    j = np.array(j)
    if hasattr(t, "detach"):
        t = t.squeeze().detach().cpu().numpy()
    return float(np.mean(np.abs(j - t)))


def _expected_rope_freqs(cfg: dict) -> jax.Array:
    num_heads = cfg["num_heads"]
    if isinstance(num_heads, list):
        num_heads = num_heads[0]
    D_head = cfg["dim"] // num_heads
    return DINOV3_LOCAL_ROPE_CFG["base"] ** (
        2.0 * jnp.arange(D_head // 4, dtype=jnp.float32) / float(D_head // 2)
    )


def _assert_rope_freqs(model, cfg: dict, name: str) -> None:
    rope = model.local_pos_embed.patch_rope
    expected = _expected_rope_freqs(cfg)
    if rope.freqs.dtype != jnp.float32:
        raise AssertionError(f"{name}: RoPE freqs dtype is {rope.freqs.dtype}")
    if not np.allclose(np.asarray(rope.freqs), np.asarray(expected), rtol=0, atol=0):
        err = float(np.max(np.abs(np.asarray(rope.freqs - expected))))
        raise AssertionError(f"{name}: RoPE freqs differ from fp32 periods: {err}")


def _fix_torch_rope_periods(torch_model, cfg: dict, name: str) -> None:
    torch_model.rope_embed._init_weights()
    periods = torch_model.rope_embed.periods.detach().cpu().numpy()
    expected = np.asarray(_expected_rope_freqs(cfg))
    if not np.allclose(periods, expected, rtol=0, atol=0):
        err = float(np.max(np.abs(periods - expected)))
        raise AssertionError(
            f"{name}: Torch RoPE periods differ from fp32 periods: {err}"
        )


def _tree_get(tree, path: tuple):
    leaf = tree
    for key in path:
        if isinstance(key, GetAttrKey):
            leaf = getattr(leaf, key.name)
        elif isinstance(key, SequenceKey):
            leaf = leaf[key.idx]
        else:
            raise TypeError(f"Unsupported tree path key: {key!r}")
    return leaf


def _stream_torch_state_into_equinox(
    model,
    checkpoint_path: str,
    *,
    replace_cfg: dict[str, str],
    expand_cfg: dict[str, list],
    squeeze_cfg: dict[str, int | None],
    torch_whitelist: list[str],
    jax_whitelist: list[str],
    torch,
):
    state = torch.load(checkpoint_path, map_location="cpu", mmap=True)
    used: set[str] = set()
    params = eqx.filter(model, eqx.is_array)
    flat, _ = jax.tree_util.tree_flatten_with_path(params)

    for path, leaf in flat:
        param_path = torch_parameter_name(path, replace_cfg)
        if param_path not in state:
            if param_path not in jax_whitelist:
                raise AttributeError(
                    f"{param_path} ({leaf.shape}) not found in PyTorch checkpoint."
                )
            continue

        torch_param = state[param_path]
        if param_path in expand_cfg:
            torch_param = expand_torch_tensor(torch_param, *expand_cfg[param_path])
        if param_path in squeeze_cfg:
            torch_param = torch.squeeze(torch_param, dim=squeeze_cfg[param_path])
        if leaf.shape != torch_param.shape:
            raise ValueError(
                f"`{param_path}`: expected shape ({leaf.shape}) does not match "
                f"its PyTorch checkpoint ({torch_param.shape})."
            )

        array = np.asarray(torch_param.detach().cpu().numpy())
        new_leaf = jnp.asarray(array)
        new_leaf.block_until_ready()
        model = eqx.tree_at(
            lambda tree, path=path: _tree_get(tree, path),
            model,
            new_leaf,
        )
        used.add(param_path)
        del torch_param, array, new_leaf
        gc.collect()

    leftovers = {
        name
        for name in set(state) - used - {"rope_embed.periods"}
        if not name.endswith(".attn.qkv.bias_mask")
    }
    leftovers -= set(torch_whitelist)
    if leftovers:
        raise AttributeError(
            f"PyTorch checkpoint contains unconverted parameters: {sorted(leftovers)}"
        )
    del state
    gc.collect()
    return eqx.nn.inference_mode(model, True)


def _torch_x_prenorm(
    *,
    torch,
    torch_hub_cfg: dict,
    cfg: dict,
    name: str,
    arr: np.ndarray,
) -> np.ndarray:
    torch_model = torch.hub.load(
        torch_hub_cfg["repo_or_dir"],
        torch_hub_cfg["model"],
        source=torch_hub_cfg["source"],
        pretrained=False,
        weights=torch_hub_cfg["weights"],
    )
    state = torch.load(torch_hub_cfg["weights"], map_location="cpu", mmap=True)
    torch_model.load_state_dict(state, strict=True)
    del state
    _fix_torch_rope_periods(torch_model, cfg, name)
    torch_model.eval()

    torch_arr = torch.tensor(arr).unsqueeze(0).float()
    with torch.no_grad():
        torch_features = (
            torch_model.forward_features(torch_arr)["x_prenorm"]
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
        )
    del torch_model, torch_arr
    gc.collect()
    return torch_features


weights = {
    # LVD
    "dinov3_vits16_pretrain_lvd1689m": str(
        (
            Path(
                "~/.cache/torch/hub/dinov3/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
            )
        ).expanduser()
    ),
    "dinov3_vits16plus_pretrain_lvd1689m": str(
        (
            Path(
                "~/.cache/torch/hub/dinov3/weights/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth"
            )
        ).expanduser()
    ),
    "dinov3_vitb16_pretrain_lvd1689m": str(
        (
            Path(
                "~/.cache/torch/hub/dinov3/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
            )
        ).expanduser()
    ),
    "dinov3_vitl16_pretrain_lvd1689m": str(
        (
            Path(
                "~/.cache/torch/hub/dinov3/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
            )
        ).expanduser()
    ),
    "dinov3_vith16plus_pretrain_lvd1689m": str(
        (
            Path(
                "~/.cache/torch/hub/dinov3/weights/dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
            )
        ).expanduser()
    ),
    "dinov3_vit7b16_pretrain_lvd1689m": str(
        (
            Path(
                "~/.cache/torch/hub/dinov3/weights/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth"
            )
        ).expanduser()
    ),
    # SAT
    "dinov3_vitl16_pretrain_sat493m": str(
        (
            Path(
                "~/.cache/torch/hub/dinov3/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
            )
        ).expanduser()
    ),
    "dinov3_vit7b16_pretrain_sat493m": str(
        (
            Path(
                "~/.cache/torch/hub/dinov3/weights/dinov3_vit7b16_pretrain_sat493m-a6675841.pth"
            )
        ).expanduser()
    ),
}

configs = {
    "dinov3_vits16_pretrain_lvd1689m": {
        "dim": 384,
        "num_heads": 6,
        "depths": [12],
        "reg_tokens": 4,
        "mlp_ratio": 4.0,
    },
    "dinov3_vits16plus_pretrain_lvd1689m": {
        "dim": 384,
        "num_heads": 6,
        "depths": [12],
        "reg_tokens": 4,
        "mlp_ratio": 6.0,
        "ffn_layer": "swiglu",
    },
    "dinov3_vitb16_pretrain_lvd1689m": {
        "dim": 768,
        "num_heads": 12,
        "depths": [12],
        "reg_tokens": 4,
        "mlp_ratio": 4.0,
    },
    "dinov3_vitl16_pretrain_lvd1689m": {
        "dim": 1024,
        "num_heads": 16,
        "depths": [24],
        "reg_tokens": 4,
        "mlp_ratio": 4.0,
    },
    "dinov3_vith16plus_pretrain_lvd1689m": {
        "dim": 1280,
        "num_heads": 20,
        "depths": [32],
        "reg_tokens": 4,
        "mlp_ratio": 6.0,
        "ffn_layer": "swiglu",
    },
    "dinov3_vit7b16_pretrain_lvd1689m": {
        "dim": 4096,
        "num_heads": 32,
        "depths": [40],
        "reg_tokens": 4,
        "mlp_ratio": 3.0,
        "untie_global_and_local_cls_norm": True,
        "ffn_layer": "swiglu",
        "ffn_kwargs": {"align_to": 64},
        "qkv_bias": False,
    },
    "dinov3_vitl16_pretrain_sat493m": {
        "dim": 1024,
        "num_heads": 16,
        "depths": [24],
        "reg_tokens": 4,
        "mlp_ratio": 4.0,
        "untie_global_and_local_cls_norm": True,
    },
    "dinov3_vit7b16_pretrain_sat493m": {
        "dim": 4096,
        "num_heads": 32,
        "depths": [40],
        "reg_tokens": 4,
        "mlp_ratio": 3.0,
        "untie_global_and_local_cls_norm": True,
        "ffn_layer": "swiglu",
        "ffn_kwargs": {"align_to": 64},
        "qkv_bias": False,
    },
}


CONVNEXT_VARIANTS: dict[str, dict[str, str]] = {
    "dinov3_convnext_tiny_pretrain_lvd1689m": {
        "hf_repo": "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
        "hf_revision": "10d30274b4d445111e2d5bf75ac93bbd94db274b",
        "safetensors_sha256": (
            "bd30a9459d6149564ef53af6e8a1999980953b009b94cde836ac1bac4d339cb2"
        ),
        "pth_filename": "dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth",
    },
    "dinov3_convnext_small_pretrain_lvd1689m": {
        "hf_repo": "facebook/dinov3-convnext-small-pretrain-lvd1689m",
        "hf_revision": "421020015aa4266363db803b6049a529999afb1e",
        "safetensors_sha256": (
            "8182492b73345ceb449ed6be0de486d778a73afb273ba2684de785a71ef1da9d"
        ),
        "pth_filename": "dinov3_convnext_small_pretrain_lvd1689m-296db49d.pth",
    },
    "dinov3_convnext_base_pretrain_lvd1689m": {
        "hf_repo": "facebook/dinov3-convnext-base-pretrain-lvd1689m",
        "hf_revision": "e619358a5fe272554f17d2fb6cc65a679326bac0",
        "safetensors_sha256": (
            "ec90bd798b5fc5b8e30443796a6c24a7a73e28ad85c6c0ceda78b1d249a694cc"
        ),
        "pth_filename": "dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth",
    },
    "dinov3_convnext_large_pretrain_lvd1689m": {
        "hf_repo": "facebook/dinov3-convnext-large-pretrain-lvd1689m",
        "hf_revision": "e959efa74c867491dcfe3ec3e4f97382e39025b3",
        "safetensors_sha256": (
            "8bab82eaa133954d0557bebf70416e0b667fa417a19ea47b697683b34190633d"
        ),
        "pth_filename": "dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth",
    },
}

ALL_VARIANTS = sorted(configs) + sorted(CONVNEXT_VARIANTS)

_CONVNEXT_IMG_SIZE = 224
_CONVNEXT_MAX_MEAN_ERROR = 5e-4
_CONVNEXT_ATOL = 5e-4
_CONVNEXT_RTOL = 1e-4


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_outputs(actual, expected, label: str) -> dict[str, float]:
    actual_arr = np.asarray(actual)
    expected_arr = np.asarray(expected)
    if actual_arr.shape != expected_arr.shape:
        raise ValueError(
            f"{label}: shape mismatch {actual_arr.shape} != {expected_arr.shape}"
        )
    if not (np.isfinite(actual_arr).all() and np.isfinite(expected_arr).all()):
        raise ValueError(f"{label}: non-finite outputs")
    diff = np.abs(actual_arr - expected_arr)
    metrics = {
        "mean_absolute_error": float(diff.mean()),
        "max_absolute_error": float(diff.max()),
    }
    if metrics["mean_absolute_error"] >= _CONVNEXT_MAX_MEAN_ERROR:
        raise ValueError(f"{label}: conversion error {metrics}")
    np.testing.assert_allclose(
        actual_arr,
        expected_arr,
        atol=_CONVNEXT_ATOL,
        rtol=_CONVNEXT_RTOL,
        err_msg=label,
    )
    return metrics


def convnext_conversion_config(
    depths: list[int], *, source: str = "huggingface"
) -> tuple[dict[str, str], dict[str, list]]:
    """Build parameter rename and axis-expansion maps for DINOv3 ConvNeXt."""
    if source == "huggingface":
        replace_cfg = {
            "blocks.0.downsample.conv": "model.stages.0.downsample_layers.0",
            "blocks.0.downsample.norm": "model.stages.0.downsample_layers.1",
            "downsample.norm": "downsample_layers.0",
            "downsample.conv": "downsample_layers.1",
            ".blocks.": ".layers.",
            "blocks.": "model.stages.",
            "dwconv": "depthwise_conv",
            "pwconv1": "pointwise_conv1",
            "pwconv2": "pointwise_conv2",
            "ls.gamma": "gamma",
            "norm.": "layer_norm.",
        }
        expand_cfg: dict[str, list] = {
            "model.stages.0.downsample_layers.0.bias": ["after", 2],
        }
        for stage_index, depth in enumerate(depths):
            if stage_index > 0:
                expand_cfg[f"model.stages.{stage_index}.downsample_layers.1.bias"] = [
                    "after",
                    2,
                ]
            for block_index in range(depth):
                base = f"model.stages.{stage_index}.layers.{block_index}"
                for suffix in (
                    "depthwise_conv.bias",
                    "pointwise_conv1.weight",
                    "pointwise_conv1.bias",
                    "pointwise_conv2.weight",
                    "pointwise_conv2.bias",
                ):
                    expand_cfg[f"{base}.{suffix}"] = ["after", 2]
        return replace_cfg, expand_cfg

    if source == "local":
        replace_cfg = {
            "blocks.0.downsample.conv": "downsample_layers.0.0",
            "blocks.0.downsample.norm": "downsample_layers.0.1",
            "blocks.1.downsample.norm": "downsample_layers.1.0",
            "blocks.1.downsample.conv": "downsample_layers.1.1",
            "blocks.2.downsample.norm": "downsample_layers.2.0",
            "blocks.2.downsample.conv": "downsample_layers.2.1",
            "blocks.3.downsample.norm": "downsample_layers.3.0",
            "blocks.3.downsample.conv": "downsample_layers.3.1",
            ".blocks.": ".",
            "blocks.": "stages.",
            "ls.gamma": "gamma",
        }
        expand_cfg = {
            "downsample_layers.0.0.bias": ["after", 2],
            "downsample_layers.1.1.bias": ["after", 2],
            "downsample_layers.2.1.bias": ["after", 2],
            "downsample_layers.3.1.bias": ["after", 2],
        }
        for stage_index, depth in enumerate(depths):
            for block_index in range(depth):
                base = f"stages.{stage_index}.{block_index}"
                for suffix in (
                    "dwconv.bias",
                    "pwconv1.weight",
                    "pwconv1.bias",
                    "pwconv2.weight",
                    "pwconv2.bias",
                ):
                    expand_cfg[f"{base}.{suffix}"] = ["after", 2]
        return replace_cfg, expand_cfg

    raise ValueError(f"Unsupported DINOv3 ConvNeXt conversion source: {source!r}")


def _convert_convnext_variant(
    name: str,
    *,
    args: argparse.Namespace,
    key: jax.Array,
    torch,
) -> None:
    from meristax.vision.models.convnext import _CONVNEXT_REGISTRY

    spec = CONVNEXT_VARIANTS[name]
    save_path = args.output_dir / name
    archive_path = save_path.with_name(f"{save_path.name}.tar.lz4")
    if os.environ.get("MERISTAX_DINOV3_RESUME") == "1" and archive_path.exists():
        print(f"{name}: archive exists, skipping because MERISTAX_DINOV3_RESUME=1")
        return

    print(f"Converting {name}...")
    model = getattr(mxvm, name)(pretrained=False, key=key)
    depths = [len(chunk.blocks) for chunk in model.blocks]
    base_cfg, variant_cfg = _CONVNEXT_REGISTRY[name]
    model_cfg = base_cfg | variant_cfg

    if args.source_dir is None:
        try:
            from huggingface_hub import hf_hub_download
            from transformers import AutoModel
            import transformers
        except ImportError as exc:
            raise ImportError(
                "`transformers` and `huggingface_hub` are required for Hugging Face "
                "DINOv3 ConvNeXt conversion."
            ) from exc

        repo_id = spec["hf_repo"]
        revision = spec["hf_revision"]
        safetensors_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="model.safetensors",
                revision=revision,
            )
        )
        actual_sha256 = _sha256_file(safetensors_path)
        if actual_sha256 != spec["safetensors_sha256"]:
            raise ValueError(
                f"{name}: model.safetensors SHA-256 is {actual_sha256}, "
                f"expected {spec['safetensors_sha256']}"
            )
        torch_model = AutoModel.from_pretrained(repo_id, revision=revision).eval()
        replace_cfg, expand_cfg = convnext_conversion_config(
            depths, source="huggingface"
        )
        model, torch_model = convert_torch_to_equinox(
            model,
            replace_cfg,
            expand_cfg,
            {},
            [],
            [],
            strict=True,
            source="custom",
            torch_model=torch_model,
            return_torch=True,
        )
        provenance = {
            "source": "huggingface",
            "repository": repo_id,
            "upstream_revision": revision,
            "checkpoint": "model.safetensors",
            "checkpoint_sha256": actual_sha256,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "act_layer": "exactgelu",
        }
    else:
        torch_name = "_".join(name.split("_")[:-2])
        torch_hub_cfg = {
            "repo_or_dir": str(args.source_dir),
            "model": torch_name,
            "source": "local",
            "weights": str(args.checkpoint_paths[name]),
        }
        replace_cfg, expand_cfg = convnext_conversion_config(depths, source="local")
        model, torch_model = convert_torch_to_equinox(
            model,
            replace_cfg,
            expand_cfg,
            {},
            [],
            [],
            strict=True,
            torch_hub_cfg=torch_hub_cfg,
            return_torch=True,
        )
        provenance = torch_hub_cfg | {
            "upstream_revision": args.upstream_revision,
            "torch_version": torch.__version__,
            "act_layer": "exactgelu",
        }

    model = eqx.nn.inference_mode(model, True)
    torch_model.eval()

    validation = []
    last_jax_arr = None
    last_jax_pooled = None
    for validation_seed in (args.seed, args.seed + 1):
        arr = (
            np.random.default_rng(validation_seed)
            .standard_normal((3, _CONVNEXT_IMG_SIZE, _CONVNEXT_IMG_SIZE))
            .astype(np.float32)
        )
        jax_arr = jnp.asarray(arr)
        torch_arr = torch.from_numpy(arr).unsqueeze(0)

        jax_features = model.features(jax_arr, inference=True, key=key)
        jax_patch_tokens = jax.vmap(model.norm)(
            rearrange(jax_features, "c h w -> (h w) c")
        )
        jax_pooled = model(jax_arr, inference=True, key=key)

        with torch.no_grad():
            if args.source_dir is None:
                torch_outputs = torch_model(torch_arr)
                torch_pooled = torch_outputs.pooler_output[0].cpu().numpy()
                torch_patch_tokens = (
                    torch_outputs.last_hidden_state[0, 1:].cpu().numpy()
                )
            else:
                torch_outputs = torch_model.forward_features(torch_arr)
                torch_pooled = torch_outputs["x_norm_clstoken"][0].cpu().numpy()
                torch_patch_tokens = (
                    torch_outputs["x_norm_patchtokens"][0].cpu().numpy()
                )

        metrics = {
            "seed": validation_seed,
            "input_size": [3, _CONVNEXT_IMG_SIZE, _CONVNEXT_IMG_SIZE],
            "pooler_output": _validate_outputs(
                jax_pooled,
                torch_pooled,
                f"{name}:pooler_output(seed={validation_seed})",
            ),
            "patch_tokens": _validate_outputs(
                jax_patch_tokens,
                torch_patch_tokens,
                f"{name}:patch_tokens(seed={validation_seed})",
            ),
        }
        validation.append(metrics)
        print(f"{name} seed={validation_seed} parity: {metrics}", flush=True)
        last_jax_arr = jax_arr
        last_jax_pooled = jax_pooled

    del torch_model
    gc.collect()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir) as temporary:
        staged = save_model(
            Path(temporary) / name,
            model,
            model_cfg,
            provenance
            | {
                "validation": validation,
                "tolerances": {
                    "mean_absolute_error": _CONVNEXT_MAX_MEAN_ERROR,
                    "atol": _CONVNEXT_ATOL,
                    "rtol": _CONVNEXT_RTOL,
                },
            },
            compression=True,
        )
        restored = load_weights(
            getattr(mxvm, name)(pretrained=False, key=key), path=staged
        )
        restored = eqx.nn.inference_mode(restored, True)
        np.testing.assert_array_equal(
            np.asarray(restored(last_jax_arr, inference=True, key=key)),
            np.asarray(last_jax_pooled),
            err_msg=f"{name}: archive round trip",
        )
        staged.replace(archive_path)

    archive_sha256 = _sha256_file(archive_path)
    print(f"{name} saved: {archive_path} sha256={archive_sha256}", flush=True)
    del model, restored
    gc.collect()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Convert DINOv3 checkpoints.")
    parser.add_argument("variants", nargs="*", choices=ALL_VARIANTS)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help=(
            "Pinned facebookresearch/dinov3 checkout used by torch.hub "
            "(required for ViT variants; optional for ConvNeXt variants, which "
            "default to pinned Hugging Face safetensors)."
        ),
    )
    checkpoints = parser.add_mutually_exclusive_group(required=False)
    checkpoints.add_argument("--checkpoint-root", type=Path)
    checkpoints.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint path when converting exactly one variant.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("~/.cache/meristax/dinov3").expanduser(),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--upstream-revision",
        default=None,
        help="Commit of the supplied DINOv3 source checkout (required with --source-dir).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print resolved work without importing Torch.",
    )
    args = parser.parse_args(argv)

    args.variants = args.variants or sorted(configs)
    has_vit = any(variant in configs for variant in args.variants)
    uses_local = args.source_dir is not None or has_vit

    if args.checkpoint is not None and len(args.variants) != 1:
        parser.error("--checkpoint requires exactly one variant")
    args.output_dir = args.output_dir.expanduser().resolve()

    if uses_local:
        if args.source_dir is None:
            parser.error("--source-dir is required for ViT variants")
        if args.upstream_revision is None:
            parser.error("--upstream-revision is required with --source-dir")
        if args.checkpoint is None and args.checkpoint_root is None:
            parser.error(
                "one of --checkpoint or --checkpoint-root is required with --source-dir"
            )
        args.source_dir = args.source_dir.expanduser().resolve()
        if not args.source_dir.is_dir():
            parser.error(f"source directory does not exist: {args.source_dir}")
        if args.checkpoint is not None:
            checkpoint_paths = {
                args.variants[0]: args.checkpoint.expanduser().resolve()
            }
        else:
            checkpoint_root = args.checkpoint_root.expanduser().resolve()
            if not checkpoint_root.is_dir():
                parser.error(f"checkpoint root does not exist: {checkpoint_root}")
            checkpoint_paths = {
                variant: checkpoint_root
                / (
                    CONVNEXT_VARIANTS[variant]["pth_filename"]
                    if variant in CONVNEXT_VARIANTS
                    else Path(weights[variant]).name
                )
                for variant in args.variants
            }
        for checkpoint in checkpoint_paths.values():
            if not checkpoint.is_file():
                parser.error(f"checkpoint does not exist: {checkpoint}")
        args.checkpoint_paths = checkpoint_paths
    else:
        if args.checkpoint is not None or args.checkpoint_root is not None:
            parser.error("--checkpoint/--checkpoint-root requires --source-dir")
        args.checkpoint_paths = {}
    return args


def main(argv=None):
    args = parse_args(argv)
    for variant in args.variants:
        if variant in CONVNEXT_VARIANTS and args.source_dir is None:
            spec = CONVNEXT_VARIANTS[variant]
            print(
                f"{variant}: source=huggingface repository={spec['hf_repo']} "
                f"upstream_revision={spec['hf_revision']} seed={args.seed} "
                f"output={args.output_dir / variant}"
            )
        else:
            print(
                f"{variant}: source={args.source_dir} "
                f"upstream_revision={args.upstream_revision} "
                f"checkpoint={args.checkpoint_paths[variant]} seed={args.seed} "
                f"output={args.output_dir / variant}"
            )
    if args.dry_run:
        return

    try:
        import torch
    except ImportError as exc:
        raise ImportError("`torch` not available") from exc

    key = jax.random.PRNGKey(args.seed)
    dinov3_config = {
        "img_size": 224,
        "in_channels": 3,
        "patch_size": 16,
        "num_classes": 0,
        "use_mask_token": True,
        "use_global_pos_embed": False,
        "use_local_pos_embed": True,
        "reg_tokens": 4,
        "init_values": 1e-5,
        "eps": 1e-5,
        "dynamic_img_size": True,
        "act_layer": "exactgelu",
        "local_pos_embed_config_patch": DINOV3_LOCAL_ROPE_CFG,
    }
    rng = np.random.default_rng(args.seed)

    resume = os.environ.get("MERISTAX_DINOV3_RESUME") == "1"

    for name in args.variants:
        if name in CONVNEXT_VARIANTS:
            _convert_convnext_variant(name, args=args, key=key, torch=torch)
            continue

        config = configs[name]
        print(f"Converting {name}...")

        cfg = dinov3_config | config
        save_path = args.output_dir / name
        archive_path = save_path.with_name(f"{save_path.name}.tar.lz4")
        if resume and archive_path.exists():
            print(f"{name}: archive exists, skipping because MERISTAX_DINOV3_RESUME=1")
            continue

        torch_name = "_".join(name.split("_")[:-2])
        torch_hub_cfg = {
            "repo_or_dir": str(args.source_dir),
            "model": torch_name,
            "source": "local",
            "weights": str(args.checkpoint_paths[name]),
        }
        # model = torch.hub.load(**torch_hub_cfg)

        replace_cfg = {
            "reg_tokens": "storage_tokens",
            "blocks.0.blocks": "blocks",
            ".prenorm.": ".norm1.",
            ".norm.": ".norm2.",
        }
        expand_cfg = {"patch_embed.proj.bias": ["after", 2]}
        squeeze_cfg = {
            "pos_embed": 0,
            "cls_token": 0,
            "storage_tokens": 0,
        }
        torch_whitelist = []
        jax_whitelist = []

        arr = rng.standard_normal((3, cfg["img_size"], cfg["img_size"])).astype(
            np.float32
        )
        jax_arr = jnp.array(arr)

        if cfg["dim"] >= 4096:
            torch_features = _torch_x_prenorm(
                torch=torch,
                torch_hub_cfg=torch_hub_cfg,
                cfg=cfg,
                name=name,
                arr=arr,
            )
            dinov3 = mxvm.VisionTransformer(
                **cfg,
                key=key,
            )
            dinov3 = _stream_torch_state_into_equinox(
                dinov3,
                str(args.checkpoint_paths[name]),
                replace_cfg=replace_cfg,
                expand_cfg=expand_cfg,
                squeeze_cfg=squeeze_cfg,
                torch_whitelist=torch_whitelist,
                jax_whitelist=jax_whitelist,
                torch=torch,
            )
        else:
            dinov3 = mxvm.VisionTransformer(
                **cfg,
                key=key,
            )
            dinov3, torch_model = convert_torch_to_equinox(
                dinov3,
                replace_cfg,
                expand_cfg,
                squeeze_cfg,
                torch_whitelist,
                jax_whitelist,
                strict=True,
                torch_hub_cfg=torch_hub_cfg,
                return_torch=True,
            )
            dinov3 = eqx.nn.inference_mode(dinov3, True)
            _fix_torch_rope_periods(torch_model, cfg, name)
            with torch.no_grad():
                torch_features = torch_model.forward_features(
                    torch.tensor(arr).unsqueeze(0).float()
                )["x_prenorm"]
            del torch_model
            gc.collect()

        _assert_rope_freqs(dinov3, cfg, name)

        err = compare(
            dinov3.features(jax_arr, inference=True, key=key),
            torch_features,
        )
        assert err < 5e-4, f"{name} conversion error: {err}"
        print(f"{name} conversion MAE: {err:.3e}")

        save_model(
            save_path,
            dinov3,
            cfg,
            torch_hub_cfg | {"upstream_revision": args.upstream_revision},
            compression=True,
        )
        del dinov3
        gc.collect()

        loaded = mxvm.VisionTransformer(
            **cfg,
            key=key,
        )
        loaded = load_weights(loaded, path=archive_path)
        loaded = eqx.nn.inference_mode(loaded, True)
        _assert_rope_freqs(loaded, cfg, name)
        archive_err = compare(
            loaded.features(jax_arr, inference=True, key=key),
            torch_features,
        )
        assert archive_err < 5e-4, f"{name} archive error: {archive_err}"
        print(f"{name} archive MAE: {archive_err:.3e}")


if __name__ == "__main__":
    main()
