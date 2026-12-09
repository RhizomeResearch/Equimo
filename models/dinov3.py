"""Convert the DINOv3 ViT and ConvNeXt checkpoints.

ViT variants are converted from a pinned facebookresearch/dinov3 checkout and
its ``.pth`` checkpoints; ConvNeXt variants default to the pinned Hugging Face
``safetensors`` and accept the same local checkout instead.
"""

import argparse
import gc
import sys
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from dataclasses import asdict

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from einops import rearrange
from models._conversion import (
    Tolerance,
    add_checkpoint_arguments,
    add_output_arguments,
    existing_directory,
    fill_template,
    image_features,
    pending_variants,
    reference_convnext_conversion_config,
    resolve_checkpoints,
    save_converted,
    variant_config,
    verify_upstream,
    vit_conversion_config,
)
from models.convnext import TOLERANCE as CONVNEXT_TOLERANCE

import meristax.vision.models as mxvm
from meristax.conversion.utils import convert_torch_to_equinox
from meristax.vision.models.convnext import _CONVNEXT_REGISTRY
from meristax.vision.models.vit import _VIT_REGISTRY

# Upstream checkpoint file of each ViT variant, as torch.hub names it.
CHECKPOINT_FILENAMES = {
    "dinov3_vits16_pretrain_lvd1689m": "dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "dinov3_vits16plus_pretrain_lvd1689m": (
        "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth"
    ),
    "dinov3_vitb16_pretrain_lvd1689m": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "dinov3_vitl16_pretrain_lvd1689m": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    "dinov3_vith16plus_pretrain_lvd1689m": (
        "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
    ),
    "dinov3_vit7b16_pretrain_lvd1689m": "dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth",
    "dinov3_vitl16_pretrain_sat493m": "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
    "dinov3_vit7b16_pretrain_sat493m": "dinov3_vit7b16_pretrain_sat493m-a6675841.pth",
}
VIT_TOLERANCE = Tolerance(max_mean_absolute_error=5e-4)


def _expected_rope_freqs(cfg: dict) -> jax.Array:
    num_heads = cfg["num_heads"]
    if isinstance(num_heads, list):
        num_heads = num_heads[0]
    head_dim = cfg["dim"] // num_heads
    base = cfg["local_pos_embed_config_patch"]["base"]
    return base ** (
        2.0 * jnp.arange(head_dim // 4, dtype=jnp.float32) / float(head_dim // 2)
    )


def _assert_rope_freqs(model, cfg: dict, name: str) -> None:
    rope = model.local_pos_embed.patch_rope
    expected = _expected_rope_freqs(cfg)
    if rope.freqs.dtype != jnp.float32:
        raise AssertionError(f"{name}: RoPE freqs dtype is {rope.freqs.dtype}")
    if not np.array_equal(np.asarray(rope.freqs), np.asarray(expected)):
        err = float(np.max(np.abs(np.asarray(rope.freqs - expected))))
        raise AssertionError(f"{name}: RoPE freqs differ from fp32 periods: {err}")


def _fix_torch_rope_periods(torch_model, cfg: dict, name: str) -> None:
    torch_model.rope_embed._init_weights()
    periods = torch_model.rope_embed.periods.detach().cpu().numpy()
    expected = np.asarray(_expected_rope_freqs(cfg))
    if not np.array_equal(periods, expected):
        err = float(np.max(np.abs(periods - expected)))
        raise AssertionError(
            f"{name}: Torch RoPE periods differ from fp32 periods: {err}"
        )


def _local_hub_config(args: argparse.Namespace, name: str) -> dict[str, str]:
    """The ``torch.hub.load`` arguments of *name* in the local checkout."""
    return {
        "repo_or_dir": str(args.source_dir),
        "model": "_".join(name.split("_")[:-2]),
        "source": "local",
        "weights": str(args.checkpoint_paths[name]),
    }


def _torch_x_prenorm(
    *,
    torch,
    torch_hub_cfg: dict,
    cfg: dict,
    name: str,
    arr: np.ndarray,
) -> np.ndarray:
    """The upstream model's pre-norm tokens of *arr*; the model is freed after."""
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

    with torch.no_grad():
        torch_features = (
            torch_model.forward_features(torch.from_numpy(arr)[None])["x_prenorm"][0]
            .cpu()
            .numpy()
        )
    del torch_model
    gc.collect()
    return torch_features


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


ALL_VARIANTS = sorted(CHECKPOINT_FILENAMES) + sorted(CONVNEXT_VARIANTS)

LOCAL_CHECKPOINT_FILENAMES = CHECKPOINT_FILENAMES | {
    name: spec["pth_filename"] for name, spec in CONVNEXT_VARIANTS.items()
}

_CONVNEXT_IMG_SIZE = 224


def huggingface_convnext_conversion_config(
    depths: list[int],
) -> tuple[dict[str, str], dict[str, list]]:
    """Map Meristax ``ConvNeXt`` parameters to the Transformers DINOv3 ConvNeXt."""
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


def _convnext_outputs(model, image: np.ndarray, key: jax.Array) -> dict:
    """The pooled output and normalized patch tokens the conversion is checked on."""
    pixels = jnp.asarray(image)
    features = model.features(pixels, inference=True, key=key)
    return {
        "pooler_output": model(pixels, inference=True, key=key),
        "patch_tokens": jax.vmap(model.norm)(rearrange(features, "c h w -> (h w) c")),
    }


def _convert_convnext_variant(
    name: str,
    *,
    args: argparse.Namespace,
    key: jax.Array,
    torch,
) -> None:
    spec = CONVNEXT_VARIANTS[name]
    print(f"Converting {name}...")
    model = getattr(mxvm, name)(pretrained=False, key=key)
    depths = [len(chunk.blocks) for chunk in model.blocks]

    if args.source_dir is None:
        try:
            import transformers
            from huggingface_hub import hf_hub_download
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "`transformers` and `huggingface_hub` are required for Hugging Face "
                "DINOv3 ConvNeXt conversion."
            ) from exc

        repo_id = spec["hf_repo"]
        revision = spec["hf_revision"]
        verify_upstream(
            Path(
                hf_hub_download(
                    repo_id=repo_id, filename="model.safetensors", revision=revision
                )
            ),
            spec["safetensors_sha256"],
        )
        model, torch_model = convert_torch_to_equinox(
            model,
            *huggingface_convnext_conversion_config(depths),
            strict=True,
            source="custom",
            torch_model=AutoModel.from_pretrained(repo_id, revision=revision),
            return_torch=True,
        )
        provenance = {
            "upstream_repo": repo_id,
            "upstream_revision": revision,
            "checkpoint": "model.safetensors",
            "checkpoint_sha256": spec["safetensors_sha256"],
            "transformers_version": transformers.__version__,
        }
    else:
        model, torch_model = convert_torch_to_equinox(
            model,
            *reference_convnext_conversion_config(depths),
            strict=True,
            torch_hub_cfg=_local_hub_config(args, name),
            return_torch=True,
        )
        provenance = {
            "upstream_repo": "facebookresearch/dinov3",
            "upstream_revision": args.upstream_revision,
            "checkpoint": args.checkpoint_paths[name].name,
        }
    torch_model.eval()

    validation = []
    for validation_seed in (args.seed, args.seed + 1):
        image = (
            np.random.default_rng(validation_seed)
            .standard_normal((3, _CONVNEXT_IMG_SIZE, _CONVNEXT_IMG_SIZE))
            .astype(np.float32)
        )
        probe = partial(_convnext_outputs, image=image, key=key)
        outputs = probe(model)
        with torch.no_grad():
            torch_image = torch.from_numpy(image)[None]
            if args.source_dir is None:
                torch_outputs = torch_model(torch_image)
                expected = {
                    "pooler_output": torch_outputs.pooler_output[0],
                    "patch_tokens": torch_outputs.last_hidden_state[0, 1:],
                }
            else:
                torch_outputs = torch_model.forward_features(torch_image)
                expected = {
                    "pooler_output": torch_outputs["x_norm_clstoken"][0],
                    "patch_tokens": torch_outputs["x_norm_patchtokens"][0],
                }
        validation.append(
            {
                "seed": validation_seed,
                "input_size": list(image.shape),
                **{
                    output: CONVNEXT_TOLERANCE.check(
                        outputs[output],
                        expected[output],
                        f"{name}:{output}(seed={validation_seed})",
                    )
                    for output in outputs
                },
            }
        )

    del torch_model
    gc.collect()
    save_converted(
        args.output_dir,
        name,
        model,
        variant_config(_CONVNEXT_REGISTRY, name),
        provenance=provenance
        | {
            "torch_version": torch.__version__,
            "validation": validation,
            "tolerance": asdict(CONVNEXT_TOLERANCE),
        },
        probe=probe,
        outputs=outputs,
    )


def _convert_vit_variant(
    name: str,
    *,
    args: argparse.Namespace,
    key: jax.Array,
    torch,
) -> None:
    print(f"Converting {name}...")
    cfg = variant_config(_VIT_REGISTRY, name)
    checkpoint = args.checkpoint_paths[name]
    size = cfg["img_size"]
    image = (
        np.random.default_rng(args.seed)
        .standard_normal((3, size, size))
        .astype(np.float32)
    )
    # The upstream model is run and freed before the Meristax one is filled,
    # so the two are never in memory together, which the 7B models need.
    expected = _torch_x_prenorm(
        torch=torch,
        torch_hub_cfg=_local_hub_config(args, name),
        cfg=cfg,
        name=name,
        arr=image,
    )
    state = torch.load(checkpoint, map_location="cpu", mmap=True)
    model, _ = fill_template(
        eqx.filter_eval_shape(getattr(mxvm, name), key=key),
        state,
        *vit_conversion_config("storage_tokens"),
        # Buffers rather than parameters: Meristax computes the RoPE periods,
        # which _assert_rope_freqs checks, and the upstream comparison covers
        # the fixed key-bias masks.
        accounted={
            "rope_embed.periods",
            *(entry for entry in state if entry.endswith(".attn.qkv.bias_mask")),
        },
    )
    del state
    _assert_rope_freqs(model, cfg, name)

    probe = partial(image_features, image=image, key=key)
    outputs = probe(model)
    errors = VIT_TOLERANCE.check(outputs, expected, name)
    save_converted(
        args.output_dir,
        name,
        model,
        cfg,
        provenance={
            "upstream_repo": "facebookresearch/dinov3",
            "upstream_revision": args.upstream_revision,
            "checkpoint": checkpoint.name,
            "torch_version": torch.__version__,
            "validation": errors,
            "tolerance": asdict(VIT_TOLERANCE),
        },
        probe=probe,
        outputs=outputs,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Convert DINOv3 checkpoints.")
    parser.add_argument("variants", nargs="*", choices=ALL_VARIANTS)
    parser.add_argument(
        "--source-dir",
        type=existing_directory,
        help=(
            "Pinned facebookresearch/dinov3 checkout used by torch.hub "
            "(required for ViT variants; optional for ConvNeXt variants, which "
            "default to pinned Hugging Face safetensors)."
        ),
    )
    add_checkpoint_arguments(parser, required=False)
    add_output_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--upstream-revision",
        help="Commit of the supplied DINOv3 source checkout (required with --source-dir).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print resolved work without importing Torch.",
    )
    args = parser.parse_args(argv)

    variants = args.variants or sorted(CHECKPOINT_FILENAMES)
    if args.source_dir is not None or any(v in CHECKPOINT_FILENAMES for v in variants):
        if args.source_dir is None:
            parser.error("--source-dir is required for ViT variants")
        if args.upstream_revision is None:
            parser.error("--upstream-revision is required with --source-dir")
        args.checkpoint_paths = resolve_checkpoints(
            parser, args, variants, LOCAL_CHECKPOINT_FILENAMES
        )
    elif args.checkpoint is not None or args.checkpoint_root is not None:
        parser.error("--checkpoint/--checkpoint-root requires --source-dir")
    else:
        args.checkpoint_paths = {}
    args.variants = pending_variants(parser, args, variants)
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
    for name in args.variants:
        convert = (
            _convert_convnext_variant
            if name in CONVNEXT_VARIANTS
            else _convert_vit_variant
        )
        convert(name, args=args, key=key, torch=torch)
        gc.collect()


if __name__ == "__main__":
    main()
