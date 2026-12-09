from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from dataclasses import asdict

from models._conversion import (
    Tolerance,
    add_output_arguments,
    existing_directory,
    existing_file,
    image_features,
    pending_variants,
    reference_convnext_conversion_config,
    save_converted,
    variant_config,
    vit_conversion_config,
)

VARIANTS: dict[str, dict[str, Any]] = {
    "eupe_vitt16": {"family": "vit"},
    "eupe_vits16": {"family": "vit"},
    "eupe_vitb16": {"family": "vit"},
    "eupe_convnext_tiny": {"family": "convnext", "depths": [3, 3, 9, 3]},
    "eupe_convnext_small": {"family": "convnext", "depths": [3, 3, 27, 3]},
    "eupe_convnext_base": {"family": "convnext", "depths": [3, 3, 27, 3]},
}
IMG_SIZE = 224
TOLERANCE = Tolerance(max_mean_absolute_error=5e-4)
DEFAULT_UPSTREAM_REVISION = "7319b8be9be7f38e6c8dff822695cd62f8e4cada"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert an EUPE checkpoint to Meristax."
    )
    parser.add_argument("variant", choices=sorted(VARIANTS))
    parser.add_argument(
        "--source-dir",
        type=existing_directory,
        required=True,
        help="Path to the upstream EUPE repository used by torch.hub.",
    )
    parser.add_argument("--checkpoint", type=existing_file, required=True)
    add_output_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--upstream-revision",
        default=DEFAULT_UPSTREAM_REVISION,
        help="Commit of the supplied EUPE source checkout for provenance.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Trace layer outputs to help locate numerical divergence.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the resolved conversion work.",
    )
    args = parser.parse_args()
    args.variants = pending_variants(parser, args, [args.variant])
    return args


def trace_model_divergence_vit(jax_model, pt_model, arr, key):
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import numpy as np
    import torch
    from einops import rearrange

    x_pt = torch.tensor(arr).unsqueeze(0).float()
    x_jax = jnp.array(arr)
    print(f"\n{'Module':<25} | {'Max Error':<15} | {'Mean Abs Error':<15}")
    print("-" * 62)

    x_pt, hw_tuple = pt_model.prepare_tokens_with_masks(x_pt)
    rope_sincos_pt = (
        pt_model.rope_embed(H=hw_tuple[0], W=hw_tuple[1])
        if getattr(pt_model, "rope_embed", None) is not None
        else None
    )

    key_pos, *_ = jr.split(key, len(jax_model.blocks) + 1)
    x_jax_tokens = jax_model.patch_embed(x_jax)
    if jax_model.local_pos_embed is not None:
        if jax_model.dynamic_img_size:
            _, height, width = x_jax_tokens.shape
        else:
            height = width = jax_model.embed_size
    else:
        height = width = None

    if jax_model.global_pos_embed is not None:
        x_jax_tokens = jax_model.global_pos_embed(
            x_jax_tokens,
            cls_token=jax_model.cls_token,
            reg_tokens=jax_model.reg_tokens,
            dynamic_img_size=jax_model.dynamic_img_size,
        )
    else:
        prefix = [
            token
            for token in (jax_model.cls_token, jax_model.reg_tokens)
            if token is not None
        ]
        if jax_model.dynamic_img_size:
            x_jax_tokens = rearrange(x_jax_tokens, "c h w -> (h w) c")
        if prefix:
            x_jax_tokens = jnp.concatenate([*prefix, x_jax_tokens], axis=0)

    rotary_jax = None
    if jax_model.local_pos_embed is not None:
        rotary_jax = jax_model.local_pos_embed.get_factors(
            H=height, W=width, inference=True, key=key_pos
        )

    diff = np.abs(x_pt.detach().numpy().squeeze(0) - np.array(x_jax_tokens))
    print(f"{'Token Prep':<25} | {diff.max():<15.6f} | {diff.mean():<15.6f}")
    if diff.mean() > 1e-4:
        print("\n[!] Divergence isolated at Token Preparation.")
        return

    jax_blocks = [block for chunk in jax_model.blocks for block in chunk.blocks]
    for index, (pt_block, jax_block) in enumerate(zip(pt_model.blocks, jax_blocks)):
        x_pt = (
            pt_block(x_pt, rope_sincos_pt)
            if rope_sincos_pt is not None
            else pt_block(x_pt)
        )
        key, subkey = jax.random.split(key)
        x_jax_tokens = jax_block(
            x_jax_tokens,
            rotary=rotary_jax,
            inference=True,
            key=subkey,
        )
        diff = np.abs(x_pt.detach().numpy().squeeze(0) - np.array(x_jax_tokens))
        print(f"Block {index:<20} | {diff.max():<15.6f} | {diff.mean():<15.6f}")
        if diff.mean() > 1e-4:
            print(f"\n[!] Divergence isolated at Block {index}.")
            return

    print("\nNo divergence found during macro-tracing.")


def trace_model_divergence_convnext(jax_model, pt_model, arr, key):
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import numpy as np
    import torch

    x_pt = torch.tensor(arr).unsqueeze(0).float()
    x_jax = jnp.array(arr)
    print(f"\n{'Module':<25} | {'Max Error':<15} | {'Mean Abs Error':<15}")
    print("-" * 62)
    for stage_index in range(4):
        pt_down = pt_model.downsample_layers[stage_index]
        jax_down = jax_model.blocks[stage_index].downsample
        x_pt = pt_down(x_pt)
        x_jax = jax_down(x_jax, inference=True, key=jr.PRNGKey(42))
        diff = np.abs(x_pt.detach().numpy().squeeze(0) - np.array(x_jax))
        print(
            f"Stage {stage_index} Downsampler{' ':<6} | "
            f"{diff.max():<15.6f} | {diff.mean():<15.6f}"
        )
        if diff.mean() > 1e-4:
            print(f"\n[!] Divergence isolated at Stage {stage_index} Downsampler.")
            return

        pt_stage = pt_model.stages[stage_index]
        jax_blocks = jax_model.blocks[stage_index].blocks
        for block_index, (pt_block, jax_block) in enumerate(zip(pt_stage, jax_blocks)):
            x_pt = pt_block(x_pt)
            key, subkey = jax.random.split(key)
            x_jax = jax_block(x_jax, inference=True, key=subkey)
            diff = np.abs(x_pt.detach().numpy().squeeze(0) - np.array(x_jax))
            print(
                f"Stage {stage_index} Block {block_index:<10} | "
                f"{diff.max():<15.6f} | {diff.mean():<15.6f}"
            )
            if diff.mean() > 1e-4:
                print(
                    f"\n[!] Divergence isolated at Stage {stage_index}, "
                    f"Block {block_index}."
                )
                return

    print("\nNo divergence found during macro-tracing.")


def conversion_config(variant):
    info = VARIANTS[variant]
    if info["family"] == "vit":
        return vit_conversion_config("storage_tokens")
    return *reference_convnext_conversion_config(info["depths"]), {}


def convert(args):
    try:
        import jax
        import numpy as np
        import torch
    except ImportError as exc:
        raise ImportError("`torch`, JAX, and NumPy are required") from exc

    import meristax.vision.models as mxvm
    from meristax.conversion.utils import convert_torch_to_equinox
    from meristax.vision.models.convnext import _CONVNEXT_REGISTRY
    from meristax.vision.models.vit import _VIT_REGISTRY

    info = VARIANTS[args.variant]
    key = jax.random.PRNGKey(args.seed)
    print(f"Converting {args.variant}...")
    eupe = getattr(mxvm, args.variant)()
    torch_hub_cfg = {
        "repo_or_dir": str(args.source_dir),
        "model": args.variant,
        "source": "local",
        "pretrained": True,
        "weights": str(args.checkpoint),
    }
    eupe, torch_model = convert_torch_to_equinox(
        eupe,
        *conversion_config(args.variant),
        strict=True,
        torch_hub_cfg=torch_hub_cfg,
        return_torch=True,
    )

    arr = np.random.default_rng(args.seed).standard_normal((3, IMG_SIZE, IMG_SIZE))
    torch_arr = torch.tensor(arr).unsqueeze(0).float()
    if args.diagnose:
        diagnostic = (
            trace_model_divergence_vit
            if info["family"] == "vit"
            else trace_model_divergence_convnext
        )
        diagnostic(eupe, torch_model, arr, key)

    with torch.no_grad():
        torch_features = torch_model.forward_features(torch_arr)
    if isinstance(torch_features, dict):
        torch_features = torch_features["x_prenorm"]
    del torch_model

    probe = partial(image_features, image=arr, key=key)
    outputs = probe(eupe)
    errors = TOLERANCE.check(outputs, torch_features[0], args.variant)

    registry = _VIT_REGISTRY if info["family"] == "vit" else _CONVNEXT_REGISTRY
    save_converted(
        args.output_dir,
        args.variant,
        eupe,
        variant_config(registry, args.variant),
        provenance={
            "upstream_repo": "facebookresearch/EUPE",
            "upstream_revision": args.upstream_revision,
            "checkpoint": args.checkpoint.name,
            "torch_version": torch.__version__,
            "validation": errors,
            "tolerance": asdict(TOLERANCE),
        },
        probe=probe,
        outputs=outputs,
    )


def main():
    args = parse_args()
    if not args.variants:
        return
    print(
        f"{args.variant}: source={args.source_dir} "
        f"checkpoint={args.checkpoint} "
        f"upstream_revision={args.upstream_revision} seed={args.seed} "
        f"output={args.output_dir / args.variant}"
    )
    if not args.dry_run:
        convert(args)


if __name__ == "__main__":
    main()
