"""Convert the SigLIP 2 giant-opt checkpoint published for timm."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np
from models._conversion import (
    Tolerance,
    add_output_arguments,
    existing_file,
    pending_variants,
    save_converted,
    variant_config,
    vit_conversion_config,
)

import meristax.vision.models as mxvm
from meristax.conversion.utils import convert_torch_to_equinox
from meristax.vision.models.vit import _VIT_REGISTRY

VARIANT = "siglip2_vitgiantopt16_384"
TIMM_MODEL = "vit_giantopt_patch16_siglip_gap_384.v2_webli"
TOLERANCE = Tolerance(max_mean_absolute_error=1e-5)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", nargs="?", default=VARIANT, choices=[VARIANT])
    parser.add_argument("--checkpoint", type=existing_file, required=True)
    add_output_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--upstream-revision",
        required=True,
        help="Revision of the timm checkpoint repository.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print resolved work without importing Torch/timm.",
    )
    args = parser.parse_args(argv)
    args.variants = pending_variants(parser, args, [args.variant])
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.variants:
        return
    print(
        f"{args.variant}: model={TIMM_MODEL} "
        f"upstream_revision={args.upstream_revision} "
        f"checkpoint={args.checkpoint} seed={args.seed} "
        f"output={args.output_dir / args.variant}"
    )
    if args.dry_run:
        return

    try:
        import torch
        from timm import create_model
    except ImportError as exc:
        raise ImportError("`torch` and `timm` are required") from exc

    key = jax.random.PRNGKey(args.seed)
    model_config = variant_config(_VIT_REGISTRY, args.variant)
    print(f"Converting {args.variant}...")
    model, torch_model = convert_torch_to_equinox(
        getattr(mxvm, args.variant)(key=key),
        *vit_conversion_config(),
        strict=True,
        source="custom",
        torch_model=create_model(
            TIMM_MODEL, pretrained=False, checkpoint_path=str(args.checkpoint)
        ),
        return_torch=True,
    )

    size = model_config["img_size"]
    image = (
        np.random.default_rng(args.seed)
        .standard_normal((3, size, size))
        .astype(np.float32)
    )
    with torch.no_grad():
        expected = torch_model.forward_features(torch.from_numpy(image)[None])[0]
    del torch_model

    def features(model):
        return jax.vmap(model.norm)(model.features(jnp.asarray(image), inference=True))

    outputs = features(model)
    errors = TOLERANCE.check(outputs, expected, args.variant)

    save_converted(
        args.output_dir,
        args.variant,
        model,
        model_config,
        provenance={
            "upstream_repo": f"timm/{TIMM_MODEL}",
            "upstream_revision": args.upstream_revision,
            "checkpoint": args.checkpoint.name,
            "torch_version": torch.__version__,
            "validation": errors,
            "tolerance": asdict(TOLERANCE),
        },
        probe=features,
        outputs=outputs,
    )


if __name__ == "__main__":
    main()
