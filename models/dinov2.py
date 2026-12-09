"""Convert the DINOv2 checkpoints published through torch.hub."""

import argparse
import sys
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from dataclasses import asdict

import jax
import numpy as np
from models._conversion import (
    Tolerance,
    add_output_arguments,
    image_features,
    pending_variants,
    save_converted,
    variant_config,
    vit_conversion_config,
)

import meristax.vision.models as mxvm
from meristax.conversion.utils import convert_torch_to_equinox
from meristax.vision.models.vit import _VIT_REGISTRY

VARIANTS = sorted(name for name in _VIT_REGISTRY if name.startswith("dinov2_"))
TOLERANCE = Tolerance(max_mean_absolute_error=1e-5)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", choices=VARIANTS)
    add_output_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--upstream-revision",
        required=True,
        help="Commit or tag of facebookresearch/dinov2.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved conversion work without importing Torch.",
    )
    args = parser.parse_args(argv)
    args.variants = pending_variants(parser, args, args.variants or VARIANTS)
    return args


def main(argv=None):
    args = parse_args(argv)
    for variant in args.variants:
        print(
            f"{variant}: upstream_revision={args.upstream_revision} "
            f"seed={args.seed} output={args.output_dir / variant}"
        )
    if args.dry_run:
        return

    try:
        import torch
    except ImportError as exc:
        raise ImportError("`torch` not available") from exc

    key = jax.random.PRNGKey(args.seed)
    rng = np.random.default_rng(args.seed)
    upstream_repo = f"facebookresearch/dinov2:{args.upstream_revision}"
    for name in args.variants:
        print(f"Converting {name}...")
        model_config = variant_config(_VIT_REGISTRY, name)
        model, torch_model = convert_torch_to_equinox(
            getattr(mxvm, name)(key=key),
            *vit_conversion_config(),
            strict=True,
            torch_hub_cfg={"repo_or_dir": upstream_repo, "model": name},
            return_torch=True,
        )

        size = model_config["img_size"]
        image = rng.standard_normal((3, size, size)).astype(np.float32)
        with torch.no_grad():
            expected = torch_model.forward_features(torch.from_numpy(image)[None])
        del torch_model

        probe = partial(image_features, image=image, key=key)
        outputs = probe(model)
        errors = TOLERANCE.check(outputs, expected["x_prenorm"][0], name)
        save_converted(
            args.output_dir,
            name,
            model,
            model_config,
            provenance={
                "upstream_repo": "facebookresearch/dinov2",
                "upstream_revision": args.upstream_revision,
                "torch_version": torch.__version__,
                "validation": errors,
                "tolerance": asdict(TOLERANCE),
            },
            probe=probe,
            outputs=outputs,
        )


if __name__ == "__main__":
    main()
