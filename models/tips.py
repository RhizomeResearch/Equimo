"""Convert the TIPS vision checkpoints."""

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
    add_checkpoint_arguments,
    add_output_arguments,
    existing_directory,
    image_features,
    pending_variants,
    resolve_checkpoints,
    save_converted,
    variant_config,
    vit_conversion_config,
)

import meristax.vision.models as mxvm
from meristax.conversion.utils import convert_torch_to_equinox
from meristax.vision.models.vit import _VIT_REGISTRY

CHECKPOINT_FILENAMES = {
    "tips_vits14_hr": "tips_oss_s14_highres_distilled_vision.npz",
    "tips_vitb14_hr": "tips_oss_b14_highres_distilled_vision.npz",
    "tips_vitl14_hr": "tips_oss_l14_highres_distilled_vision.npz",
    "tips_vitso400m14_hr": "tips_oss_so400m14_highres_largetext_distilled_vision.npz",
    "tips_vitg14_lr": "tips_oss_g14_lowres_vision.npz",
    "tips_vitg14_hr": "tips_oss_g14_highres_vision.npz",
}

IMAGE_FACTORIES = {
    "tips_vits14_hr": "vit_small",
    "tips_vitb14_hr": "vit_base",
    "tips_vitl14_hr": "vit_large",
    "tips_vitso400m14_hr": "vit_so400m",
    "tips_vitg14_lr": "vit_giant2",
    "tips_vitg14_hr": "vit_giant2",
}
TOLERANCE = Tolerance(max_mean_absolute_error=1e-5)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert TIPS vision checkpoints to Meristax."
    )
    parser.add_argument("variants", nargs="*", choices=sorted(CHECKPOINT_FILENAMES))
    parser.add_argument(
        "--source-dir",
        type=existing_directory,
        required=True,
        help="Directory containing the upstream `tips` Python package.",
    )
    add_checkpoint_arguments(parser, required=True)
    add_output_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--upstream-revision",
        help="Commit of the supplied TIPS source checkout for provenance.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the resolved conversion work.",
    )
    args = parser.parse_args()
    variants = args.variants or sorted(CHECKPOINT_FILENAMES)
    args.checkpoint_paths = resolve_checkpoints(
        parser, args, variants, CHECKPOINT_FILENAMES
    )
    args.variants = pending_variants(parser, args, variants)
    return args


def main():
    args = parse_args()
    for variant in args.variants:
        print(
            f"{variant}: source={args.source_dir} "
            f"checkpoint={args.checkpoint_paths[variant]} "
            f"upstream_revision={args.upstream_revision} seed={args.seed} "
            f"output={args.output_dir / variant}"
        )
    if args.dry_run:
        return

    try:
        import torch

        sys.path.insert(0, str(args.source_dir))
        from tips.pytorch import image_encoder
    except ImportError as exc:
        raise ImportError(
            "`torch` and the upstream `tips` package are required"
        ) from exc

    key = jax.random.PRNGKey(args.seed)
    rng = np.random.default_rng(args.seed)
    for name in args.variants:
        print(f"Converting {name}...")
        cfg = variant_config(_VIT_REGISTRY, name)
        weights_image = np.load(args.checkpoint_paths[name], allow_pickle=False)
        model_image = getattr(image_encoder, IMAGE_FACTORIES[name])(
            img_size=cfg["img_size"],
            patch_size=14,
            ffn_layer="swiglu" if "vitg" in name else "mlp",
            block_chunks=0,
            init_values=1.0,
            interpolate_antialias=True,
            interpolate_offset=0.0,
        )
        model_image.load_state_dict(
            {k: torch.from_numpy(v) for k, v in weights_image.items()}
        )

        tips, torch_model = convert_torch_to_equinox(
            getattr(mxvm, name)(key=key),
            *vit_conversion_config(),
            strict=True,
            source="custom",
            torch_model=model_image,
            return_torch=True,
        )

        image = rng.standard_normal((3, cfg["img_size"], cfg["img_size"])).astype(
            np.float32
        )
        with torch.no_grad():
            expected = torch_model.forward_features(torch.from_numpy(image)[None])
        del torch_model

        probe = partial(image_features, image=image, key=key)
        outputs = probe(tips)
        errors = TOLERANCE.check(outputs, expected["x_prenorm"][0], name)

        save_converted(
            args.output_dir,
            name,
            tips,
            cfg,
            provenance={
                "upstream_repo": "google-deepmind/tips",
                "upstream_revision": args.upstream_revision,
                "checkpoint": CHECKPOINT_FILENAMES[name],
                "torch_version": torch.__version__,
                "validation": errors,
                "tolerance": asdict(TOLERANCE),
            },
            probe=probe,
            outputs=outputs,
        )


if __name__ == "__main__":
    main()
