"""Convert the TIPS text checkpoints.

Each converted checkpoint directory also holds the TIPS SentencePiece
tokenizer as ``sentencepiece.model``, which is published with it.
"""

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
import jax.numpy as jnp
import numpy as np
from models._conversion import (
    Tolerance,
    add_checkpoint_arguments,
    add_output_arguments,
    existing_directory,
    existing_file,
    pending_variants,
    resolve_checkpoints,
    save_converted,
    verify_upstream,
)

from meristax.conversion.utils import convert_torch_to_equinox
from meristax.language.models import TextTransformerEncoder

CHECKPOINT_FILENAMES = {
    "tips_vits14_hr_text": "tips_oss_s14_highres_distilled_text.npz",
    "tips_vitb14_hr_text": "tips_oss_b14_highres_distilled_text.npz",
    "tips_vitl14_hr_text": "tips_oss_l14_highres_distilled_text.npz",
    "tips_vitso400m14_hr_text": "tips_oss_so400m14_highres_largetext_distilled_text.npz",
    "tips_vitg14_hr_text": "tips_oss_g14_highres_text.npz",
    "tips_vitg14_lr_text": "tips_oss_g14_lowres_text.npz",
}
TOKENIZER_FILENAME = "sentencepiece.model"
TOKENIZER_SHA256 = "4c40e7723348d5d9a3d3c2bdcec5120d97fb29edfe1bf118b4494bce02fc7624"
TOLERANCE = Tolerance(max_mean_absolute_error=1e-5)

BASE_CONFIG = {"vocab_size": 32000, "scale_sqrt_depth": True, "act_layer": "relu"}
CONFIGS = {
    "tips_vits14_hr_text": {
        "dim": 384,
        "num_heads": 6,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.005497702397406101,
    },
    "tips_vitb14_hr_text": {
        "dim": 768,
        "num_heads": 12,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.00397537462413311,
    },
    "tips_vitl14_hr_text": {
        "dim": 1024,
        "num_heads": 16,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.004205586854368448,
    },
    "tips_vitso400m14_hr_text": {
        "dim": 1152,
        "num_heads": 16,
        "depth": 27,
        "mlp_ratio": 4304 / 1152,
        "temperature": 0.002699660835787654,
    },
    "tips_vitg14_hr_text": {
        "dim": 1536,
        "num_heads": 24,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.003517505945637822,
    },
    "tips_vitg14_lr_text": {
        "dim": 1536,
        "num_heads": 24,
        "depth": 12,
        "mlp_ratio": 4.0,
        "temperature": 0.003806645981967449,
    },
}


def upstream_text_config(cfg: dict) -> dict:
    """The configuration of the upstream ``TextEncoder`` with Meristax's *cfg*."""
    return {
        "hidden_size": cfg["dim"],
        "mlp_dim": round(cfg["dim"] * cfg["mlp_ratio"]),
        "num_heads": cfg["num_heads"],
        "num_layers": cfg["depth"],
    }


def embed(model, ids: np.ndarray, paddings: np.ndarray, key: jax.Array) -> jax.Array:
    """The embeddings the conversion is checked on."""
    return model(jnp.asarray(ids), jnp.asarray(paddings), key=key)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert TIPS text checkpoints to Meristax."
    )
    parser.add_argument("variants", nargs="*", choices=sorted(CONFIGS))
    parser.add_argument(
        "--source-dir",
        type=existing_directory,
        required=True,
        help="Directory containing the upstream `tips` Python package.",
    )
    add_checkpoint_arguments(parser, required=True)
    parser.add_argument(
        "--tokenizer",
        type=existing_file,
        required=True,
        help=f"The upstream TIPS {TOKENIZER_FILENAME}, copied into each checkpoint.",
    )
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
    variants = args.variants or sorted(CONFIGS)
    args.checkpoint_paths = resolve_checkpoints(
        parser, args, variants, CHECKPOINT_FILENAMES
    )
    try:
        verify_upstream(args.tokenizer, TOKENIZER_SHA256)
    except ValueError as error:
        parser.error(str(error))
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
        from tips import text_encoder
    except ImportError as exc:
        raise ImportError(
            "`torch` and the upstream `tips` package are required"
        ) from exc

    key = jax.random.PRNGKey(args.seed)
    rng = np.random.default_rng(args.seed)
    for name in args.variants:
        print(f"Converting {name}...")
        cfg = BASE_CONFIG | CONFIGS[name]
        weights_text = dict(np.load(args.checkpoint_paths[name], allow_pickle=False))
        temperature = float(weights_text.pop("temperature"))
        if cfg["temperature"] != temperature:
            raise ValueError(
                f"{name}: configured temperature {cfg['temperature']} differs from "
                f"the checkpoint's {temperature}."
            )
        model_text = text_encoder.TextEncoder(
            upstream_text_config(cfg), vocab_size=cfg["vocab_size"]
        )
        model_text.load_state_dict(
            {k: torch.from_numpy(v) for k, v in weights_text.items()}
        )

        tips_text, torch_model = convert_torch_to_equinox(
            TextTransformerEncoder(**cfg, key=key),
            replace_cfg={
                "blocks.": "resblocks.",
                ".prenorm.": ".ln_1.",
                ".norm.": ".ln_2.",
                ".qkv.weight": ".in_proj_weight",
                ".qkv.bias": ".in_proj_bias",
                ".attn.proj.": ".attn.out_proj.",
                ".mlp.fc1.": ".mlp.c_fc.",
                ".mlp.fc2.": ".mlp.c_proj.",
            },
            strict=True,
            source="custom",
            torch_model=model_text,
            return_torch=True,
        )

        ids = rng.integers(0, 100, size=64)
        paddings = np.zeros_like(ids)
        with torch.no_grad():
            expected = torch_model(
                torch.from_numpy(ids)[None], torch.from_numpy(paddings)[None]
            )[0]
        del torch_model

        probe = partial(embed, ids=ids, paddings=paddings, key=key)
        outputs = probe(tips_text)
        errors = TOLERANCE.check(outputs, expected, name)

        save_converted(
            args.output_dir,
            name,
            tips_text,
            cfg,
            provenance={
                "upstream_repo": "google-deepmind/tips",
                "upstream_revision": args.upstream_revision,
                "checkpoint": CHECKPOINT_FILENAMES[name],
                "tokenizer_sha256": TOKENIZER_SHA256,
                "torch_version": torch.__version__,
                "validation": errors,
                "tolerance": asdict(TOLERANCE),
            },
            probe=probe,
            outputs=outputs,
            companion_files={TOKENIZER_FILENAME: args.tokenizer},
        )


if __name__ == "__main__":
    main()
