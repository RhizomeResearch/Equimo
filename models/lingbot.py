"""Convert pinned LingBot-Vision checkpoints to Meristax checkpoint directories.

The original PyTorch format is read only by this maintainer script. Native
inference uses the converted checkpoint and does not import PyTorch. Each
checkpoint's ``config.json`` records the conversion under ``provenance``.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where ``models/ast.py`` would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from models._conversion import (
    add_output_arguments,
    existing_directory,
    fill_template,
    pending_variants,
    save_converted,
    variant_config,
    verify_upstream,
    vit_conversion_config,
)

import meristax.vision.models as vision_models
from meristax.vision.models.vit import _VIT_REGISTRY

SOURCE_REVISION = "151e46321bae4399f8568829f190c7bdec216b49"
CONVERSION_VERSION = 1
VARIANTS = {
    "small": (
        "lingbot_vits16",
        "127cbcec380de0bcd55bdc1b1fad3819850a6514",
        "dca36562cb6b0b34504df6edc18fa282c5ef06fb375c3e91d5487247a1096f9d",
    ),
    "base": (
        "lingbot_vitb16",
        "f606f8c6c4002234ea68038f4d7c7cf57da96dfa",
        "783dfb59014c34e9f0013db60bf6f5cc3c6b0604eb9528fb5df65e80769c5825",
    ),
    "large": (
        "lingbot_vitl16",
        "5e0370623d4fa5db945d00bc47a8545eed407d6b",
        "5b5eb67ebbf990b747658ecf90f1cf2b93f5b0e8dfdfbceb060ae1fc364deb8f",
    ),
    "giant": (
        "lingbot_vitg16",
        "f87d0865a0ae06e640a09be153cb0ba2bda5156d",
        "ba9d0b3058b12166c491079b09a67aae6c9cd4cc46299717524c58ba6a4fe8bf",
    ),
}


def _load_source(path: Path, expected_digest: str) -> dict:
    verify_upstream(path, expected_digest)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Source checkpoint contains duplicate archive members.")
    try:
        import torch
    except ImportError as error:
        raise ImportError("Checkpoint conversion requires the torch extra.") from error

    wrapped = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(wrapped, dict) or set(wrapped) != {"model"}:
        raise ValueError("Expected one 'model' state dictionary in source checkpoint.")
    state = wrapped["model"]
    if not isinstance(state, dict) or not state:
        raise ValueError("Source checkpoint has no model tensor inventory.")
    if any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in state.items()
    ):
        raise ValueError("Source checkpoint contains a non-tensor model entry.")
    if any(value.dtype != torch.float32 for value in state.values()):
        raise ValueError("Source checkpoint holds a tensor that is not float32.")
    return state


def _check_bias_masks(
    state: dict, *, depth: int, width: int, qkv_bias: bool
) -> set[str]:
    accounted = set()
    for index in range(depth):
        name = f"blocks.{index}.attn.qkv.bias_mask"
        if not qkv_bias:
            if name in state:
                raise ValueError(f"Unexpected key-bias mask {name}.")
            continue
        if name not in state:
            raise ValueError(f"Missing key-bias mask {name}.")
        mask = np.asarray(state[name])
        expected = np.concatenate((np.ones(width), np.zeros(width), np.ones(width)))
        if mask.shape != expected.shape or not np.array_equal(mask, expected):
            raise ValueError(f"Invalid key-bias mask {name}.")
        accounted.add(name)
    return accounted


def convert(variant: str, source: Path, output_dir: Path) -> Path:
    identifier, checkpoint_revision, digest = VARIANTS[variant]
    state = _load_source(source, digest)
    model_config = variant_config(_VIT_REGISTRY, identifier)
    accounted = _check_bias_masks(
        state,
        depth=sum(model_config["depths"]),
        width=model_config["dim"],
        qkv_bias=model_config.get("qkv_bias", True),
    )
    accounted.add("rope_embed.periods")
    model, mapping = fill_template(
        eqx.filter_eval_shape(getattr(vision_models, identifier), pretrained=False),
        state,
        *vit_conversion_config("storage_tokens"),
        accounted=accounted,
    )
    if not all(jnp.isfinite(leaf).all() for leaf in jax.tree.leaves(model)):
        raise ValueError(f"{identifier}: the source checkpoint is not finite.")

    # Meristax computes the RoPE periods from the configuration; they must
    # reproduce the author's buffer exactly.
    if "rope_embed.periods" not in state:
        raise ValueError("Missing source tensor 'rope_embed.periods'.")
    periods = np.asarray(state["rope_embed.periods"])
    expected_periods = np.asarray(model.local_pos_embed.patch_rope.freqs)
    if periods.dtype != expected_periods.dtype or not np.array_equal(
        periods, expected_periods
    ):
        raise ValueError("Author RoPE periods differ from the configured periods.")

    size = model_config["img_size"]
    image = jnp.asarray(
        np.random.default_rng(0).standard_normal((3, size, size)), dtype=jnp.float32
    )

    def probe(model):
        return model.features(image, inference=True)

    return save_converted(
        output_dir,
        identifier,
        model,
        model_config,
        provenance={
            "conversion_version": CONVERSION_VERSION,
            "upstream_repo": f"robbyant/lingbot-vision-vit-{variant}",
            "upstream_revision": checkpoint_revision,
            "checkpoint": "model.pt",
            "checkpoint_sha256": digest,
            "source_repository": "robbyant/lingbot-vision",
            "source_code_revision": SOURCE_REVISION,
            "source_code_license": "Apache-2.0",
            "source_checkpoint_license": "Apache-2.0",
            "source_tensor_inventory": {
                name: {
                    "shape": list(state[name].shape),
                    "dtype": str(state[name].dtype),
                }
                for name in sorted(state)
            },
            "tensor_map": mapping,
            "validated_buffers": sorted(accounted),
        },
        probe=probe,
        outputs=probe(model),
    )


def _download(variant: str) -> Path:
    from huggingface_hub import hf_hub_download

    _, revision, _ = VARIANTS[variant]
    return Path(
        hf_hub_download(
            repo_id=f"robbyant/lingbot-vision-vit-{variant}",
            filename="model.pt",
            revision=revision,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--variant", choices=tuple(VARIANTS))
    group.add_argument("--all", action="store_true")
    parser.add_argument(
        "--checkpoint-dir",
        type=existing_directory,
        help="Directory holding <variant>.pt; downloaded at the pinned revision if omitted.",
    )
    add_output_arguments(parser)
    args = parser.parse_args()
    requested = tuple(VARIANTS) if args.all else (args.variant,)
    pending = pending_variants(parser, args, (VARIANTS[v][0] for v in requested))
    for variant in (v for v in requested if VARIANTS[v][0] in pending):
        source = (
            args.checkpoint_dir / f"{variant}.pt"
            if args.checkpoint_dir is not None
            else _download(variant)
        )
        print(f"{variant}: {convert(variant, source, args.output_dir)}")


if __name__ == "__main__":
    main()
