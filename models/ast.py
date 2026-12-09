import argparse
import importlib
import re
import sys
from pathlib import Path

if __name__ == "__main__":
    # Import siblings as ``models.*`` from the root, not ``models/`` itself,
    # where this file would shadow the standard library's ``ast``.
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from dataclasses import asdict

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from models._conversion import (
    Tolerance,
    add_output_arguments,
    pending_variants,
    resolved_path,
    save_converted,
    to_numpy,
    variant_config,
)

import meristax.audio.models as am
from meristax.conversion.utils import stringify_name

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "tests" / "data"
TOLERANCE = Tolerance(max_mean_absolute_error=5e-4)
AST_MODULE = importlib.import_module("meristax.audio.models.ast")

CHECKPOINTS = {
    "ast_base_patch16_audioset_10_10_0_4593": {
        "hf_id": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "revision": "f826b80d28226b62986cc218e5cec390b1096902",
        "factory": am.ast_base_patch16_audioset_10_10_0_4593,
        "reference": "ast_base_patch16_audioset_10_10_0_4593_reference.npz",
        "input_shape": (1024, 128),
    },
    "ast_base_patch16_speechcommands_v2_10_10_0_9812": {
        "hf_id": "MIT/ast-finetuned-speech-commands-v2",
        "revision": "315b0b847a3ca207e68b718503ad72066612eacd",
        "factory": am.ast_base_patch16_speechcommands_v2_10_10_0_9812,
        "reference": "ast_base_patch16_speechcommands_v2_10_10_0_9812_reference.npz",
        "input_shape": (128, 128),
    },
}


def _state_array(state, name):
    if name not in state:
        raise KeyError(f"{name!r} not found in Hugging Face AST state dict.")
    return to_numpy(state[name]).astype(np.float32, copy=False)


def _block_array(state, block_index: str, leaf: str):
    prefix = f"audio_spectrogram_transformer.layers.{block_index}"

    if leaf in ("attn.qkv.weight", "attn.qkv.bias"):
        suffix = "weight" if leaf.endswith("weight") else "bias"
        return np.concatenate(
            [
                _state_array(state, f"{prefix}.attention.q_proj.{suffix}"),
                _state_array(state, f"{prefix}.attention.k_proj.{suffix}"),
                _state_array(state, f"{prefix}.attention.v_proj.{suffix}"),
            ],
            axis=0,
        )

    leaf_map = {
        "prenorm.weight": "layernorm_before.weight",
        "prenorm.bias": "layernorm_before.bias",
        "norm.weight": "layernorm_after.weight",
        "norm.bias": "layernorm_after.bias",
        "attn.proj.weight": "attention.o_proj.weight",
        "attn.proj.bias": "attention.o_proj.bias",
        "mlp.fc1.weight": "mlp.fc1.weight",
        "mlp.fc1.bias": "mlp.fc1.bias",
        "mlp.fc2.weight": "mlp.fc2.weight",
        "mlp.fc2.bias": "mlp.fc2.bias",
    }
    return _state_array(state, f"{prefix}.{leaf_map[leaf]}")


def _array_for_path(state, path: str):
    if path == "patch_embed.proj.weight":
        return _state_array(
            state,
            "audio_spectrogram_transformer.embeddings.patch_embeddings.projection.weight",
        )
    if path == "patch_embed.proj.bias":
        return _state_array(
            state,
            "audio_spectrogram_transformer.embeddings.patch_embeddings.projection.bias",
        )[:, None, None]
    if path == "pos_embed":
        return _state_array(
            state,
            "audio_spectrogram_transformer.embeddings.position_embeddings",
        )[0]
    if path == "cls_token":
        return _state_array(
            state,
            "audio_spectrogram_transformer.embeddings.cls_token",
        )[0]
    if path == "dist_token":
        return _state_array(
            state,
            "audio_spectrogram_transformer.embeddings.distillation_token",
        )[0]
    if path in ("norm.weight", "norm.bias"):
        suffix = path.rsplit(".", 1)[1]
        return _state_array(state, f"audio_spectrogram_transformer.layernorm.{suffix}")
    if path in ("head_norm.weight", "head_norm.bias"):
        suffix = path.rsplit(".", 1)[1]
        return _state_array(state, f"classifier.layernorm.{suffix}")
    if path in ("head.weight", "head.bias"):
        suffix = path.rsplit(".", 1)[1]
        return _state_array(state, f"classifier.dense.{suffix}")

    match = re.fullmatch(r"blocks\.0\.blocks\.(\d+)\.(.+)", path)
    if match is not None:
        return _block_array(state, match.group(1), match.group(2))

    raise KeyError(f"No AST conversion rule for Meristax parameter {path!r}.")


def convert_hf_to_meristax(model, hf_model):
    state = hf_model.state_dict()
    dynamic, static = eqx.partition(model, eqx.is_array)
    flat, treedef = jax.tree_util.tree_flatten_with_path(dynamic)

    converted = []
    for path, leaf in flat:
        name = stringify_name(path)
        array = _array_for_path(state, name)
        if tuple(array.shape) != tuple(leaf.shape):
            raise ValueError(f"{name}: expected shape {leaf.shape}, got {array.shape}.")
        converted.append(jnp.asarray(array))

    converted_tree = jax.tree_util.tree_unflatten(treedef, converted)
    return eqx.nn.inference_mode(eqx.combine(converted_tree, static), value=True)


def generate_reference(hf_model, input_values, path: Path) -> dict[str, np.ndarray]:
    """Save the upstream outputs of *input_values* to *path* and return them."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch_x = torch.from_numpy(input_values).unsqueeze(0)

    with torch.no_grad():
        features = hf_model.audio_spectrogram_transformer(
            input_values=torch_x
        ).last_hidden_state
        logits = hf_model(input_values=torch_x).logits

    reference = {
        "cls_token": to_numpy(features[0, 0]),
        "dist_token": to_numpy(features[0, 1]),
        "logits": to_numpy(logits[0]),
    }
    np.savez(path, input_values=input_values, **reference)
    print(f"Saved AST reference to {path}")
    return reference


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate AST references and convert AST checkpoints."
    )
    parser.add_argument("identifiers", nargs="*", choices=sorted(CHECKPOINTS))
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument(
        "--reference-dir",
        type=resolved_path,
        default=REFERENCE_DIR,
        help="Directory to write the reference arrays into.",
    )
    add_output_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--revision",
        help="Override the pinned Hugging Face revision (requires one identifier).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved work without importing Torch or Transformers.",
    )
    args = parser.parse_args(argv)
    args.identifiers = args.identifiers or sorted(CHECKPOINTS)
    if args.revision is not None and len(args.identifiers) != 1:
        parser.error("--revision requires exactly one identifier")
    if not args.references_only:
        args.identifiers = pending_variants(parser, args, args.identifiers)
    return args


def main(argv=None):
    args = parse_args(argv)
    for identifier in args.identifiers:
        info = CHECKPOINTS[identifier]
        revision = args.revision or info["revision"]
        print(
            f"{identifier}: model={info['hf_id']} revision={revision} "
            f"seed={args.seed} reference={args.reference_dir / info['reference']} "
            f"output={args.output_dir / identifier}"
        )
    if args.dry_run:
        return

    try:
        from transformers import ASTForAudioClassification
    except ImportError as exc:
        raise ImportError("`torch` and `transformers` are required") from exc

    key = jax.random.PRNGKey(args.seed)

    for identifier in args.identifiers:
        rng = np.random.default_rng(args.seed)
        info = CHECKPOINTS[identifier]
        revision = args.revision or info["revision"]
        print(f"Loading {info['hf_id']} at {revision}...")
        hf_model = ASTForAudioClassification.from_pretrained(
            info["hf_id"], revision=revision
        ).eval()
        input_values = rng.standard_normal(info["input_shape"]).astype(np.float32)
        expected = generate_reference(
            hf_model, input_values, args.reference_dir / info["reference"]
        )

        if args.references_only:
            continue

        print(f"Converting {identifier}...")
        model = info["factory"]()
        model = convert_hf_to_meristax(model, hf_model)

        jax_x = jnp.asarray(input_values)

        def probe(model, jax_x=jax_x):
            features = model.forward_features(jax_x, key=key, inference=True)
            return {
                "cls_token": features["x_norm_cls_token"],
                "dist_token": features["x_norm_dist_token"],
                "logits": model(jax_x, key=key, inference=True),
            }

        outputs = probe(model)
        errors = {
            name: TOLERANCE.check(actual, expected[name], f"{identifier}:{name}")
            for name, actual in outputs.items()
        }

        save_converted(
            args.output_dir,
            identifier,
            model,
            variant_config(AST_MODULE._AST_REGISTRY, identifier),
            provenance={
                "upstream_repo": info["hf_id"],
                "upstream_revision": revision,
                "validation": errors,
                "tolerance": asdict(TOLERANCE),
            },
            probe=probe,
            outputs=outputs,
        )


if __name__ == "__main__":
    main()
