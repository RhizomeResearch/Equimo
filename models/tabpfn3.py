import argparse
import hashlib
import importlib
import re
import sys
from pathlib import Path

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    if sys.path and Path(sys.path[0]).resolve() == script_dir:
        sys.path.pop(0)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import meristax.tabular.models as tm
from meristax.conversion.utils import stringify_name
from meristax.serialization import save_model
from meristax.tabular.layers import regression_borders

TABPFN_MODULE = importlib.import_module("meristax.tabular.models.tabpfn")
CHECKPOINT_DIR = Path(__file__).resolve().parent / "tabpfn3"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "tests" / "data"

CHECKPOINTS = {
    "tabpfn_v3_classifier_default": {
        "path": CHECKPOINT_DIR / "tabpfn-v3-classifier-v3_default.ckpt",
        "factory": tm.tabpfn_v3_classifier_default,
        "task_type": "classification",
    },
    "tabpfn_v3_classifier_binary": {
        "path": CHECKPOINT_DIR / "tabpfn-v3-classifier-v3_20260417_binary.ckpt",
        "factory": tm.tabpfn_v3_classifier_binary,
        "task_type": "classification",
    },
    "tabpfn_v3_classifier_multiclass": {
        "path": CHECKPOINT_DIR / "tabpfn-v3-classifier-v3_20260417_multiclass.ckpt",
        "factory": tm.tabpfn_v3_classifier_multiclass,
        "task_type": "classification",
    },
    "tabpfn_v3_classifier_ood": {
        "path": CHECKPOINT_DIR / "tabpfn-v3-classifier-v3_20260506_ood.ckpt",
        "factory": tm.tabpfn_v3_classifier_ood,
        "task_type": "classification",
    },
    "tabpfn_v3_regressor_default": {
        "path": CHECKPOINT_DIR / "tabpfn-v3-regressor-v3_default.ckpt",
        "factory": tm.tabpfn_v3_regressor_default,
        "task_type": "regression",
    },
    "tabpfn_v3_regressor_mediumdata": {
        "path": CHECKPOINT_DIR / "tabpfn-v3-regressor-v3_20260417_mediumdata.ckpt",
        "factory": tm.tabpfn_v3_regressor_mediumdata,
        "task_type": "regression",
    },
    "tabpfn_v3_regressor_ood": {
        "path": CHECKPOINT_DIR / "tabpfn-v3-regressor-v3_20260506_ood.ckpt",
        "factory": tm.tabpfn_v3_regressor_ood,
        "task_type": "regression",
    },
    "tabpfn_v3_regressor_timeseries": {
        "path": CHECKPOINT_DIR / "tabpfn-v3-regressor-v3_20260506_timeseries.ckpt",
        "factory": tm.tabpfn_v3_regressor_timeseries,
        "task_type": "regression",
    },
}

UPSTREAM_REVISION = "e923ba9be85784206c9e2f43b0035c84d5fd5747"
# Identifiers with a committed forward-pass reference, mapped to the SHA-256 of
# the checkpoint at UPSTREAM_REVISION that generated it.
REFERENCE_CHECKPOINT_SHA256 = {
    "tabpfn_v3_classifier_default": (
        "d0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988"
    ),
    "tabpfn_v3_regressor_default": (
        "311ce18d97e9533d8585eaadafe040fbdd8070533209ed8696641dadc97a7301"
    ),
}
# Meristax recomputes both from the config instead of storing them; the
# regression borders are checked against that recomputation during conversion.
IGNORED_TORCH_KEYS = {"regression_borders", "column_aggregator.rope.freqs"}
# Conversion MAE; classifiers are compared on the fixture's class logits only,
# since the other outputs are a constant floor that TabPFNClassifier slices away
# (tabpfn 10.3.0, classifier.py lines 2302-2305). On this fixture the default
# checkpoints give 1.9e-7 (classifier) and 1.5e-6 (regressor), and the RMSNorm
# eps mismatch these bounds catch gives 1.5e-4 and 2.3e-4. The other six
# checkpoints are not at UPSTREAM_REVISION and were not compared on this
# fixture: on an earlier one with three training classes, their all-logit MAE
# (at most 2e-8 over 160 logits, so at most 1.1e-6 over the class logits) and
# the regressors' 7e-6 (mediumdata) fit these bounds.
TOLERANCES = {"classification": 1e-5, "regression": 5e-5}
FIXTURE_CLASSES = 4


def _to_numpy(tensor):
    return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float32)


def _rename_common(name: str) -> str:
    return (
        name.replace(".q_proj.", ".q_projection.")
        .replace(".k_proj.", ".k_projection.")
        .replace(".v_proj.", ".v_projection.")
        .replace(".proj.", ".out_projection.")
        .replace(".softmax_scaling.", ".softmax_scaling_layer.")
        .replace(".base_mlp.fc1.", ".base_mlp.0.")
        .replace(".base_mlp.fc2.", ".base_mlp.2.")
        .replace(".query_mlp.fc1.", ".query_mlp.0.")
        .replace(".query_mlp.fc2.", ".query_mlp.2.")
        .replace(".mlp.fc1.", ".mlp.0.")
        .replace(".mlp.fc2.", ".mlp.2.")
    )


def _map_feature_encoder(name: str) -> str | None:
    match = re.fullmatch(
        r"feature_encoder\.blocks\.blocks\.(\d+)\.inducing_vectors",
        name,
    )
    if match is not None:
        return f"feature_distribution_embedder.layers.{match.group(1)}.inducing_vectors"

    match = re.fullmatch(
        r"feature_encoder\.blocks\.blocks\.(\d+)\.attn([12])\.(.+)",
        name,
    )
    if match is None:
        return None

    layer, block, rest = match.groups()
    torch_name = _rename_common(
        f"feature_distribution_embedder.layers.{layer}.cross_attn_block{block}.{rest}"
    )
    torch_name = (
        torch_name.replace(".norm_q.", ".layernorm_q.")
        .replace(".norm_kv.", ".layernorm_kv.")
        .replace(".norm_mlp.", ".layernorm2.")
    )
    return torch_name


def _map_column_aggregator(name: str, readout_index: int) -> str | None:
    if name == "column_aggregator.cls_tokens":
        return "column_aggregator.cls_tokens"
    if name == "column_aggregator.norm.weight":
        return "column_aggregator.out_ln.weight"

    match = re.fullmatch(r"column_aggregator\.blocks\.blocks\.(\d+)\.(.+)", name)
    if match is not None:
        block, rest = match.groups()
        torch_name = _rename_common(f"column_aggregator.blocks.{block}.{rest}")
    elif name.startswith("column_aggregator.readout_block."):
        rest = name.split("column_aggregator.readout_block.", 1)[1]
        torch_name = _rename_common(f"column_aggregator.blocks.{readout_index}.{rest}")
    else:
        return None

    torch_name = (
        torch_name.replace(".attn.", ".attention.")
        .replace(".norm_mlp.", ".layernorm_mlp.")
        .replace(".norm.", ".layernorm.")
    )
    return torch_name


def _map_icl_block(name: str) -> str | None:
    match = re.fullmatch(r"blocks\.0\.blocks\.(\d+)\.(.+)", name)
    if match is None:
        return None

    block, rest = match.groups()
    torch_name = _rename_common(f"icl_blocks.{block}.{rest}")
    torch_name = (
        torch_name.replace(".attn.", ".icl_attention.")
        .replace(".norm_mlp.", ".layernorm_mlp.")
        .replace(".norm.", ".layernorm.")
    )
    return torch_name


def _array_name_for_path(name: str, *, task_type: str, readout_index: int) -> str:
    if name == "column_label_embedding.embedding.weight":
        return "col_y_encoder.embedding.weight"
    if name == "context_label_embedding.embedding.weight":
        return "icl_y_encoder.embedding.weight"
    if name == "column_label_embedding.projection.weight":
        return "col_y_encoder.weight"
    if name == "column_label_embedding.projection.bias":
        return "col_y_encoder.bias"
    if name == "context_label_embedding.projection.weight":
        return "icl_y_encoder.weight"
    if name == "context_label_embedding.projection.bias":
        return "icl_y_encoder.bias"
    if name == "norm.weight":
        return "output_norm.weight"

    mapped = _map_feature_encoder(name)
    if mapped is not None:
        return mapped

    mapped = _map_column_aggregator(name, readout_index)
    if mapped is not None:
        return mapped

    mapped = _map_icl_block(name)
    if mapped is not None:
        return mapped

    if task_type == "classification" and name.startswith("head."):
        return _rename_common(name.replace("head.", "many_class_decoder.", 1))
    if task_type == "regression" and name.startswith("head.fc1."):
        return name.replace("head.fc1.", "output_projection.0.", 1)
    if task_type == "regression" and name.startswith("head.fc2."):
        return name.replace("head.fc2.", "output_projection.2.", 1)

    return name


def convert_torch_to_meristax(model, torch_model, *, task_type: str):
    state = torch_model.state_dict()
    dynamic, static = eqx.partition(model, eqx.is_array)
    flat, treedef = jax.tree_util.tree_flatten_with_path(dynamic)
    readout_index = model.depths[1] - 1

    converted, used = [], set()
    for path, leaf in flat:
        name = stringify_name(path)
        torch_name = _array_name_for_path(
            name,
            task_type=task_type,
            readout_index=readout_index,
        )
        if torch_name not in state:
            raise KeyError(f"No TabPFN conversion rule for {name!r} -> {torch_name!r}.")

        array = _to_numpy(state[torch_name])
        if tuple(array.shape) != tuple(leaf.shape):
            raise ValueError(
                f"{name}: expected shape {tuple(leaf.shape)}, got {array.shape} "
                f"from {torch_name}."
            )
        converted.append(jnp.asarray(array))
        used.add(torch_name)

    leftover = [
        key for key in state if key not in used and key not in IGNORED_TORCH_KEYS
    ]
    if leftover:
        raise KeyError(f"Unconverted Torch params: {leftover}")
    if task_type == "regression":
        stored = _to_numpy(state["regression_borders"])
        if not np.array_equal(
            stored, np.asarray(regression_borders(model.num_buckets))
        ):
            raise ValueError(
                "Checkpoint regression_borders differ from "
                "meristax.tabular.layers.regression_borders"
                f"({model.num_buckets}); Meristax cannot decode this checkpoint."
            )

    converted_tree = jax.tree_util.tree_unflatten(treedef, converted)
    return eqx.nn.inference_mode(eqx.combine(converted_tree, static), value=True)


def make_fixture(task_type: str, seed: int = 42):
    rng = np.random.default_rng(seed)
    rows, columns, n_train = 12, 5, 8
    x = rng.standard_normal((rows, columns)).astype(np.float32)
    if task_type == "classification":
        # Every class appears among the training labels: an absent class only
        # gets the decoder's constant probability floor, which tests nothing.
        y_train = rng.permutation(np.arange(n_train) % FIXTURE_CLASSES)
        y_test = rng.integers(0, FIXTURE_CLASSES, size=(rows - n_train,))
        y = np.concatenate([y_train, y_test]).astype(np.int32)
    else:
        y = rng.standard_normal((rows,)).astype(np.float32)
    return x, y, n_train


def torch_forward(torch_model, x, y, n_train: int, task_type: str):
    import torch

    torch_x = torch.from_numpy(x).unsqueeze(1)
    if task_type == "classification":
        torch_y = torch.from_numpy(y[:n_train].astype(np.float32)).unsqueeze(1)
    else:
        torch_y = torch.from_numpy(y[:n_train]).unsqueeze(1)

    with torch.no_grad():
        out = torch_model(torch_x, torch_y)
    return _to_numpy(out.squeeze(1))


def reference_path(output_dir: Path, identifier: str) -> Path:
    return output_dir / f"{identifier}_reference.npz"


def generate_reference(
    torch_model, path: Path, *, task_type: str, seed: int = 42
) -> None:
    x, y, n_train = make_fixture(task_type, seed)
    logits = torch_forward(torch_model, x, y, n_train, task_type)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, y=y, n_train=np.asarray(n_train), logits=logits)
    print(f"Saved TabPFN reference to {path}")


def compare(model, torch_model, *, task_type: str, seed: int = 42) -> float:
    key = jax.random.PRNGKey(seed)
    x, y, n_train = make_fixture(task_type, seed)
    torch_out = torch_forward(torch_model, x, y, n_train, task_type)
    jax_out = model(
        jnp.asarray(x),
        jnp.asarray(y),
        n_train,
        key=key,
        inference=True,
    )
    error = np.abs(np.asarray(jax_out) - torch_out)
    if task_type == "classification":
        error = error[:, :FIXTURE_CLASSES]
    return float(np.mean(error))


def _model_config(identifier: str) -> dict:
    base_cfg, variant_cfg = TABPFN_MODULE._TABPFN_REGISTRY[identifier]
    return base_cfg | variant_cfg


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate TabPFN references and convert TabPFN checkpoints."
    )
    parser.add_argument("identifiers", nargs="*", choices=sorted(CHECKPOINTS))
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("~/.cache/meristax/tabpfn").expanduser(),
    )
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument("--checkpoint-root", type=Path)
    checkpoints.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint path when processing exactly one identifier.",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--upstream-revision", default=UPSTREAM_REVISION)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved work without importing TabPFN.",
    )
    args = parser.parse_args(argv)

    args.identifiers = args.identifiers or sorted(CHECKPOINTS)
    if args.checkpoint is not None and len(args.identifiers) != 1:
        parser.error("--checkpoint requires exactly one identifier")
    if args.checkpoint is not None:
        paths = {args.identifiers[0]: args.checkpoint.expanduser().resolve()}
    elif args.checkpoint_root is not None:
        root = args.checkpoint_root.expanduser().resolve()
        paths = {
            identifier: root / CHECKPOINTS[identifier]["path"].name
            for identifier in args.identifiers
        }
    else:
        paths = {
            identifier: CHECKPOINTS[identifier]["path"].resolve()
            for identifier in args.identifiers
        }
    args.checkpoint_paths = paths
    args.output_dir = args.output_dir.expanduser().resolve()
    args.save_dir = args.save_dir.expanduser().resolve()
    return args


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None):
    args = parse_args(argv)
    for identifier in args.identifiers:
        print(
            f"{identifier}: checkpoint={args.checkpoint_paths[identifier]} "
            f"upstream_revision={args.upstream_revision} seed={args.seed} "
            f"output={reference_path(args.output_dir, identifier)}"
        )
    if args.dry_run:
        return

    try:
        from tabpfn.model_loading import load_model as load_tabpfn_model
    except ImportError as exc:
        raise ImportError("`torch` and `tabpfn` are required") from exc

    for identifier in args.identifiers:
        info = CHECKPOINTS[identifier]
        checkpoint = args.checkpoint_paths[identifier]
        print(f"Loading {checkpoint}...")
        expected_sha256 = REFERENCE_CHECKPOINT_SHA256.get(identifier)
        if expected_sha256 is not None:
            actual_sha256 = _sha256(checkpoint)
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"{checkpoint} SHA-256 is {actual_sha256}, expected "
                    f"{expected_sha256}"
                )
        torch_model, _, _, _ = load_tabpfn_model(path=checkpoint)
        torch_model.eval()

        if expected_sha256 is not None:
            generate_reference(
                torch_model,
                reference_path(args.output_dir, identifier),
                task_type=info["task_type"],
                seed=args.seed,
            )
        if args.references_only:
            continue

        print(f"Converting {identifier}...")
        model = info["factory"]()
        model = convert_torch_to_meristax(
            model,
            torch_model,
            task_type=info["task_type"],
        )

        error = compare(model, torch_model, task_type=info["task_type"], seed=args.seed)
        tolerance = TOLERANCES[info["task_type"]]
        assert error < tolerance, f"{identifier} conversion MAE: {error:.2e}"
        print(f"{identifier} conversion MAE: {error:.2e}")

        save_model(
            args.save_dir / identifier,
            model,
            _model_config(identifier),
            torch_hub_cfg={
                "checkpoint": str(checkpoint),
                "upstream_revision": args.upstream_revision,
            },
            compression=True,
        )


if __name__ == "__main__":
    main()
