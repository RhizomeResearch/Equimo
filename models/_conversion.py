"""Steps every converter in ``models/`` shares.

A converter fills a Meristax model with upstream weights, checks its outputs
against the upstream model with a :class:`Tolerance`, and writes it with
:func:`save_converted` as ``<output-dir>/<variant>/``, the layout
``models/hub_publish.py --staging <output-dir>`` publishes from. Its command
line takes the shared options of :func:`add_output_arguments` and
:func:`add_checkpoint_arguments`.

Scripts import this module as ``models._conversion`` from the repository root
rather than from ``models/``, where ``models/ast.py`` would shadow the
standard library's ``ast``.
"""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from meristax import _hub
from meristax._io import require_sha256, sha256_file

if TYPE_CHECKING:
    import equinox as eqx
    import jax

ROOT = Path(__file__).resolve().parents[1]
# Ignored by Syncthing, so multi-GB checkpoints are not replicated, but not by
# git: delete converted checkpoints once they are published.
DEFAULT_OUTPUT_DIR = ROOT / "artifact-staging" / "converted"


@dataclass(frozen=True)
class Tolerance:
    """How far converted outputs may be from the upstream model's.

    The mean absolute error must stay below *max_mean_absolute_error*, and,
    when *atol* is set, every element within ``atol + rtol * |expected|``.
    At least one of the two bounds must be set.
    """

    max_mean_absolute_error: float | None = None
    atol: float | None = None
    rtol: float = 0.0

    def __post_init__(self) -> None:
        if self.max_mean_absolute_error is None and self.atol is None:
            raise ValueError(
                "A Tolerance needs max_mean_absolute_error, atol or both; "
                "without either it accepts any output."
            )
        if self.rtol < 0:
            raise ValueError(f"rtol must be non-negative, got {self.rtol}.")

    def check(self, actual: Any, expected: Any, label: str) -> dict[str, float]:
        """Return the errors of *actual*, raising if they exceed the tolerance.

        Both must be finite and have the same shape, so a Torch output's batch
        axis of one must be indexed away first.

        Raises:
            ValueError: If the shapes differ, an output is not finite, or an
                error exceeds the tolerance.
        """

        actual, expected = to_numpy(actual), to_numpy(expected)
        if actual.shape != expected.shape:
            raise ValueError(f"{label}: shape {actual.shape} != {expected.shape}.")
        if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            raise ValueError(f"{label}: non-finite outputs.")
        expected = expected.astype(np.float64)
        difference = np.abs(actual.astype(np.float64) - expected)
        errors = {
            "mean_absolute_error": float(difference.mean()),
            "max_absolute_error": float(difference.max()),
        }
        print(f"{label}: {errors}", flush=True)
        if (
            self.max_mean_absolute_error is not None
            and errors["mean_absolute_error"] >= self.max_mean_absolute_error
        ) or (
            self.atol is not None
            and (difference > self.atol + self.rtol * np.abs(expected)).any()
        ):
            raise ValueError(f"{label}: conversion error {errors} exceeds {self}.")
        return errors


def to_numpy(value: Any) -> np.ndarray:
    """*value*, a JAX array or a Torch tensor, as a NumPy array."""

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def resolved_path(value: str) -> Path:
    """An ``argparse`` type: *value* as an absolute path."""

    return Path(value).expanduser().resolve()


def existing_file(value: str) -> Path:
    """An ``argparse`` type: *value* as the absolute path of an existing file."""

    path = resolved_path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file does not exist: {path}")
    return path


def existing_directory(value: str) -> Path:
    """An ``argparse`` type: *value* as the absolute path of an existing directory."""

    path = resolved_path(value)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"directory does not exist: {path}")
    return path


def add_output_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--output-dir`` and ``--skip-existing``; see :func:`pending_variants`."""

    parser.add_argument(
        "--output-dir",
        type=resolved_path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Directory receiving one checkpoint directory per variant "
            f"(default: {DEFAULT_OUTPUT_DIR.relative_to(ROOT)}, which git does "
            "not ignore: delete checkpoints once published)."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip variants already converted into --output-dir instead of failing.",
    )


def pending_variants(
    parser: argparse.ArgumentParser, args: argparse.Namespace, variants: Iterable[str]
) -> list[str]:
    """The *variants* not yet converted into ``args.output_dir``.

    A variant whose checkpoint directory exists is skipped under
    ``--skip-existing`` and otherwise fails the command, before any upstream
    download or conversion, so a re-run never repeats a long conversion only
    to find its output already there.
    """

    pending = []
    for variant in variants:
        path = args.output_dir / variant
        if not path.exists():
            pending.append(variant)
        elif args.skip_existing:
            print(f"{variant}: skipped, {path} exists")
        else:
            parser.error(
                f"{path} exists; delete it to convert {variant} again, or pass "
                "--skip-existing"
            )
    return pending


def add_checkpoint_arguments(
    parser: argparse.ArgumentParser, *, required: bool
) -> None:
    """Add ``--checkpoint-root`` and ``--checkpoint``; see :func:`resolve_checkpoints`."""

    checkpoints = parser.add_mutually_exclusive_group(required=required)
    checkpoints.add_argument(
        "--checkpoint-root",
        type=existing_directory,
        help="Directory holding the upstream checkpoints under their upstream names.",
    )
    checkpoints.add_argument(
        "--checkpoint",
        type=existing_file,
        help="The upstream checkpoint, when converting exactly one variant.",
    )


def resolve_checkpoints(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    variants: Sequence[str],
    filenames: Mapping[str, str],
) -> dict[str, Path]:
    """The upstream checkpoint of each of *variants*.

    That is ``--checkpoint`` for a single variant, and otherwise its upstream
    file name in *filenames* under ``--checkpoint-root``, which must exist.
    """

    if args.checkpoint is not None:
        if len(variants) != 1:
            parser.error(
                "--checkpoint requires exactly one variant; pass --checkpoint-root "
                "to convert several"
            )
        return {variants[0]: args.checkpoint}
    if args.checkpoint_root is None:
        parser.error("one of --checkpoint or --checkpoint-root is required")
    paths = {variant: args.checkpoint_root / filenames[variant] for variant in variants}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        parser.error(f"checkpoint does not exist: {', '.join(missing)}")
    return paths


def verify_upstream(path: Path, expected: str | None) -> str:
    """Return the SHA-256 of the upstream file *path*, checked when *expected*.

    Raises:
        ValueError: If *expected* is given and differs.
    """

    digest = sha256_file(path)
    if expected is not None:
        require_sha256(digest, expected, label=str(path))
    return digest


def variant_config(
    registry: Mapping[str, tuple[dict, dict]], variant: str, **overrides: Any
) -> dict[str, Any]:
    """The JSON ``model_config`` the factory of *variant* builds its model with.

    Dtype classes in the registry, such as ``jnp.float32``, become their
    names, which every constructor also accepts.

    Raises:
        TypeError: If the configuration holds a class that is not a dtype.
    """

    base, specific = registry[variant]
    return {
        name: _json(value, name)
        for name, value in (base | specific | overrides).items()
    }


def vit_conversion_config(
    register_tokens: str = "register_tokens",
) -> tuple[dict[str, str], dict[str, list], dict[str, int]]:
    """Map Meristax ``VisionTransformer`` parameters to DINO and timm ViT ones.

    Args:
        register_tokens: The upstream name of the register tokens.

    Returns:
        The ``replace_cfg``, ``expand_cfg`` and ``squeeze_cfg`` of
        :func:`meristax.conversion.utils.convert_torch_to_equinox` and
        :func:`fill_template`.
    """

    return (
        {
            "reg_tokens": register_tokens,
            "global_pos_embed.weight": "pos_embed",
            "blocks.0.blocks": "blocks",
            ".prenorm.": ".norm1.",
            ".norm.": ".norm2.",
        },
        {"patch_embed.proj.bias": ["after", 2]},
        {"pos_embed": 0, "cls_token": 0, register_tokens: 0},
    )


def reference_convnext_conversion_config(
    depths: Sequence[int],
) -> tuple[dict[str, str], dict[str, list]]:
    """Map Meristax ``ConvNeXt`` parameters to the layout of Meta's repositories.

    DINOv3 and EUPE publish their ConvNeXt checkpoints in this layout.

    Returns:
        The ``replace_cfg`` and ``expand_cfg`` of
        :func:`meristax.conversion.utils.convert_torch_to_equinox`.
    """

    replace_cfg = {
        "blocks.0.downsample.conv": "downsample_layers.0.0",
        "blocks.0.downsample.norm": "downsample_layers.0.1",
        **{
            f"blocks.{stage}.downsample.{layer}": f"downsample_layers.{stage}.{index}"
            for stage in (1, 2, 3)
            for index, layer in enumerate(("norm", "conv"))
        },
        ".blocks.": ".",
        "blocks.": "stages.",
        "ls.gamma": "gamma",
    }
    expand_cfg: dict[str, list] = {
        "downsample_layers.0.0.bias": ["after", 2],
        **{f"downsample_layers.{stage}.1.bias": ["after", 2] for stage in (1, 2, 3)},
    }
    for stage, depth in enumerate(depths):
        for block in range(depth):
            for suffix in (
                "dwconv.bias",
                "pwconv1.weight",
                "pwconv1.bias",
                "pwconv2.weight",
                "pwconv2.bias",
            ):
                expand_cfg[f"stages.{stage}.{block}.{suffix}"] = ["after", 2]
    return replace_cfg, expand_cfg


def image_features(model: Any, image: np.ndarray, key: jax.Array) -> jax.Array:
    """*model*'s features of *image*: the probe of most vision conversions."""

    import jax.numpy as jnp

    return model.features(jnp.asarray(image), inference=True, key=key)


def fill_template[M](
    template: M,
    state: Mapping[str, Any],
    replace_cfg: dict[str, str],
    expand_cfg: Mapping[str, list],
    squeeze_cfg: Mapping[str, int],
    *,
    accounted: Collection[str] = (),
) -> tuple[M, dict[str, str]]:
    """Fill the abstract model *template* with the tensors of *state*.

    Each leaf of an ``eqx.filter_eval_shape`` template is converted when it is
    reached, so with a memory-mapped *state* only the filled model is ever
    allocated, never a random initialization or a second copy.

    Args:
        template: The abstract model.
        state: Torch tensors or arrays by upstream name.
        replace_cfg: Substitutions turning a leaf's path into an upstream name.
        expand_cfg: Upstream names whose tensor gains trailing or leading axes.
        squeeze_cfg: Upstream names whose tensor loses an axis.
        accounted: Upstream names the caller checks or drops itself.

    Returns:
        The model, and the leaf path each used upstream name filled.

    Raises:
        ValueError: If a leaf has no tensor or another shape, a tensor fills
            two leaves, or a tensor is neither used nor *accounted*.
    """

    import jax
    import jax.numpy as jnp

    from meristax.conversion.utils import expand_torch_tensor, torch_parameter_name

    filled: dict[str, str] = {}

    def fill(path: Any, leaf: Any) -> Any:
        if not isinstance(leaf, jax.ShapeDtypeStruct):
            return leaf
        destination = jax.tree_util.keystr(path)
        name = torch_parameter_name(path, replace_cfg)
        if name in filled or name in accounted:
            raise ValueError(f"Upstream tensor {name!r} also fills {destination}.")
        if name not in state:
            raise ValueError(f"No upstream tensor {name!r} for {destination}.")
        array = to_numpy(state[name])
        if name in expand_cfg:
            array = expand_torch_tensor(array, *expand_cfg[name])
        if name in squeeze_cfg:
            array = np.squeeze(array, axis=squeeze_cfg[name])
        if array.shape != leaf.shape:
            raise ValueError(
                f"Upstream tensor {name!r} has shape {array.shape}, but "
                f"{destination} has {leaf.shape}."
            )
        filled[name] = destination
        return jnp.asarray(array, dtype=leaf.dtype)

    model = jax.tree_util.tree_map_with_path(fill, template)
    unused = set(state) - filled.keys() - set(accounted)
    if unused:
        raise ValueError(f"Upstream tensors fill no parameter: {sorted(unused)}")
    return model, filled


def save_converted(
    output_dir: Path,
    variant: str,
    model: eqx.Module,
    model_config: dict[str, Any],
    *,
    provenance: dict[str, Any],
    probe: Callable[[eqx.Module], Any],
    outputs: Any,
    companion_files: Mapping[str, Path] | None = None,
) -> Path:
    """Write *model* as the checkpoint directory ``output_dir / variant``.

    The checkpoint is staged beside its destination and moved into place only
    once :func:`meristax.from_pretrained` rebuilds it from ``config.json`` into
    a model whose *probe* outputs equal *outputs* exactly, so an existing
    directory is always a complete, verified conversion. This catches a
    *model_config* that does not describe *model*, even when it differs only
    in a setting such as an activation. A staging directory left by a killed
    run is replaced. Its ``input_spec`` lists the inputs ``meristax.catalog``
    describes for *variant*, if any.

    *model* is consumed: its arrays are deleted once written, so it is never
    in memory beside the rebuilt copy, which matters for models that fill most
    of it.

    Args:
        output_dir: The directory holding one checkpoint directory per variant.
        variant: The published variant the checkpoint holds.
        model: The converted model.
        model_config: JSON constructor arguments of *model*'s registered class.
        provenance: JSON record of the upstream weights and the validation.
        probe: Runs a model on a fixed input; its outputs must be arrays.
        outputs: ``probe(model)``, which the caller has already computed for
            its upstream check, so the converted model runs only once.
        companion_files: Files copied into the checkpoint by name, such as a
            tokenizer published with the weights.

    Returns:
        The checkpoint directory.

    Raises:
        FileExistsError: If the checkpoint directory already exists.
        ValueError: If the rebuilt model's outputs differ from *outputs*.
    """

    # Imported here so that dry runs, which never save, skip importing JAX.
    import jax

    from meristax.catalog import list_models
    from meristax.serialization import from_pretrained, inspect_checkpoint, save_model

    destination = output_dir / variant
    if destination.exists():
        raise FileExistsError(
            f"{destination} already exists; delete it to convert {variant} again."
        )
    # Copied to the host before the model's arrays, which they may still be
    # computed from, are deleted.
    expected, expected_tree = _host_outputs(outputs)
    staging = output_dir / f".{variant}.partial"
    if staging.exists():
        print(f"Removing {staging}, left by an interrupted conversion")
        shutil.rmtree(staging)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Model cards show the input contract of variants the catalog describes.
        inputs = next(
            (entry.inputs for entry in list_models() if entry.variant == variant), ()
        )
        save_model(
            staging,
            model,
            model_config,
            variant=variant,
            provenance=provenance,
            input_spec={"inputs": [item.to_dict() for item in inputs]}
            if inputs
            else None,
        )
        for leaf in jax.tree.leaves(model):
            if isinstance(leaf, jax.Array):
                leaf.delete()
        actual, actual_tree = _host_outputs(probe(from_pretrained(staging)))
        _require_identical_outputs(
            variant, actual, actual_tree, expected, expected_tree
        )
        for name, source in (companion_files or {}).items():
            shutil.copyfile(source, staging / name)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    info = inspect_checkpoint(destination)
    print(f"Saved {variant} to {destination} ({info.total_weight_bytes} bytes)")
    return destination


def checkpoint_files(path: Path) -> list[str]:
    """The names of the checkpoint files in directory *path*, sorted.

    Companion files, such as a tokenizer, are not checkpoint files.
    """

    return sorted(
        file.name
        for file in path.iterdir()
        if _hub.CHECKPOINT_FILE.fullmatch(file.name)
    )


def checkpoint_digests(path: Path) -> dict[str, str]:
    """The SHA-256 of each checkpoint file of the directory *path*.

    The mapping is what ``load_weights(expected_sha256=...)`` checks.
    """

    return {name: sha256_file(path / name) for name in checkpoint_files(path)}


def _host_outputs(outputs: Any) -> tuple[list[np.ndarray], Any]:
    import jax

    leaves, tree = jax.tree.flatten(outputs)
    return [to_numpy(leaf) for leaf in leaves], tree


def _require_identical_outputs(
    variant: str,
    actual: list[np.ndarray],
    actual_tree: Any,
    expected: list[np.ndarray],
    expected_tree: Any,
) -> None:
    """Require the rebuilt model's outputs to equal the converted model's exactly."""

    if actual_tree != expected_tree:
        raise ValueError(
            f"{variant}: the model rebuilt from config.json returns outputs "
            f"structured as {actual_tree}, not {expected_tree}; model_config "
            "does not describe the converted model."
        )
    for index, (a, e) in enumerate(zip(actual, expected, strict=True)):
        if (a.shape, a.dtype) != (e.shape, e.dtype) or not np.array_equal(
            a, e, equal_nan=True
        ):
            raise ValueError(
                f"{variant}: output {index} of the model rebuilt from "
                f"config.json is {_describe(a, e)}; model_config does not "
                "describe the converted model, or a setting that is not "
                "stored, such as an activation or a dtype, differs."
            )


def _describe(actual: np.ndarray, expected: np.ndarray) -> str:
    if (actual.shape, actual.dtype) != (expected.shape, expected.dtype):
        return (
            f"{actual.dtype}{list(actual.shape)}, not "
            f"{expected.dtype}{list(expected.shape)}"
        )
    difference = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return f"off by up to {np.nanmax(difference):.3g}"


def _json(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        return {name: _json(part, name) for name, part in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(part, key) for part in value]
    if isinstance(value, type):
        dtype = np.dtype(value)
        if dtype == np.object_:
            raise TypeError(
                f"model_config[{key!r}] is the class {value.__qualname__}, which "
                "is not a dtype; give the constructor a JSON value instead."
            )
        return dtype.name
    return value
