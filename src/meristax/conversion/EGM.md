# meristax.conversion

## Overview

Utilities for porting PyTorch weights into Meristax's Equinox models. They walk the Equinox parameter tree, derive a
PyTorch-style dotted name for each array, apply caller-supplied renames and reshapes, copy matching PyTorch tensors, and
return the model in inference mode. The maintainer conversion scripts under the repository's `models/` directory build
on these helpers. The package `__init__.py` is empty.

The maintainer scripts (outside the package) share `models/_conversion.py`. Their command lines take
`add_output_arguments` (`--output-dir`, default `artifact-staging/converted`; `--skip-existing`, since
`pending_variants` fails a run before any work when `<output-dir>/<variant>` exists) and, for local upstream files,
`add_checkpoint_arguments` plus `resolve_checkpoints` (`--checkpoint` for one variant or `--checkpoint-root` with
upstream file names). `verify_upstream` checks a pinned upstream SHA-256. `Tolerance` (a mean-absolute-error limit, an
element-wise `atol`/`rtol`, or both) checks converted outputs against upstream ones. `variant_config` gives a registry
entry as JSON `model_config`. `vit_conversion_config` and `reference_convnext_conversion_config` give the ViT and Meta
ConvNeXt name maps. `fill_template` fills an `eqx.filter_eval_shape` template from a memory-mapped state one tensor at a
time and rejects unused tensors. `save_converted` stages `<output-dir>/.<variant>.partial` with the `input_spec`
`meristax.catalog` lists for the variant, rebuilds it with `meristax.from_pretrained`, requires its probe outputs to
equal the outputs the caller already computed, then moves it into place; it consumes the model. `models/hub_publish.py`
then publishes the staged directories.

`models/hub_publish.py` is the only writer of `src/meristax/_hub_manifest.json`. Repositories, families, licenses,
citations, collections and tokenizer files are data in `models/huggingface/repositories.toml` (`load_catalog` checks its
schema). A run takes `--staging` (one `save_model` directory per variant, one directory per dataset repository),
`--collections`, or both, and `--dry-run` hashes, checks and renders everything without a token or network. Without
`--dry-run`:

- the token comes only from the variable `--token-env` names (`MERISTAX_PUBLISH_HF_TOKEN`), never a saved login or
  `HF_TOKEN`, and `whoami` must show `--expected-user`, a token that is not read-only, the `write` or `admin` role in
  `--org` (unless it is the account's own namespace), and for a fine-grained token `repo.write` (and `collection.write`
  with `--collections`) scoped to `--org`, before any write;
- each repository gets a card rendered from `models/huggingface/README.md`, the family's license snapshot from
  `LICENSES/pretrained/` as `LICENSE`, and `NOTICE`, in one `create_commit` that deletes every other file but
  `.gitattributes` (HTTP API only, never `git`); a repository whose staged files match the manifest is skipped unless
  `--force`, while a dataset repository, which the manifest does not pin, is committed on every run;
- the commit SHA and file SHA-256s are written into the manifest atomically, with sorted keys, after each commit;
- HTTP `429` responses are retried with exponential back-off, at least as long as the Hub asks, up to 6 attempts, but a
  run stops at once when the Hub asks for more than 15 minutes (`MAX_RATE_LIMIT_WAIT_S`), such as the daily limit of 100
  collection creations;
- `--collections` adds the selected repositories that are staged or already pinned to their family's collection,
  creating it when missing; the Hub API cannot pin collections, so pinning them on the organization page is manual.

## Interface

- `convert_torch_to_equinox(jax_model, replace_cfg={}, expand_cfg={}, squeeze_cfg={}, torch_whitelist=[], jax_whitelist=[], strict=True, source="torchhub", torch_hub_cfg=None, torch_model=None, timm_cfg=None, return_torch=False)`
  \[utils.py:convert_torch_to_equinox\]: returns the converted model, or `(model, torch_model.eval())` when
  `return_torch=True`.
- `convert_params_from_torch(jax_model, replace_cfg, expand_cfg, squeeze_cfg, torch_whitelist, jax_whitelist, strict=True, source="torchhub", ...)`
  \[utils.py:convert_params_from_torch\]: returns the converted array PyTree (and the Torch model when
  `return_torch=True`).
- `stringify_name(path) -> str` \[utils.py:stringify_name\]: joins `GetAttrKey` names, `SequenceKey` indices, and
  `DictKey` keys with dots; any other path entry raises `TypeError`.
- `torch_parameter_name(path, replace_cfg) -> str` \[utils.py:torch_parameter_name\]: the PyTorch name a JAX parameter
  converts from.
- `expand_torch_tensor(tensor, pos, n)` \[utils.py:expand_torch_tensor\]: adds `n` singleton axes `"before"` or
  `"after"`; any other `pos` raises `ValueError`.

## Invariants

- `source` selects the Torch model: `"torchhub"` needs `torch_hub_cfg`, `"timm"` needs `timm_cfg`, `"custom"` needs
  `torch_model`; a missing argument raises `ValueError`. Any other `source` raises `ValueError`, even when a
  `torch_model` is given [utils.py:convert_params_from_torch].
- Parameter names come from `stringify_name`, then every whole `scale` or `kernel` path component becomes `weight`
  (`proj.scale_x` and `conv_kernel` are unchanged), then every `replace_cfg` substring replacement applies in order
  [utils.py:torch_parameter_name].
- Candidates come only from `torch_model.named_parameters()`; buffers such as BatchNorm running statistics are never
  matched, so JAX arrays that correspond to buffers count as missing [utils.py:convert_params_from_torch].
- `expand_cfg[name]` is `(pos, n)` passed to `expand_torch_tensor`; `squeeze_cfg[name]` is the `torch.squeeze` dim;
  expansion runs before squeezing, and after reshaping, a shape mismatch always raises `ValueError`
  [utils.py:convert_params_from_torch].
- With `strict=True`, a JAX parameter missing from PyTorch raises `AttributeError` unless it is in `jax_whitelist`, and
  a leftover PyTorch parameter raises `AttributeError` unless it is in `torch_whitelist`; non-strict or whitelisted
  missing parameters keep their original JAX values [utils.py:convert_params_from_torch].
- Converted arrays take the dtype of the JAX parameter they replace; tensors NumPy cannot represent directly are
  converted through `float()` first [utils.py:convert_params_from_torch].
- Only array leaves are converted; static structure is recombined unchanged and the result is put in
  `eqx.nn.inference_mode(..., value=True)` [utils.py:convert_torch_to_equinox].

## Side Effects

- Lazily imports `torch` and `timm` for every `source`, including `"custom"`, raising `ImportError` pointing to the
  `torch` extra when missing [utils.py:convert_params_from_torch].
- `source="torchhub"` calls `torch.hub.load` and `source="timm"` calls `timm.create_model`, which may download code and
  weights [utils.py:convert_params_from_torch].
- Logs every converted, missing, and unconverted parameter through `loguru` [utils.py:convert_params_from_torch].

## Verification

- Run: `devenv shell -- uv run pytest tests/conversion/test_utils.py tests/conversion/test_optional.py -q`
