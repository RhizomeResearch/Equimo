# Equimo Contributor Instructions

## Project Overview

Equimo is a Python 3.12+ research library implementing multimodal models in JAX and Equinox. Vision is the most complete
modality; language, audio, and tabular modules are also public. Treat numerical behavior, array shapes, public imports,
and checkpoint compatibility as part of the API.

## Repository Map

- `src/equimo/`: installable package, organized into `core`, `vision`, `language`, `audio`, `tabular`, `finetune`,
  `serialization`, and `conversion`. Each package directory has an `EGM.md` contract (interface, invariants, side
  effects, verification command) citing `[file.py:symbol]`; update the nearest one when public behavior changes.
  `[tool.uv.build-backend] wheel-exclude` keeps them out of the wheel (checked by building with and without it).
- `tests/`: pytest suite. `tests/finetune/` covers the fine-tuning subsystem; `tests/data/` contains numerical reference
  artifacts.
- `models/`: maintainer conversion and reference-generation scripts, not the installed model package.
- `examples/`: runnable usage and fine-tuning examples.
- `docs/` and `README.md`: user-facing documentation.
- `.gitlab-ci.yml`: authoritative CI commands and supported CI environment.

## Environment and Commands

Use `uv` from the repository root. CI uses Python 3.12.

```bash
uv sync --group dev
```

Lockfile output depends on the uv version: a newer global uv rewrites the lock `revision`, and CI's pinned uv re-adds
platform markers. After changing `pyproject.toml` (including version bumps), relock with the devenv-provided uv
(`.devenv/profile/bin/uv lock`, run in practice) and use it for `uv run` so the lock diff stays limited to the change.

The lock keeps JAX at 0.11.2: jax2onnx 0.17.1 fails on JAX 0.12 (`jax._src.core.ClosedJaxpr` was removed), so upgrade
JAX in the lock only together with a jax2onnx release that supports it (0.18.0 does), and run
`tests/test_onnx_export.py`. With JAX 0.11 or newer, jax2onnx's `flax.nnx` import fails on flax 0.12.6 and works on
0.12.10 (observed in practice).

Equimo code does not work around jax2onnx bugs; they are fixed upstream. jax2onnx 0.17.1 and 0.18.0 fail to export the
`posemb.py` tables (`RoPE`, Swin), `mlla`, batched `partialformer` and `sam3`; 0.19.0 includes enpasos/jax2onnx#291,
which fixes them, so the `dev` group requires it, and `tests/test_onnx_export.py` passes with it on JAX 0.11.2 (run in
practice).

Anything that imports JAX must run inside the devenv shell, for example `devenv shell -- uv run pytest ...` (run in
practice): outside it, even the devenv-provided uv fails to import jaxlib because `libstdc++.so.6` is not on the library
path. Where `devenv shell` cannot start (for example a sandbox with a read-only `/run/user`), use the venv devenv
manages, `.devenv/state/venv/bin/python -m pytest ...`, with `LD_LIBRARY_PATH` taken from `.devenv/shell-env.sh` (run in
practice); `.venv` is not the devenv-managed environment.

The lock installs CPU-only jaxlib, so GPU-only tests skip by default. To run them on a CUDA machine without changing the
lock, overlay the CUDA wheels and expose the NixOS driver (run in practice on an RTX 4080; about 3 GB of wheels):
`devenv shell -- bash -c 'export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH; uv run --with "jax[cuda12]==0.11.2" pytest ...'`.

Run a focused test while iterating:

```bash
uv run pytest tests/path/to/test_file.py -q
uv run pytest tests/path/to/test_file.py::test_name -q
```

Before declaring a code change complete, run the relevant focused tests and the full CI-equivalent checks:

```bash
uv run ruff check src tests examples models
uv run ruff format --check src tests examples models
uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests
uv run ty check src
uv run pytest
```

Apply Python formatting with `uv run ruff format <changed paths>` and Markdown formatting with
`uv run mdformat --wrap 120 <changed paths>`. Do not broaden a change merely to fix unrelated pre-existing failures. If
a full check cannot be run, report exactly what was and was not verified.

`tests/test_distribution.py` compares existing `dist/` archives with current source. After adding modules, stale
archives can fail that inventory check; verify fresh build outputs before changing package inclusion rules. Confirmed
with `uv build --no-sources --out-dir <staging-directory>` and the existing distribution assertions. Archives of an
older version than `pyproject.toml` make all three tests error. `test_wheel_imports_from_clean_environment` installs the
wheel's dependencies from PyPI, so in a sandbox it needs network access to `pypi.org` and `files.pythonhosted.org` and,
when `~/.cache` is read-only, `UV_CACHE_DIR` set to a writable directory for both the build and the test (run in
practice).

A license snapshot in Markdown must keep its section numbers: `mdformat` renumbers `4.` to `1.` and so alters the text
unless they are escaped as `4\.` (run in practice; compare the words with the upstream file after formatting).

`artifact-staging/` is Syncthing-ignored but not git-ignored: jj snapshots scratch files there into the working-copy
revision (observed in practice). Delete them before finishing, or, for files that stay, such as a reference clone, put a
`.gitignore` containing `*` in `artifact-staging/` (run in practice). A bare `pytest` also collects a clone kept there;
`collect_ignore_glob = ["*"]` in `artifact-staging/conftest.py` stops that (run in practice).

Full-weight SAM 3.1 parity reads the archives from `~/.cache/equimo/sam31`. To keep them under `artifact-staging/`,
symlink that directory into an `artifact-staging` home and run with `HOME` pointing at it and `UV_CACHE_DIR` set to the
real `~/.cache/uv` (run in practice).

The GIF in the README and `docs/sam3.md` is served from the company website repository at
`static/equimo/sam31-video-tracking.gif`, not from this one. To regenerate it, run the blocks of "Tracking a film clip"
in `docs/sam3.md`; the Python block needs `uv run --with "jax[cuda12]==0.11.2" --with pillow` because the locked
environment has neither (run in practice).

Converting a SAM 3.1 archive needs torch, which the devenv venv lacks: build a separate environment with
`UV_PROJECT_ENVIRONMENT=<staging>/convert-env .devenv/profile/bin/uv sync --locked --group reference --no-default-groups`
and run `<staging>/convert-env/bin/python models/sam31.py multiplex --checkpoint <path> --output-dir <staging>` (run in
practice). `load_weights` checks a signature over every leaf's path and shape, so renaming a field or adding or removing
a leaf needs a new archive, a Hugging Face upload, and new `sam31_multiplex` and `DEFAULT_REPOSITORY_REVISION` values in
`_pretrained.py` (run in practice). In a sandbox where `~/.cache` is read-only, set `HF_XET_CACHE` to a writable
directory for the upload (run in practice).

A refactor meant to keep numerics and speed can be checked without timing noise: lower each endpoint with
`jax.jit(fn).lower(*args).as_text()` from both source trees, using `eqx.filter_eval_shape` models so no weights load,
and compare the text (run in practice on SAM 3.1). PRNG ops whose result is unused vanish from the lowered text, so a
change to key handling needs nonzero dropout and drop-path rates (`eqft.set_dropout_rate`,
`eqft.set_stochastic_depth_rate`) and a comparison of outputs too (run in practice).

JAX's default matmul precision on GPU is not float32: plain linear projections on the RTX 4080 differed from exact
float32 by about 1e-4 per element. For float32 parity on a GPU, run with `JAX_DEFAULT_MATMUL_PRECISION=highest` (run in
practice); CPU float32 needs no setting.

On CPU, jit and eager outputs are not bit-identical, so tests must compare them with a tolerance. Under `vmap`, jit
rewrites `dot(W, X)` plus a transpose to `dot(X, W)`, which changes the summation order: a 12x4 `Linear` differs on Zen
3 (EPYC 7543) but only 32x4 and larger on Zen 4 (Ryzen 7940HS). XLA also merges `a*b+c` into FMA only within one
compiled program. On the 7543, 80 seeds of the dense-probe fixture differed by at most 2.1e-7 absolute and 7.3e-5
relative (all run in practice). A failure limited to Zen 3 looks flaky in CI: about 1 finetune job in 7 lands on an EPYC
7B13, and each job log prints `Running on CPU:`.

`models/sam31_reference.py` needs a CUDA GPU and the environment in `models/sam31_reference_requirements.txt`, not the
locked one; `tests/data/README.md` has the commands (read in config). Its `tokenizer` command needs no GPU (run in
practice). On a NixOS host, run it through the devenv shell so the environment's wheels find their libraries, with the
driver on the path:
`devenv shell -- bash -c 'export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH; /path/to/environment/bin/python models/sam31_reference.py ...'`
(run in practice).

jj's snapshot skips new files over `snapshot.max-new-file-size` (1 MiB in this setup), which covers the CLIP vocabulary
and large test fixtures. Track such a file once with `jj --config snapshot.max-new-file-size=2MiB status` (run in
practice); later edits to a tracked file are not limited.

## Change Workflow

- Read the relevant implementation, neighboring modules, tests, and public exports before editing. Follow existing local
  patterns.
- Keep changes scoped to the request. Do not combine fixes with unrelated refactors, formatting, renames, or cleanup.
- Preserve user changes already present in the worktree.
- For a bug fix, first add or identify a test that fails for the reported behavior, then implement the smallest fix that
  makes it pass.
- Add or update tests for changed behavior. Prefer deterministic, small tensors and fixed PRNG keys; assert shapes,
  dtypes, values, and finiteness as relevant.
- Update public exports, docstrings, examples, and user documentation when a public API or documented behavior changes.
- Do not commit, push, publish, create releases, or regenerate large reference artifacts unless explicitly requested.

## Specs and Contracts

- Authoritative specs live under `docs/designs/` and are indexed in `docs/designs/SITEMAP.md`.
- At the end of an implementation, after the checks above (`ruff`, `ty`, `pytest`, ...), update every per-directory
  `EGM.md` the change affects, following the style and format already in it. This needs no prior approval.
- When behavior evolves, mutate the existing `docs/designs/0X-*.md` spec in place rather than adding a new one. Unlike
  `EGM.md` files, changes to `docs/designs/` need approval beforehand.
- Write ephemeral EGM scratch (briefs, plans, checklists, reports) to `tmp/egm/`, which is git-ignored.
- Raw team intake goes in `tmp/intake/`, which is git-ignored. Extract its durable constraints into `docs/designs/` when
  asked, and never link `tmp/intake/` from tracked files.

## JAX and Equinox Conventions

- Keep computation JAX-native and compatible with transformations such as `jax.jit`, `jax.vmap`, and automatic
  differentiation. Avoid host-side NumPy conversions or Python data-dependent control flow in traced paths.
- Pass PRNG keys explicitly and split them deterministically. Do not introduce hidden global randomness.
- Model forward and feature endpoints take `key: PRNGKeyArray | None = None` and must run without a key when
  `inference=True`: fine-tuning wrappers and probes call models and layers through
  `equimo.finetune.peft._common.call_with_mode`, and probes call their head through `equimo.finetune.heads._call_head`;
  both pass `key=None` explicitly whenever the callee accepts `key`, so a non-`None` default is overridden. Split keys
  with `equimo.core._prng.split_for_mode`, which passes `None` through only under static inference and raises otherwise.
- Follow the repository's unbatched module convention unless the surrounding API says otherwise; use `jax.vmap` for
  batching.
- Models may later be sharded across multiple devices. Keep model code compatible with JAX sharding and avoid
  assumptions that arrays or parameters live on a single device.
- Preserve Equinox PyTree structure and static-field semantics. Do not mutate modules or arrays in place.
- Optimizers change every array leaf they receive: weight decay moves arrays even when the forward pass stops their
  gradient. Compute values that follow from static configuration (RoPE frequencies, coordinate tables) in a property
  instead of storing them (`_static_table` in `posemb.py` evaluates it while tracing, so jit and ONNX programs hold it
  as a constant instead of recomputing it every call); declare stored arrays that are never trained with
  `equimo.core.parameters.buffer()` and read them through `jax.lax.stop_gradient`. A class that stops storing a leaf
  lists it in `_legacy_stored_leaves`, in stored order, and keeps it readable as an attribute so older checkpoints still
  load (`equimo._legacy_layouts`); this only works when those leaves came after the class's other array leaves.
- Models must work in low precision, including `bfloat16` and potentially lower precision formats. Preserve existing
  dtype behavior; perform numerically sensitive operations in sufficient precision with explicit, local casts, then
  return results in the expected dtype instead of silently promoting the model.
- Cast softmax logits to float32 before scaling them (at least float32 where the site kept a wider model dtype), pass
  masks through `where` rather than filling logits with `-inf` (fully masked rows then return zeros), and cast
  probabilities back to the model dtype. Attention between tokens uses `jax.nn.softmax`: the corrected derivative cost
  5-10% of a ViT training step there on an RTX 4080. Other softmaxes (pooling, heads, adapter fusion, the tabular
  decoder, activations) use `equimo.core.ops.softmax`, which computes in at least float32 with a derivative that stays
  accurate at high confidence, for under 0.5% of a step. Classification losses use the `equimo.core.ops` losses.
  Measurements are in `docs/performance.md` under "Softmax precision".
- Opt-in cuDNN attention goes through `_fused_attention` in `core/layers/attention.py`. It pads sequences to multiples
  of 64 (the backward kernel requires it; the kernel also needs head widths that are multiples of 8 and at most 128, run
  in practice), expands masks to every head (a broadcast head axis fails under `vmap`, jax-ml/jax#34920), and zeroes
  fully masked rows (cuDNN returns the mean value). jax2onnx cannot export it. The `implementation` field is static:
  `eqx.tree_at` cannot replace it and `copy.copy` returns the same module, hence `with_attention_implementation`. CPU
  tests cover padding and masking with `implementation="xla"`; the cuDNN parity tests in `tests/test_core_attention.py`
  run only on a GPU (run on an RTX 4080 in practice).
- Use the repository registries and modality boundaries instead of duplicating shared layers or adding cross-modality
  imports without a demonstrated need.

## API and Dependency Discipline

- Preserve public signatures and import paths unless the task explicitly calls for a breaking change. Do not add
  compatibility aliases for renamed parameters unless explicitly requested.
- Keep optional integrations optional. Guard their imports and provide an actionable error when the corresponding extra
  is missing.
- Add dependencies only when necessary. Declare runtime or optional dependencies in `pyproject.toml`, development-only
  tools in the `dev` dependency group, and update `uv.lock` with `uv`; do not hand-edit the lockfile.
- Never add credentials, tokens, private model URLs, or machine-specific absolute paths. Keep tests offline and
  deterministic unless network behavior is the explicit subject of the test.

## Dimension Naming

Use axis names that match the operation domain:

- Linear layers and heads use `features`, `in_features`, and `out_features`.
- Token or embedding-width modules use `dim` only when that width is preserved.
- Token or embedding-width modules that change width use `in_dim` and `out_dim`.
- Image/audio-to-token projection modules use `embed_dim` for the token output width.
- Convolution modules use `channels` when the channel count is preserved.
- Convolution modules that can change channel count use `in_channels` and `out_channels`.
- Mixed-domain modules name both sides explicitly, for example `in_channels` to `embed_dim`.

Do not mix input `dim` with `out_channels` in one constructor. Do not add compatibility aliases for old parameter names
unless explicitly requested.
