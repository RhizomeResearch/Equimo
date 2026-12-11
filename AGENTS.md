# AGENTS.md

Repository-specific reference for `Meristax` (`meristax`, Python 3.12–3.14 multimodal models in JAX and Equinox).

## Blueprints, Specs, And Docs

- **Codebase map & invariants:** Read [src/meristax/EGM.md](src/meristax/EGM.md) for package topology (`core`, `vision`,
  `language`, `audio`, `tabular`, `timeseries`, `finetune`, `conversion`), global invariants, and links (directly or
  through each package's contract) to the other 25 per-directory `EGM.md` contracts. Read the target directory's
  `EGM.md` (including its `## Verification` command) before modifying code in it. Note that `models/` holds maintainer
  conversion and reference-generation scripts, not the installed package.
- **Design specs & references:** Authoritative specs live under [docs/designs/SITEMAP.md](docs/designs/SITEMAP.md).
  Mutate existing `docs/designs/0X-*.md` specs in place when behavior evolves—changes to `docs/designs/` require prior
  approval. See [docs/testing.md](docs/testing.md) and [tests/data/README.md](tests/data/README.md) for test tiers and
  upstream parity fixtures, and [docs/performance.md](docs/performance.md) for softmax and cuDNN attention design.
- **Post-change sync:** After checks pass, update every affected per-directory `EGM.md` in its existing style (no prior
  approval needed), and update `README.md` / `docs/` (including `docs/finetuning/generate_api_reference.py` when
  `meristax.finetune` public APIs change).
- **Scratch & intake:** Write ephemeral EGM scratch (briefs, plans, checklists, reports) to git-ignored `tmp/egm/`. Raw
  team intake lives in git-ignored `tmp/intake/`; extract durable constraints into `docs/designs/` only when asked, and
  never link `tmp/intake/` from tracked files.

## Cross-Cutting Code Conventions

- **API & checkpoint stability:** Numerical values, shapes, dtypes, Equinox PyTree leaf structure, public import paths,
  and checkpoint signatures (`meristax.serialization.load_weights`) are public API. Keep optional extras lazy with an
  actionable `ImportError` naming the extra, and do not add compatibility aliases for renamed parameters unless asked.
- **Unbatched modules & PRNG-free inference:** Models and layers process one unbatched example (`jax.vmap` batches; see
  [src/meristax/EGM.md](src/meristax/EGM.md) for `T0` and modality exceptions). Forward and feature endpoints take
  `key: PRNGKeyArray | None = None` (fine-tuning wrappers pass `key=None` explicitly, overriding non-`None` defaults)
  and split keys with `meristax.core._prng.split_for_mode` so `key=None` works under static `inference=True`
  ([src/meristax/core/EGM.md](src/meristax/core/EGM.md)).
- **Parameters, buffers, and static tables:** Optimizers update every trainable array leaf (weight decay moves leaves
  even through `stop_gradient`). Compute static-config tables (RoPE frequencies, coordinate grids) via properties
  instead of storing them; declare non-trained stored arrays with `meristax.core.parameters.buffer()` and read them
  through `jax.lax.stop_gradient`. Modules that compute static tables declare `_has_computed_tables = True` so
  model-identity hashes include their settings (`meristax.core.paths.computed_value_settings`). Checkpoints name tensors
  by PyTree path, so renaming or reshaping a leaf breaks every published checkpoint of that model: re-convert and
  republish it ([src/meristax/EGM.md](src/meristax/EGM.md)).
- **Low-precision (`bfloat16`) numerics:** Compute numerically sensitive ops (attention logits, softmax, norms, scan
  exponents, pooling accumulators) in at least `float32` and cast back to the input dtype; for a matmul such as
  attention logits, pass `preferred_element_type=jnp.float32` so a bfloat16 product is accumulated in float32, not
  rounded and then cast. For normalized features, test gradients at an exactly zero vector as well as finite forward
  values. Pass masks to softmax via `where` (not `-inf` fills) so fully masked rows return zeros; token attention uses
  `jax.nn.softmax`, while other softmaxes and classification losses use `meristax.core.ops`
  ([src/meristax/core/ops/EGM.md](src/meristax/core/ops/EGM.md)). Switch opt-in cuDNN attention via
  `meristax.core.layers.with_attention_implementation`
  ([src/meristax/core/layers/EGM.md](src/meristax/core/layers/EGM.md)).

### Dimension Naming

Match constructor parameter names to the operation domain (never mix input `dim` with `out_channels` in one
constructor):

- Linear layers and heads: `features`, `in_features`, `out_features`.
- Width-preserving token/embedding modules: `dim`; width-changing: `in_dim`, `out_dim`.
- Image/audio-to-token projections: `embed_dim` for token output width.
- Channel-preserving convolutions: `channels`; channel-changing: `in_channels`, `out_channels`.
- Mixed-domain modules: name both sides explicitly (e.g. `in_channels` to `embed_dim`).

## Commands And Tooling Pitfalls

Anything importing `jax` must run inside `devenv shell` (outside it, `jaxlib` misses `libstdc++.so.6`):

```bash
devenv shell -- uv run pytest tests/path/to/test_file.py::test_name -n 0 -q        # focused test, in-process
devenv shell -- uv run ruff check src tests examples models                        # lint
devenv shell -- uv run ruff format --check src tests examples models               # Python format check
devenv shell -- uv run mdformat --check --wrap 120 ./*.md LICENSES docs examples models src tests
devenv shell -- uv run ty check src                                                # type check
devenv shell -- uv run python tests/ci_shards.py validate                          # CI test-shard coverage
devenv shell -- uv run python docs/finetuning/generate_api_reference.py --check    # finetune API docs sync
devenv shell -- uv run pytest -q                                                   # offline suite, parallel (~6 min)
```

- **Devenv venv & lockfile:** If `devenv shell` cannot start (e.g. read-only `/run/user`), run
  `.devenv/state/venv/bin/python` with `LD_LIBRARY_PATH` from `.devenv/shell-env.sh` (`.venv` is not the devenv
  environment). After editing `pyproject.toml`, relock with `.devenv/profile/bin/uv lock` so lockfile revision and
  platform markers match CI (`.gitlab-ci.yml`).
- **Parallel tests (`pytest-xdist`):** `addopts` runs `-n auto --dist worksteal` (one worker per physical core, ~4 GB
  RAM each); cap with `-n <N>` or `PYTEST_XDIST_AUTO_NUM_WORKERS`, and debug in-process with `-n 0` (`--pdb` disables
  xdist itself; `-p no:xdist` errors on the `-n` in `addopts`). Keep tests order- and worker-independent: write under
  `tmp_path`, undo global changes through `monkeypatch`. CI shards are test directories and file patterns
  (`tests/ci_shards.py`), so new files need no shard edit.
- **Ruff import sorting:** Ruff sorts imports everywhere, including package `__init__.py` files, so a module must not
  rely on import order to dodge a cycle; move a shared name to a lower-level module instead (e.g.
  `meristax.finetune._typing`). `src = ["src", "tests"]` makes test helper packages (`cases`, `support`) first-party.
- **`jax` and `jax2onnx` coupling:** Do not work around `jax2onnx` bugs in Meristax; fix them upstream. Upgrade `jax` in
  `uv.lock` only alongside a compatible `jax2onnx` release and verify `tests/interop/test_onnx_export.py`.
- **GPU runs & numerical tolerances:** `uv.lock` installs CPU `jaxlib`; overlay CUDA wheels without mutating the lock
  via
  `devenv shell -- bash -c 'export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH; uv run --with "jax[cuda12]==0.11.2" pytest ...'`,
  and set `JAX_DEFAULT_MATMUL_PRECISION=highest` on GPU when checking `float32` parity (avoiding TF32). On CPU, never
  assert bit-identity between eager and `jit`/`vmap` outputs (XLA transpose and FMA rewrites vary across CPU families).
- **Physical multi-GPU BatchNorm parity:**
  `tests/vision/test_pmt.py::test_reference_batchnorm_synchronizes_across_devices` forces two CPU devices. To check the
  same outputs, gradients and running state on hardware, run
  `CUDA_VISIBLE_DEVICES=0,1 python tests/cases/pmt_batchnorm_distributed.py` in the CUDA-enabled environment.
- **Distribution tests (`tests/test_distribution.py`):** Compares any existing `dist/` archives against current source
  and `pyproject.toml` version; rebuild with `uv build --clear --no-sources` (or into a staging dir) when stale archives
  fail.
- **Executable docs:** `tests/test_docs_snippets.py` executes every `python` fence in `README.md` and `docs/`. Keep
  untagged blocks offline and tiny; tag downloads `docs-test:network` (run with `MERISTAX_DOCS_NETWORK=1`), optional
  modules `docs-test:requires=<module>`, and never let an untagged block depend on a tagged one. Examples use
  `mx`-prefixed aliases (`mxvm`, `mxam`, `mxtm`, `mxtsm`, `mxft` for `meristax.finetune`), never Equimo-era names such
  as `eqft` or `em`. Verify the Auxinax guide with `PYTHONPATH=<auxinax checkout>/src`, since Auxinax is not a
  dependency. To run Auxinax's cross-process integration tests, install both checkouts editable in the same isolated
  environment. The fingerprint worker replaces `PYTHONPATH` when it restarts. Count committed Auxinax updates with
  `update_with_status(...)` and `status.update_applied`; a finite forward loss can have a nonfinite gradient.
- **Pretrained weights & publishing:** `src/meristax/_hub_manifest.json` pins every published checkpoint (repository,
  subfolder, 40-character commit, per-file SHA-256); `pretrained=True` accepts exactly the variants it lists, and
  `models/hub_publish.py` is its only writer. Publish staged `save_model` directories (one per variant under
  `--staging`) with
  `MERISTAX_PUBLISH_HF_TOKEN=... devenv shell -- uv run python models/hub_publish.py --staging <dir> --expected-user <hf-user> [--only <repo-or-variant> ...]`
  (`--dry-run` renders every card offline); it never reads ambient Hugging Face credentials, skips repositories whose
  files already match the manifest, and rewrites the manifest atomically. Repositories, licenses and cards are data in
  `models/huggingface/repositories.toml`; conversion scripts share `models/_conversion.py` and write to
  `artifact-staging/converted` by default. Tests that need manifest entries patch them with
  `tests/support/hub.py:use_manifest`; only the coverage tests listed in `docs/testing.md` read the shipped manifest.
  `MERISTAX_VERIFY=auto|fast|strict` sets how cached Hub files are re-hashed on load. Multi-GB uploads need `TMPDIR` and
  `HF_XET_CACHE` on a writable disk path (`/tmp` is RAM-backed). The Hub allows 100 collection creations a day, and
  creating one that exists still counts, so `--collections` stops instead of sleeping on a long rate limit; rerun it
  without `--staging` once the limit resets.
- **`models/` imports:** scripts there put the repository root at `sys.path[0]` (never `models/`, where `models/ast.py`
  shadows the standard library) before any import that reaches `ast` (`dataclasses`, `inspect`, `unittest.mock`), and
  import shared code as `models._conversion`; pytest already puts the root on `sys.path`.
- **Markdown licenses, `artifact-staging/`, and large fixtures:** Escape numbered legal clauses as `4\.` in Markdown
  licenses so `mdformat --wrap 120` does not renumber them to `1.`. `artifact-staging/` is Syncthing-ignored but **not**
  git- or pytest-ignored—clean scratch files there (or add a local `.gitignore` / `conftest.py` `collect_ignore_glob`)
  before finishing. Track new >1 MiB fixtures once with `jj --config snapshot.max-new-file-size=2MiB status`.
