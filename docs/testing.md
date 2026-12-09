# Testing strategy

Meristax treats numerical values, shapes, dtypes, PyTree structure, public import paths, and checkpoint compatibility as
API contracts. The suite is organized around shared inventories under `tests/cases/`; completeness tests compare those
inventories with the live model and layer registries so a newly registered family cannot silently miss cross-cutting
coverage.

## Layout

`tests/` mirrors the package. Each subpackage has a directory (`core/`, `vision/`, `audio/`, `language/`, `tabular/`,
`timeseries/`, `conversion/`, `finetune/`) holding one `test_<module>.py` file per source module, and tests of top-level
modules (serialization, catalog, registry, utilities, pretrained metadata, documentation snippets, distribution, package
metadata, upstream reference parity) sit directly in `tests/`. Cross-cutting export checks over every model family (ONNX
export, PRNG-free inference) live in `interop/`. Shared helpers are imported from `support/` (`support.optional`,
`support.pathlike`, `support.jaxpr`), the model, layer, and fine-tuning inventories from `cases/`, and checked-in
fixtures are read from `data/`. Every test directory is a package, and fine-tuning fixtures import as
`finetune.fixtures`.

## Test tiers

- The ordinary offline suite covers every registered model family with a tiny production model, deterministic reference
  output, feature contract, PRNG-free inference check, ONNX Runtime parity, and a bfloat16 run within 5% relative L2
  error of its float32 output. Representative input-contract groups additionally cover JIT, `vmap`, and gradients.
- Layer registry tests cover every alias, while focused layer modules retain the mathematical and validation tests that
  are specific to their implementation.
- Fine-tuning tests retain small synthetic unit fixtures and add production-model integration across every stable
  `TrainableMode`, every `PEFTConfig` family, and vision, convolutional, audio, language, tabular, and time-series
  models.
- Documentation snippets: `tests/test_docs_snippets.py` runs every `python` fence in `README.md` and `docs/` (except
  design specs, licensing audits, the generated fine-tuning API pages, and the v2 migration guide), one test per page,
  with the page's blocks sharing a namespace in a temporary working directory. Fence tags after `python` mark blocks
  that download weights (`docs-test:network`, run only with `MERISTAX_DOCS_NETWORK=1`), need optional modules
  (`docs-test:requires=optax,auxinax`), or never run (`docs-test:skip`).
- Upstream numerical parity is marked `reference_parity`. It uses committed fixtures and tolerances from
  `tests/data/reference_provenance.json`. The tests never download: `models/prefetch_reference_checkpoints.py` fills the
  Hugging Face cache with the published checkpoints at the commits and SHA-256 digests the release pins, and a test
  whose checkpoint is not cached skips (or fails with `MERISTAX_REQUIRE_REFERENCE_CACHE=1`) through
  `tests/support/reference_cache.py:require_cached_variant`.
- Hub tests without network: `tests/support/hub.py` provides `install_fake_hub`, an in-memory Hub whose
  `hf_hub_download`, `model_info`, `create_repo`, `list_repo_files` and `create_commit` serve and update a fake
  repository, and `use_manifest`, which patches the release manifest. `tests/test_hub_manifest.py` checks the shipped
  manifest schema and `models/hub_publish.py` offline. The minimum-dependency CI job installs `safetensors` only as a
  test oracle for Meristax's own reader and writer.
- Manifest coverage: a few tests read the shipped `src/meristax/_hub_manifest.json` and pass only once it publishes
  every variant `models/huggingface/repositories.toml` lists: `tests/test_pretrained_coverage.py`,
  `tests/test_hub_manifest.py::test_manifest_pins_every_variant_in_its_published_repository`,
  `tests/test_model_variant_inventory.py::test_published_checkpoints_map_to_named_factories_or_the_tips_text_gap`, and
  `tests/test_reference_parity.py::test_reference_fixtures_name_published_variants`. Every other test patches the
  entries it needs with `use_manifest`.

The ordinary suite deselects both reference-parity markers and merge-request jobs remain offline. Heavy upstream parity
runs on scheduled pipelines and may be started manually from the GitLab UI; it is not a publish prerequisite. An
explicit command-line `-m` selection overrides the default deselection.

## Commands

Run focused and full checks with the contributor-standard `uv` environment:

```bash
uv run pytest tests/path/to/test_file.py -q
uv run python tests/ci_shards.py validate
uv run pytest
```

The suite runs in parallel through pytest-xdist: `addopts` passes `-n auto --dist worksteal`, which starts one worker
per physical core. Each worker is a multithreaded JAX process that peaks at about 4 GB, so cap the count on smaller
machines with `-n 4` or `PYTEST_XDIST_AUTO_NUM_WORKERS=4`. Pass `-n 0` to run in-process when debugging with `print` or
breakpoints; `--pdb` disables xdist by itself. `-p no:xdist` fails, because `addopts` still passes `-n`. Tests must stay
safe to run in any order on any worker: write only under `tmp_path`, scope `chdir` and environment changes with
`monkeypatch`, and leave global registries and JAX configuration unchanged.

CI splits the suite into four shards, each run with the same xdist options through
`uv run python tests/ci_shards.py <shard>`: `finetune` (`tests/finetune`), `sam3` (`tests/vision/test_sam3*.py`),
`vision` (the rest of `tests/vision`), and `other` (every remaining test). The shards are directories and file patterns,
so a new test file joins one without an edit, and `validate` checks that together they collect each test exactly once.

Run strict upstream parity after prefetching its verified checkpoints:

```bash
uv sync --locked --group dev --group reference --extra audio --extra clip
uv run python models/prefetch_reference_checkpoints.py
MERISTAX_REQUIRE_REFERENCE_CACHE=1 uv run pytest -m reference_parity \
  tests/test_reference_parity.py tests/vision/test_sam3_reference.py tests/audio/test_preprocessing_parity.py
```

SAM 3.1 full-weight parity, video included, runs in the scheduled job on CPU: the component case in
`tests/test_reference_parity.py` and all of `tests/vision/test_sam3_reference.py`. On a GPU, set
`JAX_DEFAULT_MATMUL_PRECISION=highest`. Its fixtures come from the reference run in its own environment, because the
reference needs NumPy below 2 and a CUDA GPU; `tests/data/README.md` has the setup and commands. The video check reads a
fixture in the `RhizomeResearch/meristax-test-fixtures` dataset, pinned by commit and digest in
`tests/cases/sam31_video_fixture.py`, because its 48 frames do not belong in the repository, and the prefetch script
downloads it for the scheduled job. Its bfloat16 check requires float32's decisions and bounds each frame's median
object rather than its worst one, a tradeoff recorded in `docs/designs/01-sam3.md`.

The direct T0-vs-upstream API check is intentionally manual because the gated upstream snapshot is not redistributable.
Set `T0_ALPHA_CHECKPOINT`, cache the published `t0_alpha` checkpoint with
`uv run python models/prefetch_reference_checkpoints.py`, and run
`uv run pytest -m live_reference_parity tests/timeseries/test_t0.py`. The other live checks
(`tests/vision/test_models.py`, `tests/vision/test_pmt_reference.py`) read the prefetched cache the same way.

For a selected local ViT probe, the offline qualification runner checks admitted upstream reference tensors and attempts
ONNX Runtime parity for pooled and spatial feature/head graphs. Supply a digest-bound reference directory containing
`checkpoint-record.json`, `qualification-report.json`, `numerical-results.json`, and its named NPZ fixtures:

```bash
JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python models/qualify_vit_probes.py \
  --checkpoint /path/to/verified-checkpoint-directory \
  --reference-dir /path/to/reference-package \
  --output /path/to/qualification-report.json \
  --portable-output /path/to/portable-qualification-report.json
```

The runner enforces a 1 GiB checkpoint profile with explicit tensor and metadata limits. The report records exact source
and checkpoint digests, per-case numerical results, and separate export results. A failed export retains the exception
and can be reproduced for one graph with `--export-only --head pooled` or `--export-only --head spatial`, using the same
checkpoint and reference arguments. The selected offline result is retained in
`tests/data/vit_probe_qualification.json`. An exporter result is not inferred from native JAX inference.

Regenerate the small Meristax-only model-family regression file after an intended numerical change, then review its
diff:

```bash
uv run python models/generate_model_contract_references.py \
  --source-revision <reviewed-revision> --force
```

The snapshot covers only each case's `FeatureSpec` path (the `features` endpoint for spatial cases, the backbone for
EoMT, PMT and SAM 3, the encoder for T0); heads, decoders and final norms outside that path are not covered by it. The
cases in `tests/cases/model_cases.py` must stay sensitive to their weights. GroupNorm models need several channels per
group (`norm_max_group` or a width of at least 64), and SHViT needs a width of at least 16 so its `dim // 8` stem has
more than one channel. Branches that start at zero, at a 1e-6 LayerScale, or behind a `trunc_normal(0.02)` projection
need `support.init_signal.with_signal`; on such small-init leaves its noise outweighs the draw, so their init scale is
covered by `tests/vision/test_weight_init.py` and `tests/vision/test_models.py`, not by the snapshot.
`tests/test_reference_data.py::test_model_output_reference_moves_with_each_early_block_operator` enforces this: add one
leaf per early-block operator to its `_OPERATOR_WEIGHTS` when adding a case.

Statistical init checks use `tests/support/init_stats.py` (`assert_uniform`, `assert_normal`, `assert_lecun_normal`; six
standard errors, plus a lower bound on the share of draws beyond two standard deviations that tells a normal from a
uniform or truncated draw) rather than per-file bounds.

Upstream reference fixtures must still be generated by their pinned upstream implementations into a temporary directory
and reviewed with `models/validate_references.py`; Meristax outputs must never be used to fabricate upstream parity
data.

## Explicit reference gaps

Trusted upstream fixtures are not yet committed for the EUPE ConvNeXt converter or the TIPS vision and text converters.
Their pretrained identifiers and conversion paths remain mandatory inventory entries, so adding a fixture updates an
explicit gap instead of relying on an unnoticed skip.

ONNX adapters are batched through `vmap`. The model inventory can mark a family unbatched (`onnx_batched=False` with an
`onnx_batch_limitation` reason) so such an exception cannot become an unnoticed fallback; no family needs it. The
exports of MLLA, batched PartialFormer, SAM 3.1 and the `RoPE` and Swin position-embedding tables need jax2onnx 0.19.0
or newer, which the `dev` group requires; earlier releases fail inside jax2onnx (enpasos/jax2onnx#291).
`test_image_resize_exports_with_runtime_parity` in `tests/interop/test_onnx_export.py` holds strict xfails for the
`jax.image.resize` lowerings that jax2onnx 0.19 gets wrong (cubic, `antialias=True`, and `cubic-pytorch` above
jax2onnx's exact-MatMul size cap), so a jax2onnx fix makes them fail until the limitation in [ONNX export](export.md) is
removed.
