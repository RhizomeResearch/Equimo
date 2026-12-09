# Method Defaults

The tables list the default configuration of every fine-tuning method in `meristax.finetune` and how closely those
defaults follow the published method. Check them before comparing a run with a paper; the [API reference](api/index.md)
has the full signatures.

| Method                                           | Default                                                                                                         |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| Linear head (`LinearHead`)                       | normal(0.02) weights (timm init), zero bias                                                                     |
| MLP head (`MLPHead`)                             | 2 layers, GELU, hidden dim equals input dim, no dropout                                                         |
| Linear probe                                     | frozen backbone, trainable head; `make_linear_probe` head drawn normal(0.01), zero bias (DINOv2/v3 linear eval) |
| Full FT LLRD (`full_ft_llrd`)                    | decay 0.75, patch embedding frozen; multipliers in `plan.group_specs` for the optimizer                         |
| LoRA (`LoRAConfig`)                              | rank 8, alpha 16, `attention.qkv` and `attention.proj` targets, zero-B identity init                            |
| rsLoRA (`RsLoRAConfig`)                          | rank 32, alpha 16, alpha over square-root rank scaling                                                          |
| PiSSA (`PiSSAConfig`)                            | rank 16, truncated SVD (4 iterations) LoRA initialization, frozen residual                                      |
| LoRA+                                            | optimizer-side: a larger learning rate for labels starting with `lora_B`                                        |
| Static rank masks (`StaticRankMaskedLoRAConfig`) | rank 12, target rank 8, all ranks active at init; scheduling is external                                        |
| AdaLoRA (`AdaLoRAConfig`)                        | rank 12, zero singular values; the rank-budget controller is external                                           |
| DoRA (`DoRAConfig`)                              | rank 8, alpha 16, base weight norm magnitude                                                                    |
| VeRA (`VeRAConfig`)                              | rank 256, shared frozen random bases, trainable scale vectors (output scale 0)                                  |
| BitFit (`BitFitConfig`)                          | bias leaves plus head, mask only                                                                                |
| Adapter (`AdapterConfig`)                        | reduction factor 16 (bottleneck 16 to 64), after-MLP placement, zero-up identity init                           |
| AdaptFormer (`AdaptFormerConfig`)                | bottleneck 64, parallel MLP branch, zero-up init, trainable scale 1                                             |
| Parallel adapters                                | residual-sum side branch                                                                                        |
| AdapterFusion (`AdapterFusionConfig`)            | attention fusion over named adapter banks, task adapters frozen                                                 |
| Prompt tuning (`PromptConfig`)                   | 10 tokens, shallow, VPT xavier-uniform init on patch bases (normal std 0.02 otherwise)                          |
| Soft prompts (`SoftPromptConfig`)                | 20 prompt tokens, shallow, input-prepended (models with `blocks` and `token_embed`)                             |
| Shallow VPT (`VPTShallowConfig`)                 | 50 prompt tokens, shallow                                                                                       |
| Deep prompts (`VPTDeepConfig`)                   | 10 prompt tokens per layer                                                                                      |
| P-Tuning v2 (`PTuningV2Config`)                  | 10 prompt tokens at every layer (`depth="all"`)                                                                 |
| Prefix tuning (`PrefixConfig`)                   | 16 prefix tokens, deep, projected K/V prefix state                                                              |
| Scale/shift (`ScaleShiftConfig`)                 | scale 1, shift 0                                                                                                |
| IA3 (`IA3Config`)                                | scaling vector 1 on `attention.k`, `attention.v`, and `mlp.hidden`                                              |
| Continued SSL                                    | LoRA r8/a16 plus the last block unfrozen                                                                        |
| L2-SP (`L2SPConfig`)                             | alpha 1e-3, beta 0, sum reduction, half-scaled paper objective                                                  |
| Feature distillation                             | MSE over 50/100 percent layers, normalized features, teacher gradient stopped                                   |
| Mixout                                           | p 0.1 anchored to pretrained weights                                                                            |
| EWC                                              | diagonal Fisher penalty from supplied statistics, sum reduction                                                 |
| WiSE-FT (`interpolate_models`)                   | alpha 0.5, head kept from the base model by default                                                             |
| Uniform soup (`uniform_soup`)                    | equal weights, head averaged by default                                                                         |
| Task vectors (`task_vector`)                     | head excluded by default, scale 1 on apply                                                                      |
| TIES                                             | density 0.20 over the whole vector, sum sign election, disjoint mean merge                                      |
| DARE                                             | drop rate 0.90 with rescaling, per tensor                                                                       |
| Model breadcrumbs                                | drop bottom 5 percent and top 1 percent deltas                                                                  |
| Fisher merge                                     | diagonal Fisher-weighted averaging, each Fisher tree L2-normalized                                              |
| RegMean                                          | ridge 1e-5, external input covariances, non-matrix leaves averaged                                              |
| SAM/ASAM                                         | not in Meristax: implemented by the optimizer library (see [Auxinax](with_auxinax.md))                          |

LoRA+ needs no Meristax configuration: LoRA plans label the `B` factors with labels starting with `lora_B` (see
[LLRD](llrd.md)), and the optimizer scales their learning rate, for example Auxinax's `lora_b_lr_ratio`
([Auxinax integration](with_auxinax.md)); the B factors also carry the tag `lora.factor_B`.

## Method fidelity notes

Default-config fidelity relative to the reference implementations cited in [references](references.md). "paper-exact"
means the default configuration reproduces the paper's method; "reference implementation" means it follows the authors'
released code; "safe default" means Meristax deliberately deviates for identity-safe initialization or robustness.

| Method                        | Fidelity of defaults                                                     | Primary references                           | Notable default deviation                                                          |
| ----------------------------- | ------------------------------------------------------------------------ | -------------------------------------------- | ---------------------------------------------------------------------------------- |
| AdaptFormer                   | paper-exact                                                              | Chen et al. 2022                             | none with `AdaptFormerConfig.paper_chen2022()`                                     |
| Bottleneck adapters (Houlsby) | safe default                                                             | Houlsby et al. 2019; adapter-bert            | Kaiming down / zero up init instead of small truncated-normal for both projections |
| AdapterFusion                 | reference implementation                                                 | Pfeiffer et al. 2021                         | none                                                                               |
| VPT (deep and shallow)        | reference implementation                                                 | Jia et al. 2022                              | none                                                                               |
| Soft prompts                  | safe default                                                             | Lester et al. 2021                           | shallow input-prepended prompts                                                    |
| P-tuning v2                   | safe default                                                             | Liu et al. 2022                              | none for default depth="all"                                                       |
| Prefix tuning                 | reference implementation                                                 | Li and Liang 2021                            | projected K/V prefix state                                                         |
| IA3                           | reference implementation                                                 | Liu et al. 2022 (T-Few)                      | none                                                                               |
| SSF (scale/shift)             | reference implementation                                                 | Lian et al. 2022                             | none                                                                               |
| LoRA                          | safe default / reference for Q,V-only targeting                          | Hu et al. 2021                               | default targets qkv+proj rather than the paper's Q,V-only                          |
| rsLoRA                        | reference implementation                                                 | Kalajdzievski 2023                           | alpha over sqrt(rank) scaling                                                      |
| PiSSA                         | reference implementation with full SVD; experimental with randomized SVD | Meng et al. 2024                             | exactness requires `svd="full"`, `niter=0`                                         |
| LoRA-FA                       | reference implementation                                                 | Zhang et al. 2026 (v3, corrected B-gradient) | frozen-A custom VJP                                                                |
| VeRA                          | safe default                                                             | Kopiczko et al. 2024                         | shape-compatible frozen random bases; exactness requires a pinned seed             |
| DoRA                          | paper-exact with the default `norm_gradient="full"` / reference (NVlabs) | Liu et al. 2024                              | magnitude taken over the merged weight norm                                        |
| EVA initializer               | reference implementation                                                 | Paischer et al. 2024                         | requires activation-SVD calibration artifacts                                      |
| FourierFT                     | reference implementation                                                 | Gao et al. 2024                              | qkv+proj default targets; exactness requires an explicit frequency seed            |
| OFT                           | reference implementation                                                 | Qiu et al. 2023                              | Cayley parameterization                                                            |
| BOFT                          | reference implementation                                                 | Liu et al. 2024                              | butterfly-factored Cayley; requires explicit block size                            |
| RandLoRA                      | reference implementation                                                 | Albert et al. 2025                           | serialized frozen random bases                                                     |
