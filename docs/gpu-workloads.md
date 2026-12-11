# Profiling Meristax workloads on H100

Training, segmentation, forecasting and tabular evaluation ran on a Nebius host with eight H100 SXM 80 GB GPUs. The
final VSSD comparison used a separate single-H100 SXM host. Both used JAX 0.11.2 with CUDA 12 and Equinox 0.13.6.
Training used Optax 0.2.8 and Auxinax at `935086eda232`. Float32 matrix multiplication used `highest` precision. JAX
allocated device memory on demand. Peak MiB is the per-device JAX allocator high-water mark, including setup and
compilation. Timings below synchronize the device. Small differences in latency can vary with compilation and host load.

The [vision AdamW benchmark](finetuning/adamw_performance.md) reports paired whole-loop and synchronized-step
throughput, checkpoint replay, and batch capacity.

## Query segmentation

EoMT used full fine-tuning and PMT trained the head with a frozen backbone and stateful BatchNorm. Both used the same
four-block, width-96 ViT, 128 × 128 inputs, 8 × 8 patches, two query blocks, and twelve foreground classes. Each FP32
AdamW step processed four synthetic images with the final image padded. The sparse case had 100 queries, capacity for
eight targets, and 2, 1, 3, 0 valid targets per image. The crowded case had 200 queries, capacity for 64 targets, and
55, 54, 56, 0 valid targets. The two-GPU run gave the first replica two supervised examples and the second one.

The default objective uses 12,544 matching points, 12,544 loss points and independent matching for the final and
auxiliary predictions. The complete step includes the model, preparation of the loss, gradients, and optimizer update.
The separate assignment measurement takes the actual per-layer cost matrices as inputs. Reverse-only timing reuses the
residuals from a forward pass and the original matches. The separately compiled component timings need not sum to the
full step latency. Each full-step median uses ten timed calls on the same initial state.

| Model | Targets | GPUs | Complete step, ms | Cost matrices, ms | Hungarian assignment, ms | Reverse only, ms | Complete step peak MiB per GPU |
| ----- | ------- | ---: | ----------------: | ----------------: | -----------------------: | ---------------: | ------------------------------ |
| EoMT  | Sparse  |    1 |             12.29 |              0.64 |                     3.50 |             4.12 | 1,272                          |
| EoMT  | Sparse  |    2 |             14.07 |              0.69 |                     4.12 |             4.10 | 1,239 / 270                    |
| EoMT  | Crowded |    1 |             89.02 |              2.18 |                    68.00 |             5.21 | 1,272                          |
| EoMT  | Crowded |    2 |            102.49 |              1.00 |                    89.93 |             4.64 | 1,239 / 526                    |
| PMT   | Sparse  |    1 |             13.86 |              0.62 |                     3.33 |             3.70 | 1,125                          |
| PMT   | Sparse  |    2 |             15.81 |              0.73 |                     4.80 |            10.98 | 1,093 / 266                    |
| PMT   | Crowded |    1 |             97.25 |              2.22 |                    81.21 |             5.25 | 1,126                          |
| PMT   | Crowded |    2 |            115.63 |              0.94 |                   105.52 |             4.79 | 1,093 / 522                    |

All final and auxiliary assignments matched across placements. The largest one-versus-two-device relative L2 distance
between first parameter updates was 0.023% for crowded PMT. The other three were below 0.00025%. PMT BatchNorm state
agreed within 1.9e-8 relative L2 distance. Assignment dominated crowded steps. Splitting this fixed batch over two GPUs
reduced the worst-device memory peak and increased total step latency in all four cases.

## T0-alpha forecast rollout

The published T0-alpha checkpoint processed two target series with 256 historical samples, one missing observation and
one known future covariate. The one-quantile runs requested the median. The five-quantile runs requested the 0.1, 0.25,
0.5, 0.75 and 0.9 levels. Horizon 1,025 triggers a second decoded window and a separate forecast path per requested
quantile. Inputs, weights and returned levels matched between implementations.

| Horizon | Quantiles | Earlier predict, ms | Compiled windows, ms | Whole rollout compiled, ms |
| ------: | --------: | ------------------: | -------------------: | -------------------------: |
|   1,024 |         1 |              407.13 |                16.70 |                       3.06 |
|   1,024 |         5 |              438.86 |                16.61 |                       3.11 |
|   1,025 |         1 |              792.73 |                37.98 |                       4.66 |
|   1,025 |         5 |              786.27 |                38.05 |                       5.52 |

Each entry is the median of ten warmed calls in a fresh process. Peak allocator use was 519–520 MiB for the earlier path
and 558–559 MiB with compilation. First calls included compilation and took 39–76 seconds on the earlier path, 13–28
seconds with compiled windows and 11–16 seconds with the whole rollout compiled. Across all four shapes, every forecast
was finite, all quantiles remained ordered, and every element was within 2.3e-6 absolute error of the earlier
prediction. Use `eqx.filter_jit(T0.predict)` for repeated calls with the same horizon and query levels.

An exclusive-GPU repeat of the 1,025-step, five-quantile workload took 715.39 ms, 35.80 ms, 5.36 ms for the earlier
path, compiled windows and fully compiled rollout, respectively.

## Gradient accumulation and checkpoint replay

This 12-layer, width-384 ViT trained on Fashion-MNIST resized to 224 × 224 with 16 × 16 patches. The full model had
21.47 million trainable parameters. Two H100s jointly processed the same 64 examples per optimizer update, either in one
batch or as four batches of 16. BF16 compute used FP32 master parameters and AdamW moments. Each fresh process measured
24 committed updates after five warmup updates. Throughput includes data preparation, transfer, synchronization and
status checks. The two allocator peaks are listed individually because the runtime placed different amounts of memory on
the two devices.

| Mode            | Microbatches | Images/s | Training peak MiB, GPU 0 / GPU 1 | Optimizer state MiB per replica |
| --------------- | -----------: | -------: | -------------------------------: | ------------------------------: |
| Full            |            1 |    2,777 |                    2,046 / 2,046 |                          163.84 |
| Full            |            4 |      759 |                      1,822 / 845 |                          245.76 |
| Frozen backbone |            1 |    6,846 |                        251 / 172 |                            0.03 |
| Frozen backbone |            4 |    1,379 |                         192 / 62 |                            0.04 |
| LoRA            |            1 |    2,706 |                    2,105 / 2,097 |                            4.53 |
| LoRA            |            4 |      741 |                      1,595 / 564 |                            6.79 |

Four microbatches reduced the worst-device peak for every plan and reduced images/s. The additional optimizer state
holds accumulated gradients. At the same effective batch, the BF16 first parameter update differed from the unsplit
update by 1.24% for full training, 3.76% for the frozen backbone, and 2.32% for LoRA (relative L2). In FP32 all three
differences were below 0.00033%.

Each four-microbatch run saved after the second microbatch of the next update. Restoring both the Meristax weights and
the Auxinax state reproduced the next committed weights and optimizer state byte-for-byte, including in the three FP32
runs. The restored frozen arrays also matched.

## VSSD shared state and gradients

A seeded first-stage VSSD block processed four synthetic 4,096-token sequences at width 64. Parameters and inputs were
rounded to the test dtype before computing both the low-precision output and the FP32 reference. The objective was a
fixed random linear combination of output activations. Relative L2 error is measured over all elements or trainable
parameters. Each time is the median of 20 warmed, synchronized calls. Both versions ran on the same dedicated
single-H100 SXM host.

| Compute  | Version | Forward ms | Forward and gradients ms | Peak MiB | Output error | Input gradient error | Parameter gradient error |
| -------- | ------- | ---------: | -----------------------: | -------: | -----------: | -------------------: | -----------------------: |
| float16  | Earlier |      0.339 |                    0.980 |      264 |       0.050% |                0.33% |                    2.55% |
| float16  | Updated |      0.353 |                    0.982 |      264 |       0.049% |                0.32% |                    2.52% |
| bfloat16 | Earlier |      0.358 |                    0.950 |      264 |       0.397% |                2.37% |                   19.75% |
| bfloat16 | Updated |      0.375 |                    1.002 |      264 |       0.394% |                2.29% |                   19.31% |

A 4,096-token FP16 contraction previously returned infinity for a representable output of 8,192. Accumulating the shared
state in FP32 returned exactly 8,192. With a log decay of 12 and a time-step bias of −12, the updated mixer produced
finite FP16 outputs and parameter gradients where the earlier mixer produced nonfinite values for both. Keeping the two
factors in FP32 until multiplication avoids overflowing the exponential before the small time step can scale it.

On the dedicated H100, FP16 forward time increased from 0.339 to 0.353 ms. Forward plus gradients took 0.980 and 0.982
ms respectively, with a 264 MiB peak for both implementations.

For the updated BF16 block, the input projection accounted for 83.5% of squared parameter-gradient error and the
depthwise convolution bias accounted for 15.1%. The forward error alone understates the effect of BF16 on
backpropagation through this block.

## TabPFN preprocessing on held-out data

The small TabPFN checkpoint trained for 160 FP32 updates. Evaluation used all 2,947 rows of the UCI HAR subject-disjoint
test split, 32 engineered features, 32 labeled training rows per episode and eight held-out query rows. The second
condition scaled features by 0.001 and marked 10% of entries missing using a fixed seed. Both implementations saw the
same rounded inputs, frozen weights and query labels. The reference ran the original preprocessing in FP32 and rounded
its output back to the compute dtype before the shared backbone. Timings are medians of 30 synchronized batches of eight
episodes.
[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

| Compute  | Inputs          | Cross-entropy, earlier → updated | Accuracy, earlier → updated | Relative logit error, earlier → updated | Batch ms, earlier → updated |
| -------- | --------------- | -------------------------------: | --------------------------: | --------------------------------------: | --------------------------: |
| float16  | Original        |                  1.3327 → 1.3334 |             40.45% → 40.45% |                         0.241% → 0.000% |               0.574 → 0.603 |
| float16  | Scaled, missing |                  1.4901 → 1.5633 |             36.68% → 38.07% |                        54.460% → 0.000% |               0.627 → 0.601 |
| bfloat16 | Original        |                  1.3309 → 1.3368 |             40.72% → 40.58% |                         1.782% → 0.000% |               0.587 → 0.616 |
| bfloat16 | Scaled, missing |                  2.1468 → 1.5671 |             22.19% → 38.11% |                       102.599% → 0.000% |               0.616 → 0.627 |

The earlier low-precision epsilon was large relative to the scaled columns’ standard deviations. Computing imputation,
sample standard deviation and normalization in FP32 reproduced the reference logits exactly in all four cases. On the
scaled data, BF16 cross-entropy and accuracy both improved. FP16 accuracy improved while cross-entropy increased.

## FP16 intermediate range across models

On an H100 SXM, gradients stayed finite through zero DINO and Castling-ViT features, zero weight-normalization and DoRA
rows, and a gated RMS norm whose input and gate product exceeded FP16 range. A one-token MLLA attention case retained
its representable normalized output. T0 added its quantile base to the cumulative increments before rounding. The TabPFN
decoder retained the combined probability of 2,048 rare-class training rows whose individual probabilities fell below
the smallest FP16 subnormal.

The selective scan processed a length-1,024 sequence with 32 channels and 16 state dimensions. The median synchronized
forward and input-gradient time was 38–41 ms in two trials of the indexed recurrence and 19–22 ms in two trials scanning
the decay, drive and readout arrays directly. Keeping the recurrence and skip addition wide increased the allocator peak
from 83.0 to 84.2 MiB. The four-head TabPFN classification readout, with 2,048 training rows and 64 query rows, took
0.156 ms with FP32 head averaging before class aggregation, versus 0.166–0.168 ms for the earlier FP16 readout. These
kernel measurements use JAX 0.11.2, five warmup calls, and 20 timed calls.

A separate H100 run measured a rank-eight DoRA linear layer of width 768 on 128 tokens. Each trial timed the forward
pass and parameter gradients after eight warmups. With FP16 inputs, the median of 24 calls went from 0.237 to 0.261 ms
for dense norms and from 0.310 to 0.303 ms for factored norms. With BF16 it went from 0.231 to 0.268 ms and from 0.272
to 0.300 ms, respectively. The allocator peak increased from 148.8 to 152.7 MiB for dense norms and decreased from 148.8
to 137.0 MiB for factored norms. The revised layer retains gradients for a zero adapter while matching the base layer's
low-precision output, including fused bias rounding.
