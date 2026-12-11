# AdamW fine-tuning on H100

The [training benchmark](../../benchmarks/adamw_training.py) measures a Meristax vision transformer with the plan-aware
AdamW optimizer from Auxinax. The reference environment is a single host with eight NVLink-connected H100 SXM 80 GB
GPUs, JAX 0.11.2 with CUDA 12, Equinox 0.13.6, Optax 0.2.8 and Auxinax 3.0 at `935086eda232`.

## Workload

The three-block ViT has width 128, four attention heads, 4 × 4 patches and ten classes. It reads a 56 × 56
nearest-neighbor enlargement of each 28 × 28 grayscale image. Backbone pretraining takes 300 float32 updates using the
first 12,000 training examples. Downstream runs start from this common checkpoint and draw from the remaining 48,000
training examples. Evaluation uses the original 10,000 test examples with augmentation disabled. The optimizer uses a
constant learning rate of 0.0003, weight decay of 0.01 and float32 master weights and moments. The adapter runs train
rank-8 LoRA factors and the classifier. [Fashion-MNIST dataset](https://github.com/zalandoresearch/fashion-mnist)

Each timed training step includes drawing a reproducible minibatch with replacement, flipping and normalizing images on
the CPU, transferring the batch to the devices, resizing, forward and backward computation, the optimizer update, and
device synchronization. Source images are decoded into host RAM before timing. Each repetition starts in a fresh process
and excludes the first five steps. Use the same input pipeline and compiler precision when comparing results.

## Synchronized training-step throughput

Each cell gives images/s followed by median / p95 synchronized step latency in milliseconds. Values are the means of two
fresh processes. This historical table divides timed images by the sum of synchronized step intervals. Those intervals
omit host reads of metrics and memory sampling between steps. Each process measured 100 training steps, except for one
350-step lifecycle run per plan at batch 256. The order of device configurations was reversed for the second repetition.
These timings use on-demand allocator growth and explicitly replicated AdamW state.

| GPUs | Global batch |                 Full |      Frozen backbone |                 LoRA |
| ---: | -----------: | -------------------: | -------------------: | -------------------: |
|    1 |           32 |  6,180 (4.44 / 4.69) | 10,564 (3.02 / 3.08) |  5,693 (4.81 / 5.08) |
|    1 |           64 | 10,324 (5.33 / 5.60) | 19,102 (3.30 / 3.50) | 10,032 (5.62 / 5.88) |
|    2 |           64 | 10,582 (5.29 / 5.65) | 18,466 (3.45 / 3.62) | 10,507 (5.35 / 5.99) |
|    8 |           64 |  7,744 (7.56 / 7.76) | 14,574 (4.38 / 4.47) |  8,744 (6.64 / 6.87) |
|    8 |          256 | 30,795 (7.93 / 8.08) | 53,666 (4.68 / 4.87) | 32,865 (7.35 / 7.52) |

At 32 images per GPU, eight devices delivered 4.98× the one-GPU throughput for full training, 5.08× for the frozen
backbone and 5.77× for LoRA. With the global batch held at 64, eight GPUs were slower than one in all three modes.

### Overlapping input preparation with training

The benchmark's `--prefetch` option prepares and transfers one future minibatch on a worker thread while the current
step runs. At eight H100s and batch 256, two paired 180-step repetitions gave the following results. The second
repetition reversed which pipeline ran first. This table uses the historical step-interval metric; the whole-loop
comparison below includes bookkeeping.

| Mode            | Synchronous images/s | Prefetched images/s | Throughput gain | Median ms, synchronous → prefetched | p95 ms, synchronous → prefetched |
| --------------- | -------------------: | ------------------: | --------------: | ----------------------------------: | -------------------------------: |
| Full            |               30,631 |              38,677 |           26.3% |                         8.02 → 6.24 |                      8.19 → 6.50 |
| Frozen backbone |               55,060 |              65,750 |           19.4% |                         4.65 → 3.64 |                      4.76 → 3.78 |
| LoRA            |               33,261 |              40,375 |           21.4% |                         7.35 → 5.95 |                      7.53 → 6.35 |

With the same compiled step and initial weights, the synchronous and prefetched pipelines delivered identical image,
label and key bytes over 180 updates. Every loss and the final optimizer and parameter bytes matched in all three modes.
Independent BF16 processes showed some run-to-run variation in the full and adapter loss trajectories, including with
synchronous input in both processes.

### Whole-loop throughput

Four fresh, paired repetitions per mode used BF16, eight H100s, global batch 256 and 180 steps. Pipeline order was
balanced across the four pairs. After five warmup steps, a single wall clock covered the next 175 batches, including
device synchronization, host metric reads, allocator sampling and shutdown of the prefetch worker. The JSON field
`examples_s` uses that elapsed time. The `step_examples_s` field uses the sum of step intervals for comparison with the
historical tables. Checkpoint I/O and held-out evaluation run outside both timers.

| Mode            | Synchronous images/s | Prefetched images/s | Gain in mean throughput | Range of paired gains | p95 step ms, synchronous → prefetched |
| --------------- | -------------------: | ------------------: | ----------------------: | --------------------: | ------------------------------------: |
| Full            |               28,954 |              34,992 |                   20.9% |            18.9–23.1% |                           8.06 → 6.60 |
| Frozen backbone |               47,359 |              58,477 |                   23.5% |            21.3–25.7% |                           4.85 → 3.78 |
| LoRA            |               30,458 |              37,451 |                   23.0% |            21.2–24.7% |                           7.76 → 6.06 |

The table averages the per-process throughput and p95 step latency. Every update committed. In a separate two-H100 test,
an infinite derivative on one shard produced a finite cross-entropy of 0.503. Auxinax reported a rejected update for
both BF16 and FP32. Weights stayed fixed and the next finite batch committed. The benchmark reads `update_with_status`
for these dtypes so its skip count picks up this failure.

The [workload profiles](../gpu-workloads.md) cover gradient accumulation on a larger ViT, stateful segmentation,
low-precision VSSD and TabPFN, and long-horizon T0 forecasts.

## Optimizer-state placement and checkpoint recovery

For replicated data-parallel AdamW, initialize the optimizer with
`jax.jit(optim.init, out_shardings=replica)(trainable)`, where `replica` is a `NamedSharding` with an empty
`PartitionSpec()` over the data mesh. The 4,995,182 optimizer-state bytes of the full model were all placed on GPU 0
when JIT inferred output sharding. Explicit placement replicated every state byte on all eight devices before the first
update. Adam's moments are initially zero and can be created from shapes alone.

At global batch 256, the benchmark samples every GPU at initialization, after steps 1, 10, 100 and 350, after saving and
restoring, and after replay. Every rank had exactly the same live-byte count at steps 100 and 350. All three checkpoints
reproduced the frozen arrays and the next optimizer and parameter update byte for byte.

| Plan            | GPU 0 live MiB, init / step 350 / restore | JAX peak MiB, GPU 0 / GPUs 1–7 | Driver peak MiB, GPU 0 / GPUs 1–7 | Save / restore seconds |
| --------------- | ----------------------------------------: | -----------------------------: | --------------------------------: | ---------------------: |
| Full            |                        7.29 / 7.30 / 7.46 |                  839.4 / 263.6 |                     2,863 / 2,077 |            0.60 / 0.10 |
| Frozen backbone |                        1.36 / 1.36 / 1.21 |                   177.5 / 65.3 |                     1,819 / 1,553 |            0.32 / 0.03 |
| LoRA            |                        1.99 / 2.00 / 1.79 |                  530.1 / 257.9 |                     2,599 / 1,753 |            0.55 / 0.08 |

The JAX figures use allocator statistics on each device. The driver figures use 100 ms `nvidia-smi` samples and can miss
shorter peaks. The highest reading occurred on GPU 0 in each mode. Explicit placement corrected the initial distribution
of the moments. The worst-rank JAX high-water mark was the same to 0.1 MiB with either initialization strategy.

## Single-GPU batch capacity

Each entry is the largest BF16 batch observed to complete three AdamW updates in a fresh process. In every cell the next
eight-example increment failed with a CUDA allocator out-of-memory error. The sweep used a 90% JAX memory limit and one
H100 per trial. Each resolution used a freshly initialized backbone of the corresponding shape.

| Input     | Tokens including class token | Plan            | On-demand allocator growth | 90% pool preallocated |
| --------- | ---------------------------: | --------------- | -------------------------: | --------------------: |
| 56 × 56   |                          197 | Full            |                      6,912 |                21,496 |
| 56 × 56   |                          197 | Frozen backbone |                     32,032 |                71,136 |
| 56 × 56   |                          197 | LoRA            |                      6,912 |                22,008 |
| 112 × 112 |                          785 | Full            |                        784 |                 1,896 |
| 112 × 112 |                          785 | Frozen backbone |                      4,352 |                 4,984 |
| 112 × 112 |                          785 | LoRA            |                        776 |                 1,928 |

At batch 64, two fresh full-training processes on the same physical H100 reached driver peaks of 1,683 MiB with
on-demand growth and 73,627 MiB with preallocation. Their JAX allocator peaks were 839 and 759 MiB respectively.
Reserving the pool gave the larger batches room for contiguous allocations, at a substantial cost to capacity available
to other processes. Recheck the boundary when the image size, model, attention kernel or allocator settings change.

## Held-out performance and low precision

The table reports mean test cross-entropy and accuracy over three training seeds on one H100. Each seed uses the same
minibatches and initialization across dtypes. At 1,500 steps each run has drawn 96,000 examples. The common starting
backbone scored 53.04% on the test split.

| Training        | Compute  | Loss at 250 | Loss at 1,500 | Accuracy at 1,500 | Accuracy range across seeds |
| --------------- | -------- | ----------: | ------------: | ----------------: | --------------------------: |
| Full            | float32  |      0.8952 |        0.6107 |            77.76% |                77.09–78.36% |
| Full            | bfloat16 |      0.8997 |        0.6023 |            78.09% |                77.08–79.39% |
| Full            | float16  |      0.8968 |        0.6108 |            77.88% |                76.71–79.33% |
| Frozen backbone | float32  |      1.1090 |        1.0786 |            59.19% |                59.06–59.43% |
| Frozen backbone | bfloat16 |      1.1092 |        1.0788 |            59.12% |                58.92–59.42% |
| Frozen backbone | float16  |      1.1090 |        1.0787 |            59.17% |                59.01–59.43% |
| LoRA            | float32  |      1.0092 |        0.7932 |            69.46% |                68.73–69.91% |
| LoRA            | bfloat16 |      1.0093 |        0.7845 |            69.92% |                69.77–70.02% |
| LoRA            | float16  |      1.0092 |        0.7849 |            69.86% |                69.73–69.94% |

All nine FP16 vision runs applied all 1,500 updates with dynamic loss scaling initialized at 32,768. Across the three
training modes, BF16 mean accuracy was within 0.46 percentage points of float32. Individual full-training seeds differed
by as much as 2.30 points between those dtypes.

On a fixed real minibatch, multiplying the FP16 loss by 128 before differentiation recovered three gradient entries that
had rounded to zero in full training at initialization and four after 1,500 steps, out of more than 624,000 nonzero
scaled entries. The frozen readout and LoRA checks recovered zero entries on the same batch, including after both LoRA
factors had trained.

Two H100s also ran a deliberate overflow check with the same real minibatch and an initial loss scale of 16,777,216.
Full training and LoRA each rejected six attempts before accepting the update at 262,144. The frozen readout rejected
five and accepted at 524,288. Every rejected attempt preserved the byte-level digest of both the trainable weights and
optimizer state.

### Audio, language, tabular and time-series checks

Each additional checkpoint was pretrained for 160 updates on a fixed one-third of the training rows. Two downstream
seeds used the remaining training rows for 120 attempted updates in each mode and dtype. The values in each cell follow
the order **full / frozen readout / LoRA**. Peak memory is the single-GPU JAX allocator peak through training, including
model initialization on the GPU.

| Backbone and task                   | Held-out examples |         BF16 accuracy |       BF16 peak MiB | FP16 rejected updates, both seeds |
| ----------------------------------- | ----------------: | --------------------: | ------------------: | --------------------------------: |
| AST, spoken digits                  |             2,200 | 85.6% / 74.6% / 82.7% |     641 / 151 / 385 |                         3 / 0 / 2 |
| Text encoder, SMS spam              |             1,032 | 96.9% / 97.1% / 97.2% |     147 / 149 / 149 |                         0 / 0 / 0 |
| TabPFN, activity classification     |             2,947 | 49.1% / 44.7% / 47.2% | 1,281 / 193 / 1,408 |                       16 / 2 / 16 |
| T0 encoder, activity classification |             2,947 | 57.3% / 49.8% / 57.7% |     641 / 177 / 481 |                         0 / 0 / 0 |

AST used the supplied MFCC frames and the published speaker split. The text encoder used up to 96 UTF-8 bytes per
message from a fixed 80/20 split after deduplication.
[UCI Spoken Arabic Digit](https://archive.ics.uci.edu/dataset/195/spoken+arabic+digit),
[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

The two activity models use the published subject-disjoint training and test sets. TabPFN receives the first 32
engineered features, 32 labeled training rows and eight query rows with their labels withheld. The T0 classifier pools
encoder features from three body-acceleration channels over 128 time samples.
[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

For the tabular probe, the external readout maps TabPFN's class logits. The T0 full-training plan updates the
classification readout and encoder, leaving the unused forecasting decoder out of the optimizer.

### One versus two GPUs

Each check takes one AdamW update from the same pretrained weights, with the same global batch and per-example keys, on
one and two H100s. The table gives the largest relative L2 distance between the parameter updates across full,
frozen-backbone and LoRA training. For each dtype it uses the one-GPU update norm as the denominator. The largest
absolute forward-loss difference across all 24 comparisons was 1.2e-7.

| Model        | Float32 update distance | BF16 update distance | Mode with largest BF16 difference |
| ------------ | ----------------------: | -------------------: | --------------------------------- |
| AST          |                0.00121% |               2.195% | Full                              |
| Text encoder |                0.00113% |               3.419% | LoRA                              |
| TabPFN       |                0.00037% |               1.148% | LoRA                              |
| T0 encoder   |                0.00028% |               4.859% | Frozen backbone                   |

For the frozen T0 encoder, one of the 390 readout gradients changed sign between one and two GPUs in BF16. Its magnitude
was at most 0.000031. AdamW's first update amplified this small difference. Keeping the same BF16 encoder and computing
the readout in float32 removed the sign change and reduced the relative update distance from 4.859% to 0.000072% on that
batch. The forward losses matched in both configurations.

### Loss-scale choice and rejected batches

The default FP16 runs consumed the next data batch after a rejected update. Two controlled reruns used either a lower
initial dynamic scale or retried the same minibatch until the update committed. The table gives mean held-out
cross-entropy over two seeds. The lower initial scales were 4,096 for AST and 128 for TabPFN. Both eliminated rejections
in these runs.

| Task and plan | Float32 | FP16, advance on rejection | FP16, lower initial scale | FP16, retry same batch |
| ------------- | ------: | -------------------------: | ------------------------: | ---------------------: |
| AST full      |  0.4380 |                     0.4967 |                    0.4792 |                 0.4655 |
| AST LoRA      |  0.5321 |                     0.5335 |                    0.5320 |                 0.5320 |
| TabPFN full   |  1.0553 |                     1.0564 |                    1.0874 |                 1.0545 |
| TabPFN LoRA   |  1.0968 |                     1.0652 |                    1.0812 |                 1.0870 |

Record accepted updates alongside attempted batches when comparing precision policies. Removing the skips improved the
full AST score. The lowest TabPFN LoRA loss in this short run occurred with the original scale and batch policy.

## Reproduction

Download the four Fashion-MNIST IDX gzip files from the dataset repository into one directory and check their published
digests. Install both source checkouts in the same CUDA-enabled environment. Run the following commands from the
Meristax checkout, setting `data` to the directory containing the files.

```bash
export JAX_PLATFORMS=cuda,cpu JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.90

CUDA_VISIBLE_DEVICES=0 python benchmarks/adamw_training.py --data "$data" \
    --mode full --dtype float32 --seed 44 --batch 64 --steps 300 --write-base fashion-base
CUDA_VISIBLE_DEVICES=0 python benchmarks/adamw_training.py --data "$data" --base fashion-base \
    --mode lora --dtype float16 --seed 1 --steps 1500 --evaluate --gradient-check
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python benchmarks/adamw_training.py --data "$data" --base fashion-base \
    --mode full --devices 8 --batch 256 --steps 350 --checkpoint --prefetch
```

The checkpoint pairs Meristax safetensors with an Auxinax array-state checkpoint using the weights' SHA-256 digest.
Restore reconstructs the model, moments, loss scaler and batch cursor. Replay checks every trainable parameter and
optimizer-state leaf against uninterrupted training after the next update.
