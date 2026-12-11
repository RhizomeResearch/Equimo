"""Measure fine-tuning with Auxinax 3, Fashion-MNIST IDX files and replicated AdamW."""

import argparse
import gc
import gzip
import hashlib
import json
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import auxinax
import auxinax.finetune as axft
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from jax.sharding import AxisType, NamedSharding, PartitionSpec

import meristax.finetune as mxft
from meristax.serialization import load_weights, save_model
from meristax.vision.models import VisionTransformer

CHECKPOINT_LIMITS = axft.ArrayCheckpointLimits(
    max_manifest_bytes=128 << 20,
    max_arrays=20000,
    max_shards=100000,
    max_array_bytes=2 << 30,
    max_total_bytes=12 << 30,
)


def dataset(root, split):
    def read(kind, offset):
        with gzip.open(root / f"{split}-{kind}-ubyte.gz", "rb") as stream:
            return np.frombuffer(stream.read(), dtype=np.uint8, offset=offset)

    return read("images-idx3", 16).reshape(-1, 1, 28, 28), read("labels-idx1", 8)


def prepare_batch(images, labels, indices, *, flip=None):
    batch = images[indices].astype(np.float32)
    if flip is not None:
        batch[flip] = batch[flip, :, :, ::-1]
    batch *= 1.0 / 127.5
    batch -= 1.0
    return batch, labels[indices].astype(np.int32)


def training_batches(make_batch, count, prefetch):
    if not prefetch:
        yield from map(make_batch, range(count))
        return
    with ThreadPoolExecutor(max_workers=1) as producer:
        pending = producer.submit(make_batch, 0)
        for index in range(count):
            batch = pending.result()
            if index + 1 < count:
                pending = producer.submit(make_batch, index + 1)
            yield batch


def tree_digest(tree):
    digest = hashlib.sha256()
    for array in jax.tree.leaves(tree):
        digest.update(np.asarray(array).tobytes())
    return digest.hexdigest()


def memory(devices):
    observed_at = time.time()
    readings = []
    for device in devices:
        stats = device.memory_stats() or {}
        readings.append(
            {"unix_time": observed_at}
            | {
                k: stats.get(k)
                for k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")
            }
        )
    return readings


def gradient_underflow(loss, params, batch):
    """Count zeros recovered by scaling the same FP16 backward pass."""

    @eqx.filter_jit
    @eqx.filter_grad
    def scaled_loss(params, data, scale):
        return loss(params, *data) * scale

    plain = scaled_loss(params, batch, jnp.float32(1))
    scaled = scaled_loss(params, batch, jnp.float32(128))
    nonzero = recovered = 0
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(scaled), strict=True):
        a, b = np.asarray(a), np.asarray(b)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("nonfinite gradient in the loss-scale comparison")
        nonzero += np.count_nonzero(b)
        recovered += np.count_nonzero((a == 0) & (b != 0))
    return {"nonzero_scaled": int(nonzero), "zeros_recovered": int(recovered)}


def build_plan(args):
    config = {
        "img_size": args.size,
        "patch_size": 4,
        "in_channels": 1,
        "dim": 128,
        "depths": [3],
        "num_heads": 4,
        "num_classes": 10,
    }
    with jax.default_device(jax.devices("cpu")[0]):
        model = VisionTransformer(**config, key=jr.key(43))
        if args.base:
            model = load_weights(model, path=args.base, inference_mode=False)
        if args.mode == "lora":
            model = mxft.apply_lora(
                model,
                mxft.LoRAConfig(
                    rank=8,
                    target=mxft.TargetSpec(
                        predicate=mxft.is_linear, exclude=("head.*",)
                    ),
                ),
                key=jr.key(args.seed),
            )
        spec = mxft.TrainableSpec(
            mode={"full": "full", "head": "head", "lora": "peft"}[args.mode]
        )
        plan = mxft.prepare_finetune(model, trainable=spec)
        precision = (
            axft.PrecisionConfig(loss_scale="dynamic", static_loss_scale=32768.0)
            if args.dtype == "float16"
            else axft.PrecisionConfig()
        )
        optim = axft.adamw_from_plan(
            plan,
            total_steps=args.steps,
            base_lr=3e-4,
            precision=precision,
            weight_decay=0.01,
            schedule="constant",
        )
    return config, plan, precision, optim


def compute_dtype(x, dtype):
    return x.astype(dtype) if eqx.is_inexact_array(x) else x


def training_functions(size, dtype, optim):
    def scores(p, f, x, key, inference):
        model = eqx.combine(jax.tree.map(lambda x: compute_dtype(x, dtype), p), f)
        x = jax.image.resize(
            x.astype(dtype), (x.shape[0], 1, size, size), method="nearest"
        )
        return jax.vmap(lambda im, k: model(im, key=k, inference=inference))(
            x, jr.split(key, x.shape[0])
        ).astype(jnp.float32)

    def loss(p, f, x, y, key):
        return optax.softmax_cross_entropy_with_integer_labels(
            scores(p, f, x, key, False), y
        ).mean()

    if dtype == jnp.float16:
        scaled = axft.make_loss_scaled_master_update_step(loss, optim)

    @partial(eqx.filter_jit, donate="all-except-first")
    def step(data, training):
        f, x, y, key = data
        p, state, scale = training
        if dtype == jnp.float16:
            # Cast inside the objective. The float32 visible tree already owns the master buffers.
            p, _, state, scale, value, accepted = scaled(
                p, None, state, scale, f, x, y, key
            )
        else:
            value, grad = eqx.filter_value_and_grad(loss)(p, f, x, y, key)
            updates, state, status = optim.update_with_status(grad, state, p)
            p = auxinax.apply_updates(p, updates, stochastic=False)
            accepted = status.update_applied
        return (p, state, scale), value, accepted

    @eqx.filter_jit
    def evaluate(p, f, x, y, valid):
        logits = scores(p, f, x, jr.key(0), True)
        losses = optax.softmax_cross_entropy_with_integer_labels(logits, y)
        return losses.sum(where=valid), (
            (jnp.argmax(logits, axis=1) == y) & valid
        ).sum()

    return loss, step, evaluate


def heldout_metrics(evaluate, params, frozen, test_x, test_y, shard):
    losses, correct = 0.0, 0
    replicas = len(shard.device_set)
    batch_size = ((80 + replicas - 1) // replicas) * replicas
    for start in range(0, len(test_y), batch_size):
        indices = np.arange(start, start + batch_size)
        x, y = prepare_batch(test_x, test_y, indices.clip(max=len(test_y) - 1))
        batch_loss, batch_correct = evaluate(
            params,
            frozen,
            jax.device_put(x, shard),
            jax.device_put(y, shard),
            jax.device_put(indices < len(test_y), shard),
        )
        losses += float(batch_loss)
        correct += int(batch_correct)
    return {"test_loss": losses / len(test_y), "test_accuracy": correct / len(test_y)}


def save_checkpoint(root, training, frozen, config, optim, args):
    params, state, scale = training
    save_model(root / "model", eqx.combine(params, frozen), config)
    with (root / "model" / "model.safetensors").open("rb") as stream:
        identifier = hashlib.file_digest(stream, "sha256").hexdigest()
    checkpoint = axft.make_state_checkpoint(
        optim,
        state,
        model_checkpoint_id=identifier,
        loss_scale=scale,
        metadata={"batch_cursor": args.steps, "seed": args.seed},
    )
    axft.save_array_state_checkpoint(
        root / "optimizer", checkpoint, limits=CHECKPOINT_LIMITS
    )

    def abstract(x):
        return (
            jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding)
            if eqx.is_array(x)
            else x
        )

    template = axft.make_state_checkpoint(
        optim,
        jax.tree.map(abstract, state),
        model_checkpoint_id=identifier,
        loss_scale=jax.tree.map(abstract, scale),
    )
    return identifier, template


def restore_checkpoint(root, plan, cast, replica, optim, identifier, template):
    model_template = eqx.filter_eval_shape(
        lambda p, f: eqx.combine(p, jax.tree.map(cast, f)), plan.trainable, plan.frozen
    )
    model = load_weights(
        model_template, path=root / "model", inference_mode=False, device=replica
    )
    trainable_mask = jax.tree.map(
        eqx.is_array, plan.trainable, is_leaf=lambda x: x is None
    )
    params, frozen = eqx.partition(model, trainable_mask)
    checkpoint = axft.load_array_state_checkpoint(
        root / "optimizer",
        optim,
        template=template,
        model_checkpoint_id=identifier,
        limits=CHECKPOINT_LIMITS,
    )
    training = (params, checkpoint.state, checkpoint.loss_scale)
    jax.block_until_ready((training, frozen))
    return training, frozen, checkpoint.metadata


def run(args):
    if min(args.steps, args.batch, args.devices) < 1:
        raise ValueError("steps, batch and devices must be positive")
    if args.gradient_check and args.dtype != "float16":
        raise ValueError("the gradient underflow check requires float16")
    devices = jax.devices()[: args.devices]
    if len(devices) != args.devices or args.batch % args.devices:
        raise ValueError(
            "the global batch must divide evenly over the requested available devices"
        )
    mesh = jax.make_mesh(
        (len(devices),), ("data",), devices=devices, axis_types=(AxisType.Auto,)
    )
    replica = NamedSharding(mesh, PartitionSpec())
    shard = NamedSharding(mesh, PartitionSpec("data"))
    dtype = jnp.dtype(args.dtype)
    train_x, train_y = dataset(args.data, "train")
    # Keep backbone pretraining examples disjoint from downstream fine-tuning.
    partition = slice(0, 12000) if args.write_base else slice(12000, None)
    train_x, train_y = train_x[partition], train_y[partition]
    config, plan, precision, optim = build_plan(args)

    cast = partial(compute_dtype, dtype=dtype)

    def place(x):
        return jax.device_put(x, replica) if eqx.is_array(x) else x

    params = jax.tree.map(place, plan.trainable)
    frozen = jax.tree.map(lambda x: place(cast(x)), plan.frozen)
    # Adam creates zero moments from shapes. Give those new arrays the model's placement.
    state = jax.jit(optim.init, out_shardings=replica)(params)
    scale = jax.tree.map(place, axft.init_loss_scale_state(precision))
    jax.block_until_ready((params, frozen, state, scale))
    snapshots = {"init": memory(devices)}

    loss, step, evaluate = training_functions(args.size, dtype, optim)

    def minibatch(index, seed):
        rng = np.random.default_rng([seed, index])
        indices = rng.integers(len(train_y), size=args.batch)
        x, y = prepare_batch(
            train_x, train_y, indices, flip=rng.random(args.batch) < 0.5
        )
        return (
            frozen,
            jax.device_put(x, shard),
            jax.device_put(y, shard),
            jax.device_put(jr.key(index), replica),
        )

    def advance(i, training, seed):
        return jax.block_until_ready(step(minibatch(i, seed), training))

    training = (params, state, scale)
    underflow = {}
    if args.gradient_check:
        underflow["initial"] = gradient_underflow(loss, params, minibatch(0, args.seed))
    state_bytes = sum(a.nbytes for a in jax.tree.leaves(state))
    del params, state, scale
    durations, skips, scales = [], 0, []
    first_loss = None
    batches = training_batches(
        partial(minibatch, seed=args.seed), args.steps, args.prefetch
    )
    warmup = min(5, args.steps - 1)
    start = timed_start = time.perf_counter()
    for i, batch in enumerate(batches):
        training, value, accepted = jax.block_until_ready(step(batch, training))
        del batch
        durations.append(time.perf_counter() - start)
        if i == 0:
            first_loss = float(value)
        if not np.isfinite(float(value)):
            raise ValueError("nonfinite forward loss")
        skips += int(not bool(accepted))
        if training[2] is not None:
            scales.append(float(training[2].loss_scale))
        if i + 1 in {1, 10, 100, args.steps}:
            snapshots[str(i + 1)] = memory(devices)
        start = time.perf_counter()
        if i + 1 == warmup:
            timed_start = start
    elapsed = time.perf_counter() - timed_start
    if args.gradient_check:
        underflow["trained"] = gradient_underflow(
            loss, training[0], minibatch(0, args.seed)
        )
    if args.write_base:
        save_model(args.write_base, eqx.combine(training[0], frozen), config)
    metrics = (
        heldout_metrics(
            evaluate, training[0], frozen, *dataset(args.data, "t10k"), shard
        )
        if args.evaluate
        else {}
    )
    checkpoint_stats = {}
    if args.checkpoint:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            started = time.perf_counter()
            identifier, template = save_checkpoint(
                root, training, frozen, config, optim, args
            )
            checkpoint_stats["save_s"] = time.perf_counter() - started
            snapshots["saved"] = memory(devices)
            expected, _, _ = advance(args.steps, training, args.seed)
            expected_digest = tree_digest(expected)
            frozen_digest = tree_digest(eqx.filter(frozen, eqx.is_array))
            del expected, training, frozen
            gc.collect()
            started = time.perf_counter()
            training, frozen, cursor = restore_checkpoint(
                root, plan, cast, replica, optim, identifier, template
            )
            checkpoint_stats["restore_s"] = time.perf_counter() - started
            snapshots["restored"] = memory(devices)
            if tree_digest(eqx.filter(frozen, eqx.is_array)) != frozen_digest:
                raise ValueError("the restored backbone changed a frozen array")
            training, _, _ = advance(cursor["batch_cursor"], training, cursor["seed"])
            if tree_digest(training) != expected_digest:
                raise ValueError(
                    "restored parameters or optimizer state diverged on the next batch"
                )
            checkpoint_stats["next_update_sha256"] = expected_digest
            snapshots["resumed"] = memory(devices)
    timed = durations[warmup:]
    return dict(
        model=config,
        device_kind=devices[0].device_kind,
        trainable=plan.report.trainable_params,
        mode=args.mode,
        dtype=args.dtype,
        seed=args.seed,
        devices=len(devices),
        batch=args.batch,
        prefetch=args.prefetch,
        steps=args.steps,
        median_ms=statistics.median(timed) * 1000,
        p95_ms=float(np.percentile(timed, 95)) * 1000,
        examples_s=len(timed) * args.batch / elapsed,
        step_examples_s=len(timed) * args.batch / sum(timed),
        skips=skips,
        first_loss=first_loss,
        last_loss=float(value),
        gradient_underflow=underflow,
        loss_scale_range=[min(scales), max(scales)] if scales else None,
        initial_step_s=durations[0],
        optimizer_bytes=state_bytes,
        checkpoint=checkpoint_stats,
        memory=snapshots,
        **metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "head", "lora"), default="full")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float32", "float16"), default="bfloat16"
    )
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--size", type=int, default=56)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--write-base", type=Path)
    parser.add_argument(
        "--prefetch", action="store_true", help="Prepare and transfer one batch ahead."
    )
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--gradient-check", action="store_true")
    print(json.dumps(run(parser.parse_args())))
