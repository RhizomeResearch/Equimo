"""Measure one compiled fine-tuning workload with replicated weights and a sharded batch.

Run each configuration in a fresh process. PYTHONPATH selects the source revision.
"""

import argparse
import json
import statistics
import time
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.sharding import AxisType, NamedSharding, PartitionSpec

import meristax.finetune as mxft
from meristax.audio.models import AudioSpectrogramTransformer
from meristax.language.models import TextTransformerEncoder
from meristax.tabular.models import TabPFN
from meristax.timeseries.models import T0
from meristax.vision.models import VisionTransformer


def workload(name, batch):
    key, data_key = jr.split(jr.key(17))
    if name == "vision":
        return (
            VisionTransformer(
                img_size=224,
                patch_size=16,
                in_channels=3,
                dim=384,
                depths=[6],
                num_heads=6,
                num_classes=32,
                key=key,
            ),
            (jr.normal(data_key, (batch, 3, 224, 224)),),
            {},
        )
    if name == "audio":
        return (
            AudioSpectrogramTransformer(
                input_fdim=64,
                input_tdim=256,
                patch_size=16,
                fstride=16,
                tstride=16,
                dim=256,
                depths=[4],
                num_heads=4,
                num_classes=32,
                key=key,
            ),
            (jr.normal(data_key, (batch, 256, 64)),),
            {},
        )
    if name == "language":
        return (
            TextTransformerEncoder(
                dim=256,
                depth=4,
                num_heads=4,
                vocab_size=4096,
                mlp_ratio=4.0,
                key=key,
            ),
            (
                jr.randint(data_key, (batch, 256), 0, 4096),
                jnp.zeros((batch, 256), bool),
            ),
            {},
        )
    if name == "tabular":
        model = TabPFN(
            num_classes=4,
            dim=64,
            depths=(1, 1, 2),
            num_heads=(2, 2, 2),
            num_inducing_points=8,
            feature_group_size=2,
            num_cls_tokens=1,
            num_kv_heads_test=1,
            decoder_head_dim=32,
            decoder_num_heads=2,
            mlp_ratio=2.0,
            key=key,
        )
        return (
            model,
            (
                jr.normal(data_key, (batch, 128, 16)),
                jr.randint(jr.fold_in(data_key, 1), (batch, 128), 0, 4),
            ),
            {"n_train": 96},
        )
    model = T0(
        embed_dim=128,
        num_layers=4,
        num_heads=4,
        mlp_hidden_dim=512,
        patch_size=16,
        group_every_n=2,
        key=key,
    )
    shape = (batch, 4, 256)
    return (
        model,
        (
            jr.normal(data_key, shape),
            jnp.zeros(shape, jnp.int8),
            jnp.zeros(shape, jnp.int32),
            jnp.zeros(shape, jnp.int32),
        ),
        {},
    )


class Regression(eqx.Module):
    backbone: eqx.Module
    head: eqx.nn.Linear

    def __call__(self, args, key, kwargs):
        values = self.backbone(*args, key=key, inference=False, **kwargs)
        return self.head(values.reshape(-1, values.shape[-1]).mean(axis=0))


def prepare(args):
    model, inputs, kwargs = workload(args.model, args.batch)
    sample = jax.tree.map(lambda x: x[0], inputs)
    output = eqx.filter_eval_shape(
        lambda m: m(*sample, key=jr.key(9), inference=False, **kwargs), model
    )
    adapters = {
        "lora": (mxft.apply_lora, mxft.LoRAConfig),
        "adalora": (mxft.apply_adalora, mxft.AdaLoRAConfig),
        "randlora": (mxft.apply_randlora, mxft.RandLoRAConfig),
    }
    if args.mode in adapters:
        apply, config = adapters[args.mode]
        model = apply(
            model,
            config(rank=8, target=mxft.TargetSpec(predicate=mxft.is_linear)),
            key=jr.key(33),
        )
    model = Regression(model, eqx.nn.Linear(output.shape[-1], 1, key=jr.key(19)))
    if args.mode == "head":
        # Modality models may have their own heads. Freeze the entire backbone for this case.
        spec = mxft.TrainableSpec(
            mode="surgical",
            target=mxft.TargetSpec(include=("head.*",)),
            train_head=False,
        )
    elif args.mode == "full":
        spec = mxft.TrainableSpec(mode="full")
    else:
        spec = mxft.TrainableSpec(mode="peft", train_head=True)
    start = time.perf_counter()
    plan = mxft.prepare_finetune(model, trainable=spec)
    setup_ms = 1000 * (time.perf_counter() - start)
    return plan, inputs, kwargs, setup_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("vision", "audio", "language", "tabular", "timeseries"),
        required=True,
    )
    parser.add_argument(
        "--mode", choices=("full", "head", "lora", "adalora", "randlora"), required=True
    )
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument(
        "--donate",
        action="store_true",
        help="Reuse trainable buffers for the next update.",
    )
    args = parser.parse_args()
    if args.devices < 1 or args.batch < 1 or args.batch % args.devices:
        parser.error("batch must be a positive multiple of the device count")
    if args.steps < 1:
        parser.error("steps must be positive")
    mesh = jax.make_mesh((args.devices,), ("data",), axis_types=(AxisType.Auto,))
    batch_shard = NamedSharding(mesh, PartitionSpec("data"))
    replica = NamedSharding(mesh, PartitionSpec())
    # Keep model initialization out of the GPU allocator peak.
    with jax.default_device(jax.devices("cpu")[0]):
        plan, inputs, kwargs, setup_ms = prepare(args)
    dtype = jnp.dtype(args.dtype)

    def compute(x):
        return x.astype(dtype) if eqx.is_inexact_array(x) else x

    @partial(eqx.filter_jit, donate="all-except-first" if args.donate else "none")
    def step(data, params):
        frozen, inputs, keys, targets = data

        def objective(p):
            network = eqx.combine(jax.tree.map(compute, p), frozen)
            pred = jax.vmap(lambda x, k: network(x, k, kwargs))(inputs, keys)
            return jnp.mean((pred.astype(jnp.float32) - targets) ** 2)

        loss, grad = eqx.filter_value_and_grad(objective)(params)
        return eqx.apply_updates(params, jax.tree.map(lambda x: -0.001 * x, grad)), loss

    def place(x):
        return jax.device_put(x, replica) if eqx.is_array(x) else x

    params = jax.tree.map(place, plan.trainable)
    frozen = jax.tree.map(lambda x: place(compute(x)), plan.frozen)
    batch = jax.tree.map(lambda x: jax.device_put(compute(x), batch_shard), inputs)
    targets = jax.device_put(jr.normal(jr.key(20), (args.batch, 1)), batch_shard)
    keys = jax.device_put(
        jr.split(jr.key(21), (args.steps + 3, args.batch)),
        NamedSharding(mesh, PartitionSpec(None, "data")),
    )
    start = time.perf_counter()
    compiled = step.lower((frozen, batch, keys[0], targets), params).compile()
    compile_s = time.perf_counter() - start
    times, losses = [], []
    for i in range(args.steps + 3):
        k = jax.block_until_ready(keys[i])
        start = time.perf_counter()
        params, loss = jax.block_until_ready(
            compiled((frozen, batch, k, targets), params)
        )
        if i >= 3:
            times.append(time.perf_counter() - start)
        losses.append(float(loss))
    if not np.all(np.isfinite(losses)):
        raise ValueError(f"Nonfinite training loss: {losses}")
    print(
        json.dumps(
            dict(
                **vars(args),
                gpu=jax.devices()[0].device_kind,
                setup_ms=setup_ms,
                compile_s=compile_s,
                examples_s=args.batch / statistics.median(times),
                peak_bytes=(jax.devices()[0].memory_stats() or {}).get(
                    "peak_bytes_in_use"
                ),
                temporary_bytes=compiled.compiled.memory_analysis().temp_size_in_bytes,
                trainable=plan.report.trainable_params,
                losses=losses,
            )
        )
    )


if __name__ == "__main__":
    main()
