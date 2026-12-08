"""Unit tests for DEQ components in ``meristax.core.implicit``.

Structured by concern:

* Registry resolution (name → class, unknown raises).
* Injector behavior (each concrete class against its formula, init semantics).
* Stabilizer behavior (identity / projection / damping edge cases).
* Strategy behavior — **critical**: verifies injection call counts, i.e. the
  property that caught a real bug in the original ``StandardLayerApply``
  (where the fuser was invoked once per inner block, causing 9-fold input
  injection per Picard iteration for a 9-block ConvNeXt stage).
* DEQCell: prepare-once / call-many invariant.
* DEQBlock: aux keys, fixed-point residual, gradient flow, JIT.
* ``_init_z0``: all modes plus shape-mismatch and broadcasting edge cases.
"""

import inspect

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jaxtyping import PRNGKeyArray

from meristax.core.implicit._base import AbstractInjector
from meristax.core.implicit.deq import DEQBlock, DEQCell, _init_z0
from meristax.core.implicit.injectors import (
    Add,
    FiLM,
    Gated,
    PreNormAdd,
    ProjAdd,
    get_injector,
)
from meristax.core.implicit.stabilizers import (
    Damped,
    DampedProject,
    GroupNormProject,
    Identity,
    get_stabilizer,
)
from meristax.core.implicit.strategies import (
    EntryInjection,
    PerBlockInjection,
    ScheduledInjection,
    get_strategy,
)
from support.jaxpr import assert_prng_free_jaxpr


KEY = jr.PRNGKey(0)
DIM = 8
H = W = 8


class TinyBlock(eqx.Module):
    """Near-identity test block: ``x + 1e-3 · Conv(x)``.

    The tiny residual scale keeps any DEQ built from these blocks contractive,
    so the fixed-point solver converges quickly regardless of the injector or
    stabilizer combination under test.
    """

    conv: eqx.nn.Conv2d

    def __init__(
        self,
        *,
        dim: int | None = None,
        in_channels: int | None = None,
        out_channels: int | None = None,
        key: PRNGKeyArray,
        **_,
    ):
        d = dim if dim is not None else (in_channels or out_channels)
        self.conv = eqx.nn.Conv2d(d, d, kernel_size=3, padding=1, key=key)

    def __call__(self, x, *, inference=False, key=None, **_):
        return x + 1e-3 * self.conv(x)


def _zx(dim=DIM, h=H, w=W, key=KEY):
    """Return a pair ``(z, x)`` of independent Gaussian tensors."""
    k_x, k_z = jr.split(key)
    return jr.normal(k_z, (dim, h, w)), jr.normal(k_x, (dim, h, w))


@pytest.mark.parametrize(
    "get, table, unknown",
    [
        (
            get_injector,
            {
                "add": Add,
                "proj_add": ProjAdd,
                "prenorm_add": PreNormAdd,
                "gated": Gated,
                "film": FiLM,
            },
            "unknown injector",
        ),
        (
            get_stabilizer,
            {
                "identity": Identity,
                "projected": GroupNormProject,
                "damped": Damped,
                "damped_projected": DampedProject,
            },
            "unknown stabilizer",
        ),
        (
            get_strategy,
            {
                "entry": EntryInjection,
                "per_block": PerBlockInjection,
                "scheduled": ScheduledInjection,
            },
            "unknown strategy",
        ),
    ],
    ids=("injector", "stabilizer", "strategy"),
)
def test_registries_resolve_builtin_names(get, table, unknown):
    for name, cls in table.items():
        assert get(name) is cls
        assert get(cls) is cls
    with pytest.raises(ValueError, match=unknown):
        get("__nonexistent__")


def test_injector_signatures_use_channel_vocabulary():
    for injector_cls in (ProjAdd, PreNormAdd, FiLM):
        parameters = inspect.signature(injector_cls).parameters

        assert "in_channels" in parameters
        assert "out_channels" in parameters
        assert "dim" not in parameters

    gated_parameters = inspect.signature(Gated).parameters
    assert "channels" in gated_parameters
    assert "dim" not in gated_parameters


def test_injector_add_is_exact_sum():
    inj = Add()
    z, x = _zx()
    x_ctx = inj.prepare(x, KEY)
    assert jnp.allclose(inj(z, x_ctx, key=KEY), z + x)


def _conv1x1(conv, x):
    weight = np.asarray(conv.weight, np.float64)[:, :, 0, 0]
    out = np.einsum("oc,chw->ohw", weight, np.asarray(x, np.float64))
    return out + np.asarray(conv.bias, np.float64)


def _layer_norm_2d(z, eps=1e-6):
    z = np.asarray(z, np.float64)
    mean = z.mean(axis=0, keepdims=True)
    var = ((z - mean) ** 2).mean(axis=0, keepdims=True)
    return (z - mean) / np.sqrt(var + eps)


@pytest.mark.parametrize("injector_cls", [ProjAdd, PreNormAdd, FiLM])
def test_projection_injectors_follow_their_formulas_across_channel_counts(
    injector_cls,
):
    in_channels = 4
    inj = injector_cls(in_channels=in_channels, out_channels=DIM, key=KEY)
    z = jr.normal(jr.PRNGKey(1), (DIM, H, W))
    x = jr.normal(jr.PRNGKey(2), (in_channels, H, W))

    x_ctx = inj.prepare(x, KEY)
    out = inj(z, x_ctx, key=KEY)

    if injector_cls is ProjAdd:
        expected = np.asarray(z) + _conv1x1(inj.proj, x)
    elif injector_cls is PreNormAdd:
        expected = _layer_norm_2d(z) + _conv1x1(inj.proj, x)
    else:
        # FiLM zero-initializes the γ projection, so modulation is trivial at init.
        gamma, _ = x_ctx
        np.testing.assert_array_equal(gamma, 0)
        expected = _layer_norm_2d(z) + _conv1x1(inj.beta_proj, x)
    assert out.shape == z.shape
    np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)


def test_injector_gated_init_gate_sets_the_convex_mix():
    """``init_gate=0.5`` gives a damped Picard step; ``≈1`` gives pure injection."""
    z, x = _zx()
    balanced = Gated(channels=DIM, init_gate=0.5, key=KEY)
    assert jnp.allclose(balanced(z, x, key=KEY), 0.5 * z + 0.5 * x, atol=1e-5)
    forcing = Gated(channels=DIM, init_gate=0.99, key=KEY)
    assert jnp.allclose(forcing(jnp.zeros_like(x), x, key=KEY), 0.99 * x, atol=1e-4)


@pytest.mark.parametrize(
    "build, leaf",
    (
        (lambda: Gated(channels=DIM, init_gate=0.25, key=KEY), "gamma"),
        (lambda: Damped(dim=DIM, init_alpha=0.25, mode="channel"), "alpha_param"),
        (
            lambda: DampedProject(dim=DIM, init_alpha=0.25, mode="channel"),
            "alpha_param",
        ),
    ),
    ids=("gated", "damped", "damped_project"),
)
def test_logit_initialized_modules_build_under_eval_shape(build, leaf):
    """The inverse-sigmoid init is host math, so templates build without tracing."""
    shape = eqx.filter_eval_shape(build)

    assert getattr(shape, leaf).shape == (DIM, 1, 1)
    # sigmoid(logit(0.25)) recovers 0.25, i.e. the stored logit is log(1 / 3).
    assert jnp.allclose(getattr(build(), leaf), jnp.log(0.25 / 0.75))


def test_stabilizer_identity_is_passthrough():
    stab = Identity()
    z_in = jnp.ones((DIM, H, W))
    z_out = jnp.full((DIM, H, W), 7.0)
    assert jnp.allclose(stab(z_in=z_in, z_out=z_out, x_ctx=None, key=KEY), z_out)


@pytest.mark.parametrize("stabilizer_cls", [GroupNormProject, DampedProject])
def test_projecting_stabilizers_bound_large_outputs(stabilizer_cls):
    """GroupNorm projection caps large inputs; ``DampedProject(alpha=1)`` reduces to it."""
    stab = (
        GroupNormProject(dim=DIM)
        if stabilizer_cls is GroupNormProject
        else DampedProject(dim=DIM, init_alpha=1.0, learnable=False)
    )
    z_in = jnp.zeros((DIM, H, W))
    z_out = jr.normal(KEY, (DIM, H, W)) * 100.0
    out = stab(z_in=z_in, z_out=z_out, x_ctx=None, key=KEY)
    assert jnp.all(jnp.isfinite(out))
    # GroupNorm outputs are roughly unit-scale; 100× input magnitude is gone.
    assert jnp.max(jnp.abs(out)) < 20.0


@pytest.mark.parametrize(
    "kwargs, weight_in",
    [
        ({"init_alpha": 0.0, "learnable": False}, 1.0),
        ({"init_alpha": 1.0, "learnable": False}, 0.0),
        ({"init_alpha": 0.5, "learnable": True, "mode": "scalar"}, 0.5),
    ],
    ids=("fixed_zero", "fixed_one", "learnable_half"),
)
def test_stabilizer_damped_mixes_input_and_output(kwargs, weight_in):
    stab = Damped(dim=DIM, **kwargs)
    z_in = jnp.ones((DIM, H, W))
    z_out = jnp.zeros((DIM, H, W))
    assert jnp.allclose(
        stab(z_in=z_in, z_out=z_out, x_ctx=None, key=KEY), weight_in * z_in, atol=1e-4
    )


class _CountingInjector(AbstractInjector):
    """Injector that appends to an external list on every call.

    The list is captured as an ``eqx.Module`` field (static leaf under
    ``jax.tree_util``) so the counter survives being passed through the
    strategy without needing JAX tracing. Tests call the strategy in eager
    mode so Python-side side effects are observable.
    """

    counter: list = eqx.field(static=True)

    def __init__(self, counter: list, **_):
        self.counter = counter

    def __call__(self, z, x_ctx, *, inference=False, key=None):
        self.counter.append(1)
        return z + x_ctx


@pytest.fixture(scope="module")
def counting_blocks():
    return tuple(TinyBlock(dim=DIM, key=jr.PRNGKey(1000 + i)) for i in range(5))


@pytest.mark.parametrize(
    "strategy, expected",
    [
        # Regression guard: a 5-block stack must NOT trigger 5 entry injections.
        (EntryInjection(), 1),
        (PerBlockInjection(), 5),
        (ScheduledInjection(indices=(0,)), 1),
        (ScheduledInjection(indices=(0, 2)), 2),
        (ScheduledInjection(indices=(0, 2, 4)), 3),
        (ScheduledInjection(indices=(5,)), 1),  # post-stack injection
        (ScheduledInjection(indices=(0, 5)), 2),  # entry + post-stack
        # All indices out of range: falls back to entry-only injection.
        (ScheduledInjection(indices=(100, 200)), 1),
    ],
    ids=(
        "entry",
        "per_block",
        "scheduled_0",
        "scheduled_0_2",
        "scheduled_0_2_4",
        "scheduled_post",
        "scheduled_entry_post",
        "scheduled_out_of_range",
    ),
)
def test_strategies_inject_the_expected_number_of_times(
    counting_blocks, strategy, expected
):
    counter: list = []
    z, x = _zx()
    strategy(counting_blocks, z, x, _CountingInjector(counter), inference=True, key=KEY)
    assert len(counter) == expected


def test_scheduled_injection_empty_indices_raises():
    with pytest.raises(ValueError, match="at least one"):
        ScheduledInjection(indices=())


class _PrepareCountingInjector(AbstractInjector):
    """Tracks both ``prepare`` and ``__call__`` invocations."""

    prep_counter: list = eqx.field(static=True)
    call_counter: list = eqx.field(static=True)

    def __init__(self, prep_counter: list, call_counter: list, **_):
        self.prep_counter = prep_counter
        self.call_counter = call_counter

    def prepare(self, x, key):
        self.prep_counter.append(1)
        return x

    def __call__(self, z, x_ctx, *, inference=False, key=None):
        self.call_counter.append(1)
        return z + x_ctx


def test_deqcell_prepare_is_cached_across_iterations():
    """``prepare`` runs once per outer forward; ``__call__`` runs per iteration.

    This codifies the main efficiency win of the redesign: static transforms
    of ``x`` (projections, embeddings) are not recomputed at every Picard step.
    """
    prep: list = []
    call: list = []
    cell = DEQCell(
        channels=DIM,
        depth=2,
        module=TinyBlock,
        module_kwargs={"dim": DIM},
        injector=_PrepareCountingInjector(prep, call),
        stabilizer=Identity(),
        strategy=EntryInjection(),
        key=KEY,
    )
    z, x = _zx()
    ctx = cell.prepare(x, KEY)
    for _ in range(5):
        z = cell(z, ctx, inference=True, key=KEY)
    assert z.shape == x.shape
    assert len(prep) == 1, f"prepare called {len(prep)} times, expected 1"
    assert len(call) == 5, f"call invoked {len(call)} times, expected 5"


def _make_block(
    depth: int = 3,
    injector: str = "prenorm_add",
    stabilizer: str = "projected",
    strategy: str = "entry",
    tol: float = 1e-4,
    max_steps: int = 50,
    key: PRNGKeyArray = KEY,
) -> DEQBlock:
    ic = get_injector(injector)
    sc = get_stabilizer(stabilizer)
    tc = get_strategy(strategy)
    k_i, k_s, k_t, k_c = jr.split(key, 4)
    injector_kwargs = (
        {"in_channels": DIM, "out_channels": DIM}
        if ic in (ProjAdd, PreNormAdd, FiLM)
        else {"channels": DIM}
    )
    return DEQBlock(
        channels=DIM,
        depth=depth,
        module=TinyBlock,
        module_kwargs={"dim": DIM},
        injector=ic(**injector_kwargs, key=k_i),
        stabilizer=sc(dim=DIM, key=k_s),
        strategy=tc(dim=DIM, key=k_t),
        tol=tol,
        max_steps=max_steps,
        key=k_c,
    )


@pytest.fixture(scope="module")
def deq():
    """A default DEQ block, its input, and its eager inference solve."""
    block = _make_block(tol=1e-4, max_steps=50)
    x = jr.normal(KEY, (DIM, H, W))
    z_star, aux = block(x, inference=True, key=KEY)
    return block, x, z_star, aux


def test_deqblock_solver_converges_to_a_fixed_point(deq):
    """After the solver converges, ``||f(z*, x) − z*||`` must be small."""
    block, x, z_star, aux = deq

    assert z_star.shape == x.shape
    assert jnp.all(jnp.isfinite(z_star))
    assert float(aux["error"]) < 1e-3
    assert int(aux["depth"]) < 50
    z_next = block.cell(z_star, aux["x_context"], inference=True, key=aux["key"])
    rel = float(jnp.linalg.norm(z_next - z_star) / (jnp.linalg.norm(z_star) + 1e-8))
    assert rel < 1e-2


def test_deqblock_aux_contains_required_keys(deq):
    _, _, z_star, aux = deq
    for k in ("z_star", "trajectory", "depth", "error", "key", "x_context", "z0"):
        assert k in aux
    assert jnp.array_equal(aux["key"], KEY)
    assert jnp.array_equal(aux["z_star"], z_star)


def test_deqblock_static_inference_is_prng_free(deq):
    block, x, _, _ = deq

    assert_prng_free_jaxpr(
        lambda value, runtime_key: block(value, inference=True, key=runtime_key),
        x,
        KEY,
    )


def test_deqblock_training_aux_retains_solver_subkey_schedule(deq):
    block, x, _, _ = deq
    _, aux = block(x, inference=False, key=KEY)

    assert jnp.array_equal(aux["key"], jr.split(KEY, 3)[1])


def test_deqblock_jit_matches_eager_solve(deq):
    """Same input and key give the same fixed point under ``jit`` as eagerly."""
    block, x, z_star, _ = deq

    @eqx.filter_jit
    def run(b, x):
        z, _ = b(x, inference=True, key=KEY)
        return z

    np.testing.assert_allclose(run(block, x), z_star, rtol=1e-5, atol=1e-5)


def test_deqblock_gradients_flow(deq):
    block, x, _, _ = deq

    def loss(b, x):
        z_star, _ = b(x, inference=True, key=KEY)
        return jnp.mean(z_star**2)

    grads = eqx.filter_jit(eqx.filter_grad(loss))(block, x)
    leaves = jax.tree_util.tree_leaves(eqx.filter(grads, eqx.is_array))
    assert len(leaves) > 0
    assert all(jnp.all(jnp.isfinite(g)) for g in leaves)
    assert any(jnp.any(g != 0) for g in leaves)


INJECTORS = ("add", "proj_add", "prenorm_add", "gated", "film")
STABILIZERS = ("identity", "projected", "damped", "damped_projected")


@pytest.mark.parametrize(
    "injector, stabilizer, strategy",
    [
        # Every injector meets every stabilizer, and each of them meets both
        # strategies, so every pairwise combination is built and solved once.
        (injector, stabilizer, ("entry", "per_block")[(i + j) % 2])
        for i, injector in enumerate(INJECTORS)
        for j, stabilizer in enumerate(STABILIZERS)
    ],
)
def test_deqblock_component_combinations_solve(injector, stabilizer, strategy):
    block = _make_block(
        depth=2,
        injector=injector,
        stabilizer=stabilizer,
        strategy=strategy,
    )
    x = jr.normal(KEY, (DIM, H, W))
    z_star, _ = block(x, inference=True, key=KEY)
    assert z_star.shape == (DIM, H, W)
    assert jnp.all(jnp.isfinite(z_star))


@pytest.mark.parametrize(
    "mode, check",
    [
        ("zeros", lambda z0: jnp.all(z0 == 0)),
        ("ones", lambda z0: jnp.all(z0 == 1)),
        # Small Gaussian noise (scale 0.01).
        ("random", lambda z0: (jnp.max(jnp.abs(z0)) < 1.0) & (jnp.std(z0) > 0)),
        # In inference mode, ``mixed`` must not inject noise.
        ("mixed", lambda z0: jnp.all(z0 == 0)),
    ],
)
def test_init_z0_modes_without_a_given_z0(mode, check):
    x = jnp.full((DIM, H, W), 3.0)
    z0 = _init_z0(x, None, mode=mode, inference=True, key=KEY)
    assert z0.shape == x.shape
    assert check(z0)


def test_init_z0_mixed_training_picks_the_base_or_small_noise():
    x = jnp.zeros((DIM, H, W))
    base = jnp.full((DIM, H, W), 2.0)
    draws = jax.vmap(
        lambda key: _init_z0(x, base, mode="mixed", inference=False, key=key)
    )(jr.split(KEY, 32))

    is_base = jnp.all(draws == 2.0, axis=(1, 2, 3))
    is_noise = jnp.all(jnp.abs(draws) < 1.0, axis=(1, 2, 3))
    assert jnp.all(is_base | is_noise)
    assert jnp.any(is_base) and jnp.any(is_noise)
    # At inference the base is returned as is.
    assert jnp.array_equal(_init_z0(x, base, mode="mixed", inference=True), base)


@pytest.mark.parametrize("given_z0", (False, True), ids=("no_z0", "with_z0"))
def test_init_z0_unknown_mode_raises(given_z0):
    x = jnp.zeros((DIM, H, W))
    z0 = jnp.ones_like(x) if given_z0 else None
    with pytest.raises(ValueError, match="Unknown initialization mode"):
        _init_z0(x, z0, mode="bogus", inference=True, key=KEY)


def test_init_z0_1d_z0_is_broadcast_to_feature_map():
    """A ``(C,)`` z0 must be tiled to ``(C, H, W)`` to match x."""
    x = jnp.zeros((DIM, H, W))
    z0_vec = jnp.arange(DIM, dtype=jnp.float32)
    z0 = _init_z0(x, z0_vec, mode="zeros", inference=True, key=KEY)
    assert z0.shape == x.shape
    assert jnp.allclose(z0[0], 0.0)
    assert jnp.allclose(z0[-1], float(DIM - 1))


@pytest.mark.parametrize(
    "shape", [(DIM + 1,), (DIM, H + 1, W)], ids=("channels", "full_shape")
)
def test_init_z0_shape_mismatch_raises(shape):
    x = jnp.zeros((DIM, H, W))
    with pytest.raises(AssertionError, match="Shape mismatch"):
        _init_z0(x, jnp.zeros(shape), mode="zeros", inference=True, key=KEY)
