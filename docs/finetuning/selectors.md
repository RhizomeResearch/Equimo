# Selectors

A `TargetSpec` selects parameter leaves by semantic tags, path globs, predicates, and depth bounds. Selectors drive
every fine-tuning decision: which leaves train, which layers receive LoRA or adapters, and which leaves a regularizer or
merge touches. This page shows how to write them, inspect what they resolve to, and teach Meristax the structure of a
model whose paths carry none.

## Selecting by tag, path, predicate, and depth

The examples run on a two-block ViT. Its parameter paths look like `blocks.0.blocks.1.attn.qkv.weight` (one chunk of
blocks, then the block index):

```python
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr

import meristax.finetune as mxft
import meristax.vision.models as mxvm

key = jr.PRNGKey(0)
model = mxvm.VisionTransformer(
    img_size=32,
    in_channels=3,
    dim=32,
    patch_size=8,
    num_heads=2,
    depths=[2],
    num_classes=10,
    key=key,
)

by_tag = mxft.TargetSpec(tags_any=("attention.qkv", "attention.proj"))
by_glob = mxft.TargetSpec(include=("*.attn.qkv.*",))
everything_but = mxft.TargetSpec(exclude=("global_pos_embed.*", "cls_token", "reg_tokens"))
linears = mxft.TargetSpec(predicate=mxft.is_linear)
first_block_biases = mxft.TargetSpec(info_predicate=lambda info: info.depth == 0 and "bias" in info.tags)
last_block = mxft.TargetSpec(tags_any=("block",), min_depth=1, max_depth=1)

print(mxft.resolve_target_paths(model, by_glob))
# ('blocks.0.blocks.0.attn.qkv.weight', 'blocks.0.blocks.0.attn.qkv.bias',
#  'blocks.0.blocks.1.attn.qkv.weight', 'blocks.0.blocks.1.attn.qkv.bias')
```

Resolution is the union of `tags_all`, `tags_any`, `include`, `predicate`, and `info_predicate` (every floating-point
leaf when none is set), filtered by `min_depth`/`max_depth` (inclusive) and then by `exclude`. Only inexact (floating)
array leaves are ever selected.

- `include` and `exclude` are globs over the dot-joined path.
- `predicate(path, node)` receives a path and a leaf, and is also called on whole `eqx.nn.Linear`, `LayerNorm`,
  `Embedding`, and `Conv` modules; a matching module selects every leaf under it. `mxft.is_linear` is such a predicate.
- `info_predicate(info)` receives the leaf's resolved `ParamInfo`: the tags of the tagger the spec is resolved with, the
  tags its modules declare (such as `norm` for a registered normalization layer, or `buffer`), and its depth. Prefer it
  when the choice depends on tags or depth: the spec then follows whichever tagger `prepare_finetune` receives.

## Canonical tags

Common tags include `embedding.patch`, `embedding.position`, `embedding.class_token`, `embedding.register_token`,
`block`, `block.N`, `attention.qkv`, `attention.proj`, `mlp.fc1`, `mlp.fc2`, `mlp.hidden`, `norm`, `bias`, `vector` (any
array with at most one axis), and `head`. `mxft.CANONICAL_TAGS` lists them all. `resolve_target` returns the full
`ParamInfo` records, which show the tags, role, and depth of each selected leaf:

```python
info = mxft.resolve_target(model, mxft.TargetSpec(tags_any=("attention.qkv",)))[0]
print(info.logical_id, info.depth, sorted(info.tags))
# blocks.0.blocks.0.attn.qkv.weight 0 ['attention', 'attention.qkv', 'block', 'block.0', ...]
```

## Empty and required selections

An empty selection raises `ValueError` by default, so a typo in a tag or glob fails before training. Pass
`allow_empty=True` to permit it. For a selection that must be exact, set `expected_logical_ids` on `TargetSpec` or
`TrainableSpec`; Meristax compares the resolved set after exclusions and raises with the missing or unexpected IDs:

```python
try:
    mxft.resolve_target_paths(model, mxft.TargetSpec(tags_any=("attention.qvk",)))
except ValueError as error:
    print(error)

qkv_ids = (
    "blocks.0.blocks.0.attn.qkv.weight",
    "blocks.0.blocks.0.attn.qkv.bias",
    "blocks.0.blocks.1.attn.qkv.weight",
    "blocks.0.blocks.1.attn.qkv.bias",
)
pinned = mxft.TargetSpec(tags_any=("attention.qkv",), expected_logical_ids=qkv_ids)
mxft.resolve_target_paths(model, pinned)
```

Logical IDs use escaped paths: a dictionary key containing a dot is written `blocks\.0`, so it differs from two nested
path components.

## Models with flat layer names

Models whose layers sit in one dictionary under dotted names (`modules["blocks.0.attn.qkv"]`) carry no structure in
their paths. Describe them with a tagger that emits the canonical tags, including `block.N` for depth and `buffer` for
leaves that must never change. A declared tagger replaces `canonical_tags_for_path` entirely, and it is also what tags
the leaves of PEFT wrappers (`lora`, `peft`, `adapter`, ...), so build on `canonical_tags_for_path` to keep those tags.
The simplest way is to split the dotted keys back into a nested path. Declare the tagger once on the model as a
`parameter_tags` method, and every function that takes a `tagger` uses it:

```python
def graph_tagger(path, leaf):
    nested = tuple(
        int(piece) if piece.isdecimal() else piece
        for part in path
        for piece in (part.split(".") if isinstance(part, str) else (part,))
    )
    return mxft.canonical_tags_for_path(nested, leaf)


class ImportedGraph(eqx.Module):
    modules: dict[str, eqx.Module]

    def parameter_tags(self, path, leaf):
        return graph_tagger(path, leaf)

    def __call__(self, x):
        for name in ("blocks.0.attn.qkv", "blocks.1.attn.qkv", "head"):
            x = self.modules[name](x)
        return x


k0, k1, k2 = jr.split(key, 3)
graph = ImportedGraph(
    {
        "blocks.0.attn.qkv": eqx.nn.Linear(8, 8, key=k0),
        "blocks.1.attn.qkv": eqx.nn.Linear(8, 8, key=k1),
        "head": eqx.nn.Linear(8, 3, key=k2),
    }
)
print(mxft.resolve_target_paths(graph, mxft.TargetSpec(tags_any=("block",), min_depth=1)))
# ('modules.blocks\\.1\\.attn\\.qkv.weight', 'modules.blocks\\.1\\.attn\\.qkv.bias')

lora_graph = mxft.apply_lora(graph, mxft.LoRAConfig(rank=2), key=key)
plan = mxft.prepare_finetune(lora_graph, trainable=mxft.TrainableSpec(mode="peft", method_name="lora"))
print(lora_graph(jnp.ones(8)).shape, plan.report.target_paths)
```

Without the canonical tags underneath, `prepare_finetune(..., TrainableSpec(mode="peft"))` would find no adapter leaves
after `apply_lora` and raise. Add `buffer` or other tags on top of what `canonical_tags_for_path` returns, or combine
taggers with `meristax.finetune.tags.merge_taggers(*taggers)`, which unions their tags.

A `tagger=` argument still takes precedence over the declared method. Only the object passed is read: a prompt or prefix
wrapper around the model, or a tuple of models, falls back to the canonical tagger unless one is passed.
