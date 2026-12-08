# Selectors

Selectors resolve parameter leaves by semantic tags, glob paths, predicates, and depth constraints.

```python
eqft.TargetSpec(tags_any=("attention.qkv", "attention.proj"))
eqft.TargetSpec(include=("*.blocks.*.attn.qkv",))
eqft.TargetSpec(exclude=("*.pos_embed", "*.cls_token"))
eqft.TargetSpec(predicate=eqft.is_linear)
eqft.TargetSpec(info_predicate=lambda info: info.depth == 0 and "bias" in info.tags)
eqft.TargetSpec(tags_any=("block",), min_depth=8, max_depth=11)
```

Common tags include `embedding.patch`, `embedding.position`, `embedding.class_token`, `embedding.register_token`,
`block`, `attention.qkv`, `attention.proj`, `mlp.fc1`, `mlp.fc2`, `norm`, and `head`.

`predicate` receives a path and a leaf (or a whole Equinox layer). `info_predicate` receives the leaf's resolved
`ParamInfo`: the tags of the tagger the spec is resolved with, the tags its modules declare (such as `norm` for a
registered normalization layer, or `buffer`), and its depth. Prefer it when the choice depends on tags or depth: the
spec then follows whichever tagger `prepare_finetune` receives.

Models whose layers sit in one dictionary under dotted names (`modules["blocks.0.attn.qkv"]`) carry no structure in
their paths. Describe them with a tagger emitting the canonical tags, including `block.N` for depth and `buffer` for
leaves that must never change. A declared tagger replaces `canonical_tags_for_path` entirely, and that tagger is also
what tags the leaves of PEFT wrappers (`lora`, `peft`, `adapter`, ...). Build on it so those tags survive: the simplest
way is to split the dotted keys back into a nested path and call `eqft.canonical_tags_for_path` on it. Otherwise
`prepare_finetune(..., TrainableSpec(mode="peft"))` finds no adapter leaves after `apply_lora` and raises. Declare the
tagger once on the model as a `parameter_tags` method, and every function that takes a `tagger` uses it:

```python
def graph_tagger(path, leaf):
    nested = tuple(
        int(piece) if piece.isdecimal() else piece
        for part in path
        for piece in (part.split(".") if isinstance(part, str) else (part,))
    )
    return eqft.canonical_tags_for_path(nested, leaf)


class ImportedGraph(eqx.Module):
    modules: dict[str, eqx.Module]

    def parameter_tags(self, path, leaf):
        return graph_tagger(path, leaf)
```

Add `buffer` or other tags on top of what `canonical_tags_for_path` returns, or combine taggers with
`meristax.finetune.tags.merge_taggers`, which unions their tags.

A `tagger=` argument still takes precedence. Only the model object itself is read: a prompt or prefix wrapper around it,
or a tuple of models, falls back to the canonical tagger unless one is passed.

Empty selectors raise by default. Use explicit tags and inspect the result:

```python
paths = eqft.resolve_target_paths(model, eqft.TargetSpec(tags_any=("attention.qkv",)))
```

For a required selection, set `expected_logical_ids` on `TargetSpec` or `TrainableSpec`. Meristax compares the resolved
set after exclusions and raises with missing or unexpected IDs. Logical IDs use escaped paths, so a string key
containing a dot differs from two nested path components.
