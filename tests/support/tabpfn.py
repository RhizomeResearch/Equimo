"""TabPFN test helper shared by the tabular, core and model-case tests."""

from support import init_signal

# Leaves TabPFN v3 initializes to zero: attention out-projections, block
# feed-forward output layers and the query-scaling output layer.
_ZERO_INIT_PATHS = (
    ".proj.weight",
    ".mlp.fc2.weight",
    ".query_mlp.fc2.weight",
    ".query_mlp.fc2.bias",
)


def with_signal(module, key=None):
    """Add ``normal(0, 0.1)`` noise to TabPFN v3's zero-initialized leaves.

    Those leaves make every freshly built residual branch the identity, so
    tests of what the branches compute need them nonzero. Other leaves, such as
    the RMSNorm weights, keep their values.
    """
    return init_signal.with_signal(module, _ZERO_INIT_PATHS, key=key)
