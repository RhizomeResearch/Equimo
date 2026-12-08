import warnings

__version__ = "2.8.2"

warnings.warn(
    "Equimo has been renamed to meristax. Equimo 2.8.2 is the final release "
    "under the 'Equimo' name and is no longer maintained. "
    "Install meristax>=3.0.0 instead (`pip install meristax`). "
    "See https://github.com/RhizomeResearch/meristax for migration details.",
    FutureWarning,
    stacklevel=2,
)
