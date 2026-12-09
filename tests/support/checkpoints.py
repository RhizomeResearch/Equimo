"""Checkpoint helper shared by the serialization and model loading tests."""

import json


def drop_versioned_metadata(path):
    """Turn a saved checkpoint directory into a schema-less v2-alpha one."""
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    for key in (
        "format",
        "format_version",
        "weights_sha256",
        "model_class",
        "model_signature",
    ):
        metadata.pop(key)
    metadata_path.write_text(json.dumps(metadata))
