"""Shared Modal infrastructure for the introspection experiments.

The batteries run on Modal (https://modal.com) against a single persistent
volume that holds the tokenized language corpus, the trained checkpoints and
the results JSON. The forward-model architecture is imported from the
`forward_self_models` package, so both papers use the same instrument.
"""

import json

import modal

DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==1.26.4",
        "scipy==1.16.3",
        "tiktoken",
        "datasets",
        "torch==2.7.0",
    )
    .add_local_python_source("introspection")
    .add_local_python_source("forward_self_models")
)

volume = modal.Volume.from_name("language-reduction-data", create_if_missing=True)


def make_app(name):
    """One Modal app per battery, so the two can be imported side by side."""
    return modal.App(name, image=image)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""

    def default(self, obj):
        import numpy as np

        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)
