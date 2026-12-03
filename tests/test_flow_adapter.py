"""`nutpie.flow_adapter.make_transform_adapter`."""

import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "emscripten", reason="no subprocesses on emscripten"
)

_RUST_FLOW_WITHOUT_JAX = """
import sys
import threading

import numpy as np

import nutpie
from nutpie.flow_adapter import make_transform_adapter

n = 3
factory = make_transform_adapter(
    sparsity=np.eye(n, dtype=bool),
    order=np.arange(n),
    stop_event=threading.Event(),
)
factory(0, np.zeros(n), np.ones(n), 0)

# arviz puts a lazy `jax` stub into `sys.modules`; `jax._src` is only there
# once JAX was really imported.
loaded = [
    name
    for name in ("jax._src", "flowjax", "equinox", "nutpie.transform_adapter")
    if name in sys.modules
]
assert not loaded, loaded
"""


def test_rust_flow_does_not_import_jax():
    subprocess.run(
        [sys.executable, "-c", _RUST_FLOW_WITHOUT_JAX],
        check=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )
