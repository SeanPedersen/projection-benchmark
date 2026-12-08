"""lance-projector adapter: a closed-source C++ CLI without Python bindings, run as a subprocess.

The binary comes from `DRBENCH_LANCE_BIN` (built from a private checkout; only results are
published). It runs `fit --layout fitsne` with its own defaults and kNN at every
N: no `--scaled`, and no `--stream`, which raises this fit's peak RSS by the input size.
`seed` is passed through and `budget` is not supported.
The timed call includes writing X to a temporary `.npy` and parsing the output CSV, which the
CLI needs. Child CPU time and memory are charged by the worker (`memory.run_child`).
"""

import os
import tempfile
from pathlib import Path

import numpy as np

from drbench.runner import memory

LANCE_BIN_ENV = "DRBENCH_LANCE_BIN"
OMP_THREADS_ENV = "OMP_NUM_THREADS"
CSV_HEADER_ROWS = 1


def binary() -> Path:
    path = Path(os.environ.get(LANCE_BIN_ENV, ""))
    if not path.is_file():
        raise FileNotFoundError(f"set {LANCE_BIN_ENV} to the lance-projector `projector` binary")
    return path


def lance(X: np.ndarray, seed: int, n_threads: int, budget: float) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="drbench-lance-") as tmp:
        data_path, out_path = Path(tmp) / "X.npy", Path(tmp) / "Y.csv"
        np.save(data_path, np.ascontiguousarray(X, dtype=np.float32))
        command = [str(binary()), "fit", str(data_path), "--out", str(out_path),
                   "--layout", "fitsne", "--seed", str(seed)]
        memory.run_child(command, env=os.environ | {OMP_THREADS_ENV: str(n_threads)})
        return np.loadtxt(out_path, delimiter=",", skiprows=CSV_HEADER_ROWS, dtype=np.float32)
