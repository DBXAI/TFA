"""Score operator trees and assemble compiled residual inputs in process."""

import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


@lru_cache(maxsize=None)
def _residual_library():
    source = Path(__file__).with_name("residual.c")
    with TemporaryDirectory(prefix="tfa-") as directory:
        binary = Path(directory) / "residual.so"
        compiled = subprocess.run(
            ["cc", "-std=c11", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
             str(source), "-lm", "-o", str(binary)], text=True, capture_output=True,
        )
        if compiled.returncode:
            raise RuntimeError(f"Could not compile the native residual features. {compiled.stderr.strip()}")
        library = ctypes.CDLL(str(binary))
    prepare = library.tfa_prepare_residual
    prepare.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 4 + [ctypes.c_void_p] * 6
    prepare.restype = ctypes.c_size_t
    return library


def predict_tree(booster, matrix):
    """Call LightGBM directly on a contiguous double-precision feature matrix."""
    from lightgbm.basic import _LIB, _safe_call

    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != booster.num_feature():
        raise ValueError("Node columns do not match the trained tree.")
    api = _LIB.LGBM_BoosterPredictForMat
    api.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_void_p,
    ]
    values = np.empty(len(matrix), dtype=np.float64)
    length = ctypes.c_int64()
    _safe_call(api(booster._handle, matrix.ctypes.data, 1, len(matrix), matrix.shape[1], 1, 0,
                   0, -1, b"num_threads=8", ctypes.byref(length), values.ctypes.data))
    if length.value != len(values):
        raise RuntimeError("LightGBM returned the wrong number of node predictions.")
    return values


def score_residual(query, quantiles, operators, columns, model_path):
    """Write selected residual columns directly and evaluate the compiled FP64 trees."""
    from ..foundation import ALPHAS

    query, quantiles, operators = (np.ascontiguousarray(value, dtype=np.float64)
                                   for value in (query, quantiles, operators))
    columns = np.ascontiguousarray(columns, dtype=np.int64)
    if (query.ndim != 2 or operators.ndim != 2 or operators.shape[0] != query.shape[0]
            or quantiles.shape != (len(query), 99) or columns.ndim != 1 or not len(columns)
            or columns.min() < 0 or columns.max() >= query.shape[1] + 7 + operators.shape[1]):
        raise ValueError("Invalid input shapes for native residual correction.")

    targets = np.array([0.1, 0.5, 0.9])
    upper = np.searchsorted(ALPHAS, targets)
    lower = np.where(ALPHAS[upper] == targets, upper, upper - 1)
    interpolation = (lower, upper, ALPHAS[upper] - ALPHAS[lower], targets - ALPHAS[lower])
    pointers = tuple(array.ctypes.data for array in interpolation)
    base = np.empty(len(query))
    output = np.empty((len(query), len(columns)))
    prepare = _residual_library().tfa_prepare_residual
    status = prepare(query.ctypes.data, quantiles.ctypes.data, operators.ctypes.data, columns.ctypes.data,
                     len(query), query.shape[1], operators.shape[1], len(columns),
                     *pointers, base.ctypes.data, output.ctypes.data)
    if status:
        raise ValueError(f"Invalid log quantiles for query {status}.")
    return base + _compiled_residual(str(model_path)).predict(output, n_jobs=1)


@lru_cache(maxsize=8)
def _compiled_residual(model_path):
    import lleaves

    source = Path(model_path)
    header, separator, trees = source.read_text().partition("\nTree=0\n")
    if not separator:
        raise ValueError("The residual model contains no LightGBM trees.")
    if any(line.startswith("objective=") for line in header.splitlines()):
        compiled = lleaves.Model(str(source))
        compiled.compile(use_fp64=True)
    else:
        # A custom LightGBM objective omits the output transform. Use the same
        # identity transform explicitly for the lleaves model parser.
        with TemporaryDirectory(prefix="tfa-") as directory:
            compatible = Path(directory) / "correction.txt"
            compatible.write_text(header.rstrip("\n") + "\nobjective=regression\n\n" + separator.lstrip("\n") + trees)
            compiled = lleaves.Model(str(compatible))
            compiled.compile(use_fp64=True)
    return compiled
