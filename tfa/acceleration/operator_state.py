"""Native guarded propagation and operator aggregation for CUDA inference."""

import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from ..operators import _STOP_OPERATORS, _group_membership, _query_indices


_compile_lock = Lock()
_native_function = None


def _native_kernel():
    global _native_function
    with _compile_lock:
        if _native_function is None:
            source = Path(__file__).with_suffix(".c")
            with TemporaryDirectory(prefix="tfa-operators-") as directory:
                library_path = Path(directory) / "operator_state.so"
                result = subprocess.run(
                    ["cc", "-std=c99", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                     str(source), "-o", str(library_path), "-lm"],
                    capture_output=True, text=True,
                )
                if result.returncode:
                    raise RuntimeError(f"Unable to compile operator aggregation: {result.stderr.strip()}")
                library = ctypes.CDLL(str(library_path))
                function = library.accumulate_operator_state
                function.argtypes = [ctypes.c_size_t] * 2 + [ctypes.c_void_p] * 15
                function.restype = ctypes.c_int
                _native_function = function
    return _native_function


def group_features_native(
    rows, counts, probability, parent, node_type, relationship,
    plan_rows, plan_width, one_time_filter, group_names,
):
    """Return the same grouped features as the reference NumPy implementation."""
    parent = np.asarray(parent)
    query, query_count = _query_indices(parent)
    node_type = np.asarray(node_type, dtype=str)
    relationship = np.asarray(relationship, dtype=str)
    one_time_filter = np.asarray(one_time_filter, dtype=bool)
    rows, counts, probability, plan_rows, plan_width = (
        np.asarray(column, dtype=np.float64) for column in (rows, counts, probability, plan_rows, plan_width)
    )
    group_names = tuple(group_names)
    group_count = len(group_names)
    columns = (node_type, relationship, one_time_filter, rows, counts, probability, plan_rows, plan_width)
    if any(column.shape != parent.shape for column in columns):
        raise ValueError("Every node column must align with the parent indices.")
    if not group_count or not query_count:
        return np.empty((query_count, 4 * group_count), dtype=np.float64)

    kind = np.zeros(len(parent), dtype=np.uint8)
    kind[node_type == "Nested Loop"] = 1
    kind[node_type == "Aggregate"] = 2
    kind[np.isin(node_type, tuple(_STOP_OPERATORS))] = 3
    edge = np.zeros(len(parent), dtype=np.uint8)
    edge[relationship == "Outer"] = 1
    edge[relationship == "Inner"] = 2
    edge[np.isin(relationship, ("InitPlan", "SubPlan"))] = 3
    membership = np.stack(
        tuple(_group_membership(parent, node_type, one_time_filter, group_names)), axis=1,
    )
    totals = np.zeros((query_count, group_count, 7), dtype=np.float64)
    arrays = (
        np.ascontiguousarray(parent, dtype=np.int64),
        np.ascontiguousarray(query, dtype=np.int64),
        kind, edge,
        np.ascontiguousarray(one_time_filter, dtype=np.uint8),
        np.ascontiguousarray(membership, dtype=np.uint8),
        *(np.ascontiguousarray(column) for column in (plan_rows, plan_width, rows, counts, probability)),
        np.empty(len(parent), dtype=np.int64),
        np.empty(len(parent), dtype=np.uint8),
        np.empty(len(parent), dtype=np.float64),
        totals,
    )
    status = _native_kernel()(len(parent), group_count, *(column.ctypes.data for column in arrays))
    if status == 1:
        raise ValueError("A Nested Loop has more than one direct outer child.")
    if status == 2:
        raise ValueError("An eligible Nested Loop has no direct outer child.")
    if status:
        raise ValueError("Grouped operator features must be finite.")

    # Keep the NumPy log1p rounding used by the training feature extractor.
    size, activity, calls, output_rows, planner_rows, output_bytes, planner_bytes = np.moveaxis(totals, -1, 0)
    features = np.empty((query_count, group_count, 4), dtype=np.float64)
    features[:, :, 0] = np.divide(activity, size, out=np.ones_like(size), where=size > 0) - 1
    features[:, :, 1] = np.log1p(calls) - np.log1p(size)
    features[:, :, 2] = np.log1p(output_rows) - np.log1p(planner_rows)
    features[:, :, 3] = np.log1p(output_bytes) - np.log1p(planner_bytes)
    if not np.isfinite(features).all():
        raise ValueError("Grouped operator features must be finite.")
    return features.reshape(query_count, 4 * group_count)
