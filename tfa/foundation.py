"""Q-error decisions and frozen TabICLv2 prediction from encoded query features.

Table 1 replay uses the archived quantiles. Live inference uses the two test
views with the accelerated FP8 backend on CUDA and native TabICLv2 on CPU.
CPU inference can differ numerically from the FP8 path.
"""

from contextlib import nullcontext
from threading import Lock
from typing import NamedTuple

import numpy as np


ALPHAS = (np.arange(99, dtype=np.float64) + 0.5) / 99
ALPHAS.setflags(write=False)
SUMMARY_NAMES = (
    "base_qoptimal_log", "q10_log", "q50_log", "q90_log",
    "q50_minus_q10", "q90_minus_q50", "q90_minus_q10",
)
TEST_VIEWS = ("power1", "power3")
CHECKPOINT_NAME = "tabicl-regressor-v2-20260212.ckpt"


class BasePrediction(NamedTuple):
    """Log-millisecond point predictions, quantiles, and seven residual inputs."""

    base_log: np.ndarray
    quantiles: np.ndarray
    features: np.ndarray
    backend: str


def qerror_optimal_log(samples):
    """Minimize mean exp(abs(z - sample)) over each row of log-time samples."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 2 or not samples.shape[1] or not np.isfinite(samples).all():
        raise ValueError("Expected a two-dimensional array of finite log-time samples")
    ordered = np.sort(samples, axis=1)
    anchor = ordered[:, ordered.shape[1] // 2]
    with np.errstate(over="ignore", invalid="ignore"):
        centered = ordered - anchor[:, None]
    if not np.isfinite(centered).all():
        raise ValueError("The log-time sample range is too large for float64")

    # The derivative on each interval is the difference of two exponential
    # sums. Its first sign change locates a stationary point or a sample kink.
    left = np.logaddexp.accumulate(-centered, axis=1)
    right = np.logaddexp.accumulate(centered[:, ::-1], axis=1)[:, ::-1]
    after = np.column_stack((right[:, 1:], np.full(len(centered), -np.inf)))
    first = np.argmax(left + centered >= after - centered, axis=1)
    rows = np.arange(len(centered))
    best = centered[rows, first].copy()
    interior = rows[first > 0]
    index = first[interior]
    stationary = 0.5 * right[interior, index] - 0.5 * left[interior, index - 1]
    best[interior] = np.minimum(best[interior], stationary)
    return best + anchor


def summary_features(quantiles, base_log=None):
    """Return the seven residual features from the 99 midpoint log quantiles."""
    quantiles = np.asarray(quantiles, dtype=np.float64)
    if quantiles.ndim != 2 or quantiles.shape[1] != ALPHAS.size:
        raise ValueError(f"Expected log-time quantiles of shape (n, {ALPHAS.size})")
    if not np.isfinite(quantiles).all() or np.any(np.diff(quantiles, axis=1) < -1e-12):
        raise ValueError("Log-time quantiles must be finite and nondecreasing in each row")
    if base_log is None:
        base_log = qerror_optimal_log(quantiles)
    base_log = np.asarray(base_log, dtype=np.float64)
    if base_log.shape != (len(quantiles),) or not np.isfinite(base_log).all():
        raise ValueError("Expected one finite base log-time prediction per query")
    percentiles = np.asarray([np.interp((0.1, 0.5, 0.9), ALPHAS, row) for row in quantiles])
    lower, median, upper = percentiles.reshape(-1, 3).T
    return np.column_stack((base_log, lower, median, upper, median - lower, upper - median, upper - lower))


def _select_test_views(model):
    # The Latin permutations depend on the original ensemble configuration.
    # Starting TabICL with two estimators would select different permutations.
    generator = model.ensemble_generator_
    for attribute in ("ensemble_configs_", "feature_shuffles_"):
        groups = getattr(generator, attribute)
        if {name: len(values) for name, values in groups.items()} != {"none": 4, "power": 4}:
            raise RuntimeError("Expected the original TabICLv2 eight-view layout (tabicl==2.2.0)")
        selected = [groups["power"][index] for index in (1, 3)]
        setattr(generator, attribute, type(groups)([("power", selected)]))
    generator.preprocessors_ = {"power": generator.preprocessors_["power"]}
    generator.n_estimators = model.n_estimators = len(TEST_VIEWS)


def _history_inputs(history_features, history_times_ms):
    history = np.asarray(history_features, dtype=np.float64)
    times = np.asarray(history_times_ms, dtype=np.float64)
    if history.ndim != 2 or min(history.shape) == 0 or not np.isfinite(history).all():
        raise ValueError("Expected a nonempty, finite matrix of encoded historical queries")
    if times.shape != (len(history),) or not np.isfinite(times).all() or np.any(times <= 0):
        raise ValueError("Expected one finite, positive time in milliseconds per historical query")
    return history, times


def _query_inputs(query_features, width):
    queries = np.asarray(query_features, dtype=np.float64)
    if queries.ndim != 2 or queries.shape[1] != width or not np.isfinite(queries).all():
        raise ValueError("Query features must be finite and use the same columns as history")
    return queries


def _resolve_device(torch, device, accelerated):
    automatic = device is None or device == "auto"
    if automatic:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch does not detect a usable CUDA device")
    if device.type == "cuda" and accelerated and torch.cuda.get_device_capability(device) < (8, 9):
        if not automatic:
            raise RuntimeError("The TFA FP8 CUDA backend requires compute capability 8.9 or newer. Use device='cpu'.")
        return torch.device("cpu")
    return device


def _fit_model(history, times, *, checkpoint, device, allow_auto_download,
               estimator_options, test_views, native_cache):
    try:
        import torch
        from tabicl import TabICLRegressor
    except ImportError as error:
        raise ImportError("Live foundation inference requires tabicl==2.2.0 and its dependencies") from error

    device = _resolve_device(torch, device, accelerated=test_views)
    accelerated = test_views and device.type == "cuda"
    if accelerated and not native_cache:
        raise ValueError("The CUDA FP8 backend requires native_cache=True")
    fixed = dict(n_estimators=8, norm_methods=["none", "power"], feat_shuffle_method="latin",
                 random_state=42, kv_cache=False, model_path=checkpoint, checkpoint_version=CHECKPOINT_NAME,
                 device=device, allow_auto_download=allow_auto_download)
    options = dict(batch_size=1, use_fa3=False)
    if accelerated:
        options.update(use_amp=True, offload_mode="gpu")
    if estimator_options is not None:
        if fixed.keys() & estimator_options.keys():
            raise ValueError("estimator_options cannot override the checkpoint or fixed ensemble settings")
        options.update(estimator_options)
    model = TabICLRegressor(**fixed, **options)
    # TabICL's fit prepares normalization and context. It does not train the weights.
    context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with context, torch.no_grad():
        model.fit(history, np.log(times))
        if test_views:
            _select_test_views(model)
        if native_cache:
            model.kv_cache = True
            model.cache_mode_ = "kv"
            model._build_kv_cache()
        if accelerated:
            from .acceleration import install

            install(model)
    return model, "cuda-fp8" if accelerated else device.type


def _predict_quantiles(model, queries, batch_size):
    quantiles = np.empty((len(queries), ALPHAS.size), dtype=np.float64)
    levels = ALPHAS.tolist()
    for start in range(0, len(queries), batch_size):
        target = quantiles[start:start + batch_size]
        batch = np.ascontiguousarray(queries[start:start + batch_size])
        values = np.asarray(model.predict(batch, output_type="quantiles", alphas=levels))
        if values.shape != target.shape:
            raise RuntimeError(f"Unexpected TabICL quantile shape {values.shape}, expected {target.shape}")
        target[:] = values
    return quantiles


class FrozenFoundation:
    """A fitted, reusable foundation model context for one workload."""

    def __init__(self, model, backend, width, query_batch_size):
        self._model = model
        self._width = width
        self._batch_size = query_batch_size
        self._lock = Lock()
        self.backend = backend

    def predict_quantiles(self, query_features, *, batch_cuda=False):
        """Return log-time quantiles from the reusable fitted context."""
        queries = _query_inputs(query_features, self._width)
        with self._lock:
            if self.backend == "cuda-fp8":
                import torch

                batch_size = min(self._batch_size, 512) if batch_cuda else 1
                with torch.cuda.device(self._model.device_):
                    return _predict_quantiles(self._model, queries, batch_size)
            return _predict_quantiles(self._model, queries, self._batch_size)

    def predict(self, query_features, *, batch_cuda=False):
        """Return the foundation point estimate and residual features."""
        quantiles = self.predict_quantiles(query_features, batch_cuda=batch_cuda)
        features = summary_features(quantiles)
        return BasePrediction(features[:, 0], quantiles, features, self.backend)


def _validate_batch_size(batch_size):
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("query_batch_size must be a positive integer")


def fit_base(history_features, history_times_ms, *, checkpoint=None, device=None,
             allow_auto_download=False, query_batch_size=192, estimator_options=None, native_cache=True):
    """Prepare a reusable frozen TabICLv2 context with power1 and power3 views.

    Device selection defaults to CUDA with compute capability 8.9 or newer, otherwise CPU. The CUDA
    path uses the paper's FP8 cache and serves queries through a single-row
    CUDA graph. A caller may choose CPU explicitly and disable its native cache.
    """
    _validate_batch_size(query_batch_size)
    history, times = _history_inputs(history_features, history_times_ms)
    model, backend = _fit_model(
        history, times, checkpoint=checkpoint, device=device, allow_auto_download=allow_auto_download,
        estimator_options=estimator_options, test_views=True, native_cache=native_cache,
    )
    return FrozenFoundation(model, backend, history.shape[1], query_batch_size)


def predict_base(history_features, history_times_ms, query_features, *, checkpoint=None, device=None,
                 allow_auto_download=False, query_batch_size=192, estimator_options=None,
                 native_cache=True, batch_cuda=False):
    """Prepare a frozen context and predict in one call.

    Inputs use the same encoded query columns in the same order. Labels are
    strictly positive milliseconds. Optional model download defaults to off.
    """
    foundation = fit_base(
        history_features, history_times_ms, checkpoint=checkpoint, device=device, allow_auto_download=allow_auto_download,
        query_batch_size=query_batch_size, estimator_options=estimator_options, native_cache=native_cache,
    )
    return foundation.predict(query_features, batch_cuda=batch_cuda)


def predict_base_oof(features, times_ms, *, fold_ids=None, checkpoint=None, device=None,
                     allow_auto_download=False, query_batch_size=192, estimator_options=None, on_fold=None):
    """Predict each training fold from the other folds with the original eight views."""
    _validate_batch_size(query_batch_size)
    history, times = _history_inputs(features, times_ms)
    if fold_ids is None:
        from sklearn.model_selection import KFold

        fold_ids = np.empty(len(history), dtype=np.int64)
        for fold, (_, held) in enumerate(KFold(n_splits=4, shuffle=True, random_state=42).split(history)):
            fold_ids[held] = fold
    else:
        fold_ids = np.asarray(fold_ids)
        if fold_ids.shape != (len(history),) or not np.issubdtype(fold_ids.dtype, np.integer):
            raise ValueError("Expected one integer fold ID per training query")
    folds = np.unique(fold_ids)
    if len(folds) < 2 or np.any(folds < 0):
        raise ValueError("Expected at least two nonnegative fold IDs")

    quantiles = np.empty((len(history), ALPHAS.size), dtype=np.float64)
    for index, fold in enumerate(folds, start=1):
        held = fold_ids == fold
        model, backend = _fit_model(
            history[~held], times[~held], checkpoint=checkpoint, device=device, allow_auto_download=allow_auto_download,
            estimator_options=estimator_options, test_views=False, native_cache=False,
        )
        quantiles[held] = _predict_quantiles(model, history[held], query_batch_size)
        del model
        if on_fold is not None:
            on_fold(index, len(folds))
    features = summary_features(quantiles)
    return BasePrediction(features[:, 0], quantiles, features, backend)
