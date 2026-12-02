"""Cache the interior inverse-CDF interpolation constants before graph capture."""

from types import MethodType

import torch
from tabicl._model.quantile_dist import QuantileDistributionConfig

from ..foundation import ALPHAS


_LEVELS = tuple(ALPHAS.tolist())


def install(estimator):
    """Use the original sort and interpolation on the 99 TFA midpoint levels."""
    backbone = estimator.model_
    converter = backbone.quantile_dist
    if (backbone.max_classes != 0 or backbone.num_quantiles != 999
            or not converter.fix_crossing or converter.crossing_method != "sort"
            or converter.alpha_levels.shape != (999,)):
        raise ValueError("Expected the 999-quantile TabICLv2 regression checkpoint.")
    original_predict = backbone.predict_stats_with_cache
    constants = {}

    def interior(raw):
        key = raw.device, raw.dtype
        if key not in constants:
            if raw.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up the quantile interpolation before CUDA Graph capture.")
            grid = converter.alpha_levels.detach()
            cpu_grid = grid.to(device="cpu", dtype=raw.dtype)
            cpu_probs = torch.tensor(_LEVELS, device="cpu", dtype=raw.dtype)
            if not bool(((cpu_probs > cpu_grid[0]) & (cpu_probs < cpu_grid[-1])).all()):
                raise ValueError("The TFA probabilities must be strictly inside the checkpoint grid.")
            grid = grid.to(device=raw.device, dtype=raw.dtype)
            probs = torch.tensor(_LEVELS, device=raw.device, dtype=raw.dtype)
            indices = torch.searchsorted(grid[:-1].contiguous(), probs.contiguous(), right=True) - 1
            indices = indices.clamp(0, raw.shape[-1] - 2)
            lo = grid[:-1].gather(-1, indices)
            hi = grid[1:].gather(-1, indices)
            weights = (probs - lo) / (hi - lo).clamp(min=QuantileDistributionConfig.TOL)
            constants[key] = indices, weights.clamp(0.0, 1.0)

        indices, weights = constants[key]
        ordered = torch.sort(raw, dim=-1).values
        shape = (1,) * (raw.ndim - 1) + (len(_LEVELS),)
        gather_indices = indices.reshape(shape).expand(*raw.shape[:-1], len(_LEVELS))
        lo = ordered[..., :-1].gather(-1, gather_indices)
        hi = ordered[..., 1:].gather(-1, gather_indices)
        return lo + weights.reshape(shape) * (hi - lo)

    def predict(instance, X_train=None, y_train=None, X_test=None, output_type="mean", alphas=None,
                use_cache=False, store_cache=True, cache=None, cache_mode="kv", inference_config=None):
        options = dict(X_train=X_train, y_train=y_train, X_test=X_test, use_cache=use_cache,
                       store_cache=store_cache, cache=cache, cache_mode=cache_mode,
                       inference_config=inference_config)
        if (output_type not in ("quantiles", ["quantiles"], ("quantiles",)) or alphas is None
                or tuple(alphas) != _LEVELS or X_test is None or not (use_cache or cache is not None)):
            return original_predict(output_type=output_type, alphas=alphas, **options)
        raw = instance.forward_with_cache(**options)
        if raw is None or raw.shape[-1] != 999:
            raise RuntimeError("Expected a cached prediction with 999 raw quantiles.")
        return interior(raw)

    backbone.predict_stats_with_cache = MethodType(predict, backbone)
