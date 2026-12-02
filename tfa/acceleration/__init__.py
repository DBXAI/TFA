"""Install TFA's CUDA acceleration on an upstream, fitted TabICLv2 instance."""

from types import MethodType


class _StaticManager:
    """Use the original inference manager with the fixed graph shape."""

    def __init__(self, manager):
        self.manager = manager

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def __call__(self, forward, inputs, auto_batch=True, output_repeat=1):
        return self.manager(forward, inputs, auto_batch=False, output_repeat=output_repeat)


def _install_branchless_columns(column):
    def forward(instance, src, col_cache, block_idx, train_size=None, use_cache=False, store_cache=True):
        if not use_cache or store_cache or block_idx not in col_cache.kv:
            raise ValueError("The CUDA Graph requires cached column attention.")
        mask = (src == instance.skip_value).all(dim=-1, keepdim=True)
        result = instance.induced_attention_with_cache(src, col_cache, block_idx, train_size, use_cache, store_cache)
        return result.masked_fill(mask, instance.skip_value)

    for module in column.modules():
        if callable(getattr(module, "induced_attention_with_cache", None)):
            module.forward_with_cache = MethodType(forward, module)


def _cache_length_terms(backbone):
    import torch
    from tabicl._model.ssmax import QASSMaxMLP, _logn

    def prepare():
        constants = {}

        def forward(module, query, source_length):
            device_type = query.device.type
            amp = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None
            key = source_length, query.device, query.dtype, amp
            if key not in constants:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Warm up attention scaling before CUDA Graph capture.")
                log_length = _logn(source_length, query.device, query.dtype).reshape(1, 1)
                width = module.head_dim if module.elementwise else 1
                constants[key] = module.base_mlp(log_length).view(1, module.num_heads, 1, width)
            modulation = 1 + torch.tanh(module.query_mlp(query))
            return query * (constants[key] * modulation)

        return forward

    for owner in (backbone.col_embedder, backbone.row_interactor):
        for module in owner.modules():
            if type(module) is QASSMaxMLP:
                module.forward = MethodType(prepare(), module)


def install(estimator):
    """Attach the single-query CUDA replay and its fused kernels to this model."""
    from . import column_projection, feed_forward, quantiles, row_rope
    from .attention import install_attention
    from .graph import QuantileGraph

    cache = estimator.model_kv_cache_["power"]
    if cache.cache_type != "kv" or tuple(cache.train_shape[:2]) != (2, estimator.n_samples_in_):
        raise ValueError("Expected the full context cache for the two fixed views.")
    backbone = estimator.model_
    for stage in (backbone.col_embedder, backbone.row_interactor, backbone.icl_predictor):
        stage.inference_mgr = _StaticManager(stage.inference_mgr)

    _install_branchless_columns(backbone.col_embedder)
    _cache_length_terms(backbone)
    column_projection.install(estimator)
    row_rope.install(estimator)
    install_attention(estimator, cache)
    feed_forward.install(estimator, cache)
    quantiles.install(estimator)
    run = QuantileGraph(estimator, cache)
    estimator.predict = run.predict
