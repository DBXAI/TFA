"""Frozen TabICLv2 ICL attention with per-head FP8 caches and fused query scaling."""

from types import FunctionType, MethodType

import torch
from tabicl._model.ssmax import QASSMaxMLP, _logn

from .fp8_kernel import cached_attention, modulate_query


def _with_globals(function, **replacements):
    cloned = FunctionType(function.__code__, dict(function.__globals__, **replacements),
                          function.__name__, function.__defaults__, function.__closure__)
    cloned.__kwdefaults__ = function.__kwdefaults__
    return cloned


def _pack_heads(tensor):
    """Quantize each view and head over its whole stored history."""
    limit = torch.finfo(torch.float8_e4m3fn).max
    source = tensor.float()
    maximum = source.abs().amax(dim=(-2, -1))
    scale = torch.where(maximum > 0, maximum / limit, torch.ones_like(maximum))
    source = source.div_(scale[..., None, None]).clamp_(-limit, limit)
    return source.to(torch.float8_e4m3fn).contiguous(), scale.contiguous(), maximum


def _check_scaling(module):
    if (type(module) is not QASSMaxMLP or module.training or not module.elementwise
            or (module.num_heads, module.head_dim) != (8, 64)):
        raise ValueError('Expected the frozen elementwise eight-head ICL scale module')
    up, gelu, down = module.query_mlp
    for layer in (up, down):
        if type(layer) is not torch.nn.Linear or tuple(layer.weight.shape) != (64, 64) or layer.bias is None:
            raise ValueError('Unsupported ICL query scale linear layer')
    if type(gelu) is not torch.nn.GELU or gelu.approximate != 'none':
        raise ValueError('Expected exact GELU in the ICL query scale')


def _prepare_scaling(module, query, history_rows, dtype):
    up, _, down = module.query_mlp
    with torch.no_grad():
        base = module.base_mlp(_logn(history_rows, query.device, query.dtype).reshape(1, 1))
        if base.dtype != dtype or tuple(base.shape) != (1, 512):
            raise ValueError('Unexpected ICL history scaling output')
        weights = tuple(value.detach().to(dtype=dtype).contiguous()
                        for value in (up.weight, up.bias, down.weight, down.bias))
    return (*weights, base.contiguous())


def _same_storage(tensor, expected):
    return (tensor is expected or
            (tensor.device == expected.device and tensor.dtype == expected.dtype
             and tensor.shape == expected.shape and tensor.stride() == expected.stride()
             and tensor.data_ptr() == expected.data_ptr()))


def _patch_layer(attention, entry, key_scale, value_scale, history_rows):
    forward = attention.forward
    native = forward.__func__
    project = native.__globals__['multi_head_attention_forward']
    scaling = attention.ssmax_layer
    packed_scaling = {}

    def decode(query, key, value, attn_mask=None, dropout_p=0.0, ssmax_layer=None):
        if (query.ndim != 4 or tuple(query.shape[:2]) != (2, 8) or query.shape[-1] != 64
                or not 1 <= query.shape[2] <= 512 or not query.is_cuda
                or query.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or not _same_storage(key, entry.key) or not _same_storage(value, entry.value)
                or attn_mask is not None or dropout_p or ssmax_layer is not scaling):
            raise ValueError('Expected unmasked ICL queries with the fitted two-view FP8 history')
        dtype = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else query.dtype
        layout = (query.device, query.dtype, dtype)
        if layout not in packed_scaling:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Warm up ICL attention before CUDA Graph capture')
            packed_scaling[layout] = _prepare_scaling(scaling, query, history_rows, dtype)
        if query.shape[2] > 1:
            from . import batch_kernels

            query = batch_kernels.qass(query, packed_scaling[layout], dtype)
            return batch_kernels.cached_attention(query, key, value, key_scale=key_scale, value_scale=value_scale)
        query = modulate_query(query, packed_scaling[layout], dtype)
        return cached_attention(query, key, value, key_scale, value_scale)

    local_project = _with_globals(project, sdpa_with_flattened_batch=decode)
    cached_forward = _with_globals(native, multi_head_attention_forward=local_project)

    def fitted_forward(module, query, key=None, value=None, cached_kv=None,
                       key_padding_mask=None, attn_mask=None, rope=None, need_kv=False):
        kwargs = dict(cached_kv=cached_kv, key_padding_mask=key_padding_mask,
                      attn_mask=attn_mask, rope=rope, need_kv=need_kv)
        if cached_kv is None:
            return forward(query, key, value, **kwargs)
        if (query.ndim != 3 or query.shape[0] != 2 or not 1 <= query.shape[1] <= 512
                or key_padding_mask is not None
                or attn_mask is not None or need_kv or module.training):
            raise ValueError('FP8 ICL requires up to 512 unmasked test queries per view')
        return cached_forward(module, query, key, value, **kwargs)

    return MethodType(fitted_forward, attention)


def install_attention(estimator, cache):
    """Install FP8 attention on one fitted estimator and its full two-view cache."""
    blocks = tuple(estimator.model_.icl_predictor.tf_icl.blocks)
    history_rows = int(estimator.n_samples_in_)
    if (cache.cache_type != 'kv' or len(blocks) != 12 or history_rows < 1
            or tuple(cache.train_shape[:2]) != (2, history_rows)
            or set(cache.icl_cache.kv) != set(range(len(blocks)))):
        raise ValueError('Expected twelve ICL layers with a two-view KV history')

    entries = [cache.icl_cache.kv[index] for index in range(len(blocks))]
    device = entries[0].key.device
    expected = (2, 8, history_rows, 64)
    for block, entry in zip(blocks, entries, strict=True):
        _check_scaling(block.attn.ssmax_layer)
        if (tuple(entry.key.shape) != expected or entry.key.shape != entry.value.shape
                or not entry.key.is_cuda or entry.key.device != device or entry.value.device != device
                or entry.key.dtype != entry.value.dtype or entry.key.dtype not in (torch.float16, torch.bfloat16)):
            raise ValueError('Expected uncompressed half-precision CUDA ICL caches')

    with torch.no_grad():
        packed = [(_pack_heads(entry.key), _pack_heads(entry.value)) for entry in entries]
        maxima = torch.cat([maximum.flatten() for layer in packed for _, _, maximum in layer])
        if not torch.isfinite(maxima).all().item():
            raise ValueError('Nonfinite values in the original ICL cache')

    # Prepare every hook before updating the cache. Only the packed K/V tensors
    # and their view/head scales remain referenced after installation.
    wrappers = [_patch_layer(block.attn, entry, key_scale, value_scale, history_rows)
                for block, entry, ((_, key_scale, _), (_, value_scale, _))
                in zip(blocks, entries, packed, strict=True)]
    for block, entry, ((key, _, _), (value, _, _)), wrapper in zip(blocks, entries, packed, wrappers, strict=True):
        entry.key, entry.value = key, value
        block.attn.forward = wrapper
