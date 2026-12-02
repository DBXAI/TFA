"""Triton kernels for cached FP8 attention and the ICL query scale."""

import math

import torch
import triton
import triton.language as tl

from triton.language.extra.cuda import libdevice


@triton.jit
def _partial_cached_attention(
    query, key, value, key_scale_ptr, value_scale_ptr, weighted, maxima, normalizers,
    heads: tl.constexpr, rows: tl.constexpr, width: tl.constexpr,
    splits: tl.constexpr, scale: tl.constexpr,
    qb: tl.constexpr, qh: tl.constexpr, qd: tl.constexpr,
    kb: tl.constexpr, kh: tl.constexpr, kn: tl.constexpr, kd: tl.constexpr,
    vb: tl.constexpr, vh: tl.constexpr, vn: tl.constexpr, vd: tl.constexpr,
    tile_rows: tl.constexpr, tile_width: tl.constexpr,
):
    head_index = tl.program_id(0)
    split = tl.program_id(1)
    batch, head = head_index // heads, head_index % heads
    row = split * tile_rows + tl.arange(0, tile_rows)
    column = tl.arange(0, tile_width)
    active = (row[:, None] < rows) & (column[None, :] < width)

    q = tl.load(query + batch * qb + head * qh + column * qd,
                mask=column < width, other=0).to(tl.float32)
    key_offsets = batch * kb + head * kh + row[:, None] * kn + column[None, :] * kd
    key_bytes = tl.load(key.to(tl.pointer_type(tl.uint8)) + key_offsets, mask=active, other=0)
    k = key_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    key_scale = tl.load(key_scale_ptr + head_index)
    logits = tl.sum(k * q[None, :], axis=1) * (key_scale * scale)
    logits = tl.where(row < rows, logits, float('-inf'))
    maximum = tl.max(logits, axis=0)
    probabilities = tl.exp(logits - maximum)
    normalizer = tl.sum(probabilities, axis=0)

    value_offsets = batch * vb + head * vh + row[:, None] * vn + column[None, :] * vd
    value_bytes = tl.load(value.to(tl.pointer_type(tl.uint8)) + value_offsets, mask=active, other=0)
    v = value_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    value_scale = tl.load(value_scale_ptr + head_index)
    weighted_values = tl.sum(probabilities[:, None] * v, axis=0) * value_scale

    statistic = head_index * splits + split
    tl.store(maxima + statistic, maximum)
    tl.store(normalizers + statistic, normalizer)
    tl.store(weighted + statistic * width + column, weighted_values, mask=column < width)


@triton.jit
def _merge_attention(
    weighted, maxima, normalizers, output,
    width: tl.constexpr, splits: tl.constexpr,
    tile_splits: tl.constexpr, tile_width: tl.constexpr,
):
    head_index = tl.program_id(0)
    split = tl.arange(0, tile_splits)
    column = tl.program_id(1) * tile_width + tl.arange(0, tile_width)
    statistic = head_index * splits + split
    maximum = tl.load(maxima + statistic, mask=split < splits, other=float('-inf'))
    normalizer = tl.load(normalizers + statistic, mask=split < splits, other=0)
    weight = tl.exp(maximum - tl.max(maximum, axis=0))
    denominator = tl.sum(weight * normalizer, axis=0)
    numerator = tl.load(weighted + statistic[:, None] * width + column[None, :],
                        mask=(split[:, None] < splits) & (column[None, :] < width), other=0)
    result = tl.sum(weight[:, None] * numerator, axis=0) / denominator
    tl.store(output + head_index * width + column, result, mask=column < width)


@triton.jit
def _modulate(
    query, up, up_bias, down, down_bias, base, result,
    batch_stride: tl.constexpr, head_stride: tl.constexpr, channel_stride: tl.constexpr,
    out_tile: tl.constexpr,
):
    batch_head = tl.program_id(0)
    head = batch_head % 8
    origin = batch_head // 8 * batch_stride + head * head_stride
    channels = tl.arange(0, 64)
    outputs = tl.program_id(1) * out_tile + tl.arange(0, out_tile)
    linear_dtype: tl.constexpr = up.dtype.element_ty

    input_value = tl.load(query + origin + channels * channel_stride)
    inputs = input_value.to(linear_dtype).to(tl.float32)
    up_weights = tl.load(up + channels[:, None] * 64 + channels[None, :]).to(tl.float32)
    hidden = tl.sum(up_weights * inputs[None, :], axis=1)
    hidden = (hidden + tl.load(up_bias + channels).to(tl.float32)).to(linear_dtype).to(tl.float32)
    hidden = ((0.5 * hidden) * (1.0 + libdevice.erf(0.7071067811865476 * hidden)))
    hidden = hidden.to(linear_dtype).to(tl.float32)

    down_weights = tl.load(down + outputs[:, None] * 64 + channels[None, :]).to(tl.float32)
    modulate = tl.sum(down_weights * hidden[None, :], axis=1)
    modulate = (modulate + tl.load(down_bias + outputs).to(tl.float32)).to(linear_dtype).to(tl.float32)
    modulate = libdevice.tanh(modulate).to(linear_dtype).to(tl.float32)
    modulate = (1.0 + modulate).to(linear_dtype).to(tl.float32)
    base_scales = tl.load(base + head * 64 + outputs).to(tl.float32)
    scales = (base_scales * modulate).to(linear_dtype).to(tl.float32)
    input_out = tl.load(query + origin + outputs * channel_stride).to(tl.float32)
    tl.store(result + batch_head * 64 + outputs, input_out * scales)



def cached_attention(query, key, value, key_scale, value_scale):
    """Reduce all context rows in tiles. The cache tensors stay in FP8."""
    members, heads, rows, width = key.shape
    block_rows = 256
    splits = triton.cdiv(rows, block_rows)
    weighted = torch.empty((members * heads, splits, width), dtype=torch.float32, device=query.device)
    maxima = torch.empty((members * heads, splits), dtype=torch.float32, device=query.device)
    normalizers = torch.empty_like(maxima)
    output = torch.empty(query.shape, dtype=query.dtype, device=query.device)

    _partial_cached_attention[(members * heads, splits)](
        query, key, value, key_scale, value_scale, weighted, maxima, normalizers,
        heads, rows, width, splits, 1 / math.sqrt(width),
        query.stride(0), query.stride(1), query.stride(3), *key.stride(), *value.stride(),
        block_rows, triton.next_power_of_2(width), num_warps=4,
    )
    merge_width = min(32, triton.next_power_of_2(width))
    _merge_attention[(members * heads, triton.cdiv(width, merge_width))](
        weighted, maxima, normalizers, output, width, splits,
        triton.next_power_of_2(splits), merge_width, num_warps=4,
    )
    return output


def modulate_query(query, packed_weights, dtype):
    """Apply the per-query ICL scale using the precomputed history scale."""
    output = torch.empty(query.shape, device=query.device, dtype=torch.promote_types(query.dtype, dtype))
    _modulate[(16, 2)](
        query, *packed_weights, output, query.stride(0), query.stride(1), query.stride(3),
        32, num_warps=4, enable_fp_fusion=False,
    )
    return output
