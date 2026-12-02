"""CUDA kernels for several independent queries sharing one frozen TFA context."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _cached_attention(
    query, key, value, key_scale, value_scale, output,
    queries: tl.constexpr, history: tl.constexpr,
    qb: tl.constexpr, qh: tl.constexpr, qm: tl.constexpr, qd: tl.constexpr,
    kb: tl.constexpr, kh: tl.constexpr, kn: tl.constexpr, kd: tl.constexpr,
    vb: tl.constexpr, vh: tl.constexpr, vn: tl.constexpr, vd: tl.constexpr,
    tile_query: tl.constexpr, tile_history: tl.constexpr, scale: tl.constexpr,
):
    head_index = tl.program_id(0)
    member, head = head_index // 8, head_index % 8
    m = tl.program_id(1) * tile_query + tl.arange(0, tile_query)
    n = tl.arange(0, tile_history)
    d = tl.arange(0, 64)
    q = tl.load(query + member * qb + head * qh + m[:, None] * qm + d[None, :] * qd,
                m[:, None] < queries, other=0).to(tl.float16)
    k_offsets = key.to(tl.pointer_type(tl.uint8)) + member * kb + head * kh + d[None, :] * kd
    v_offsets = value.to(tl.pointer_type(tl.uint8)) + member * vb + head * vh + d[None, :] * vd
    logit_scale = tl.load(key_scale + head_index) * scale
    output_scale = tl.load(value_scale + head_index)

    maximum = tl.full((tile_query,), -float('inf'), tl.float32)
    normalizer = tl.full((tile_query,), 0, tl.float32)
    accumulator = tl.full((tile_query, 64), 0, tl.float32)
    for tile in range(tl.cdiv(history, tile_history)):
        position = tile * tile_history + n
        k_bytes = tl.load(k_offsets + position[:, None] * kn, position[:, None] < history, other=0)
        v_bytes = tl.load(v_offsets + position[:, None] * vn, position[:, None] < history, other=0)
        k = k_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float16)
        v = v_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float16)
        logits = tl.dot(q, tl.trans(k)) * logit_scale
        logits = tl.where(position[None, :] < history, logits, -float('inf'))
        next_maximum = tl.maximum(maximum, tl.max(logits, axis=1))
        correction = tl.exp(maximum - next_maximum)
        probability = tl.exp(logits - next_maximum[:, None])
        accumulator = tl.dot(probability.to(tl.float16), v, accumulator * correction[:, None])
        normalizer = normalizer * correction + tl.sum(probability, axis=1)
        maximum = next_maximum

    result = accumulator * (output_scale / normalizer)[:, None]
    offset = (head_index * queries + m[:, None]) * 64 + d[None, :]
    tl.store(output + offset, result, m[:, None] < queries)


def cached_attention(query, key, value, *, key_scale, value_scale):
    if not (query.ndim == key.ndim == value.ndim == 4
            and query.is_cuda and query.device == key.device == value.device
            and query.shape[:2] == key.shape[:2] == (2, 8)
            and query.shape[-1] == key.shape[-1] == 64
            and key.shape == value.shape and key.shape[2] > 0
            and key.dtype == value.dtype == torch.float8_e4m3fn
            and query.dtype == torch.float16
            and key_scale.shape == value_scale.shape == (2, 8)
            and key_scale.is_contiguous() and value_scale.is_contiguous()):
        raise ValueError(f'Unexpected batched FP8 attention layout: {query.shape}, {query.dtype}')
    queries, history = query.shape[2], key.shape[2]
    result = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    _cached_attention[(16, triton.cdiv(queries, 32))](
        query, key, value, key_scale, value_scale, result, queries, history,
        *query.stride(), *key.stride(), *value.stride(), 32, 64, 1 / math.sqrt(64),
        num_warps=4, num_stages=2,
    )
    return result


@triton.jit
def _project_columns(source, weight, bias, output,
                     queries: tl.constexpr, features: tl.constexpr,
                     reserved: tl.constexpr, width: tl.constexpr,
                     member_stride: tl.constexpr, query_stride: tl.constexpr,
                     feature_stride: tl.constexpr, has_bias: tl.constexpr, tile: tl.constexpr):
    # The downstream column transformer expects [member, group, query, channel].
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    groups: tl.constexpr = features + reserved
    channel = offset % width
    query = offset // width % queries
    group = offset // (width * queries) % groups
    member = offset // (width * queries * groups)
    column = tl.maximum(group - reserved, 0)
    active = (member < 2) & (group >= reserved)
    origin = source + member * member_stride + query * query_stride
    dtype: tl.constexpr = weight.dtype.element_ty
    x0 = tl.load(origin + ((column + 1) % features) * feature_stride, active, other=-100)
    x1 = tl.load(origin + ((column + 2) % features) * feature_stride, active, other=-100)
    x2 = tl.load(origin + ((column + 4) % features) * feature_stride, active, other=-100)
    w0 = tl.load(weight + 3 * channel).to(tl.float32)
    w1 = tl.load(weight + 3 * channel + 1).to(tl.float32)
    w2 = tl.load(weight + 3 * channel + 2).to(tl.float32)
    value = x0.to(dtype).to(tl.float32) * w0
    value = value + x1.to(dtype).to(tl.float32) * w1
    value = value + x2.to(dtype).to(tl.float32) * w2
    if has_bias:
        value = value.to(dtype).to(tl.float32) + tl.load(bias + channel).to(tl.float32)
    missing = (x0 == -100) & (x1 == -100) & (x2 == -100)
    tl.store(output + offset, tl.where(missing, -100, value), member < 2)


def project_columns(rows, weight, bias, reserved):
    _, queries, features = rows.shape
    width = weight.shape[0]
    result = torch.empty((2, features + reserved, queries, width), dtype=weight.dtype, device=rows.device)
    _project_columns[(triton.cdiv(result.numel(), 256),)](
        rows, weight, weight if bias is None else bias, result, queries, features,
        reserved, width, *rows.stride(), bias is not None, 256, enable_fp_fusion=False,
    )
    return result


@triton.jit
def _rotate_rows(source, cosine, sine, output,
                 rows: tl.constexpr, inner: tl.constexpr, length: tl.constexpr,
                 outer_stride: tl.constexpr, inner_stride: tl.constexpr,
                 head_stride: tl.constexpr, position_stride: tl.constexpr,
                 channel_stride: tl.constexpr, arithmetic_dtype: tl.constexpr, tile: tl.constexpr):
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    channel = offset % 16
    position = offset // 16 % length
    head = offset // (16 * length) % 8
    row = offset // (16 * length * 8)
    base = ((row // inner) * outer_stride + (row % inner) * inner_stride
            + head * head_stride + position * position_stride)
    current = tl.load(source + base + channel * channel_stride, row < rows, other=0).to(tl.float32)
    opposite = tl.load(source + base + (channel ^ 8) * channel_stride, row < rows, other=0).to(tl.float32)
    opposite = tl.where(channel < 8, -opposite, opposite)
    cos = tl.load(cosine + position * 8 + channel % 8).to(tl.float32)
    sin = tl.load(sine + position * 8 + channel % 8).to(tl.float32)
    left = (current * cos).to(arithmetic_dtype).to(tl.float32)
    right = (opposite * sin).to(arithmetic_dtype).to(tl.float32)
    tl.store(output + offset, (left + right).to(arithmetic_dtype), row < rows)


def rotate_rows(tensor, cosine, sine, arithmetic_dtype):
    if tensor.ndim == 4:
        rows, inner, inner_stride = tensor.shape[0], 1, 0
    else:
        inner, inner_stride = tensor.shape[1], tensor.stride(1)
        rows = tensor.shape[0] * inner
    result = torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
    _rotate_rows[(triton.cdiv(result.numel(), 256),)](
        tensor, cosine, sine, result, rows, inner, tensor.shape[-2],
        tensor.stride(0), inner_stride, *tensor.stride()[-3:], arithmetic_dtype, 256,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _qass(query, up, up_bias, down, down_bias, base, output,
          queries: tl.constexpr, qb: tl.constexpr, qh: tl.constexpr,
          qm: tl.constexpr, qd: tl.constexpr, tile_rows: tl.constexpr):
    head_index = tl.program_id(0)
    m = tl.program_id(1) * tile_rows + tl.arange(0, tile_rows)
    d = tl.arange(0, 64)
    q = tl.load(query + head_index // 8 * qb + head_index % 8 * qh
                + m[:, None] * qm + d[None, :] * qd, m[:, None] < queries, other=0)
    dtype: tl.constexpr = up.dtype.element_ty
    weight_up = tl.load(up + d[None, :] * 64 + d[:, None])
    hidden = tl.dot(q.to(dtype), weight_up)
    hidden = (hidden + tl.load(up_bias + d)[None, :].to(tl.float32)).to(dtype).to(tl.float32)
    hidden = 0.5 * hidden * (1.0 + libdevice.erf(0.7071067811865476 * hidden))
    weight_down = tl.load(down + d[None, :] * 64 + d[:, None])
    modifier = tl.dot(hidden.to(dtype), weight_down)
    modifier = (modifier + tl.load(down_bias + d)[None, :].to(tl.float32)).to(dtype).to(tl.float32)
    modifier = libdevice.tanh(modifier).to(dtype).to(tl.float32)
    modifier = (1.0 + modifier).to(dtype)
    scale = tl.load(base + (head_index % 8) * 64 + d)
    scale = (modifier.to(tl.float32) * scale[None, :].to(tl.float32)).to(dtype).to(tl.float32)
    result = q.to(tl.float32) * scale
    offset = (head_index * queries + m[:, None]) * 64 + d[None, :]
    tl.store(output + offset, result, m[:, None] < queries)


def qass(query, packed, compute_dtype):
    queries = query.shape[2]
    result = torch.empty(query.shape, device=query.device, dtype=torch.promote_types(query.dtype, compute_dtype))
    _qass[(16, triton.cdiv(queries, 16))](
        query, *packed, result, queries, *query.stride(), 16, enable_fp_fusion=False,
    )
    return result


@triton.jit
def _linear_epilogue(source, weight, bias, residual, output,
                     rows: tl.constexpr, inputs: tl.constexpr, outputs: tl.constexpr,
                     has_bias: tl.constexpr, gelu: tl.constexpr,
                     tile_rows: tl.constexpr, tile_output: tl.constexpr, tile_input: tl.constexpr):
    m = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    n = tl.program_id(1) * tile_output + tl.arange(0, tile_output)
    k = tl.arange(0, tile_input)
    dtype: tl.constexpr = weight.dtype.element_ty
    accumulator = tl.full((tile_rows, tile_output), 0, tl.float32)
    for tile in range(tl.cdiv(inputs, tile_input)):
        index = tile * tile_input + k
        a = tl.load(source + m[:, None] * inputs + index[None, :],
                    (m[:, None] < rows) & (index[None, :] < inputs), other=0).to(dtype)
        b = tl.load(weight + n[None, :] * inputs + index[:, None],
                    (index[:, None] < inputs) & (n[None, :] < outputs), other=0)
        accumulator = tl.dot(a, b, accumulator)
    if has_bias:
        accumulator += tl.load(bias + n, n < outputs, other=0)[None, :].to(tl.float32)
    accumulator = accumulator.to(dtype).to(tl.float32)
    active = (m[:, None] < rows) & (n[None, :] < outputs)
    offset = m[:, None] * outputs + n[None, :]
    if gelu == 'none':
        accumulator = 0.5 * accumulator * (1.0 + libdevice.erf(0.7071067811865476 * accumulator))
    elif gelu == 'tanh':
        accumulator = 0.5 * accumulator * (1.0 + libdevice.tanh(
            0.7978845608028654 * (accumulator + 0.044715 * accumulator * accumulator * accumulator)))
    else:
        accumulator += tl.load(residual + offset, active, other=0).to(tl.float32)
    tl.store(output + offset, accumulator, active)


def linear_epilogue(source, weight, bias, *, approximate=None, residual=None):
    outputs, inputs = weight.shape
    rows = source.numel() // inputs
    result_dtype = weight.dtype if residual is None else torch.promote_types(residual.dtype, weight.dtype)
    result = torch.empty((*source.shape[:-1], outputs), dtype=result_dtype, device=source.device)
    _linear_epilogue[(triton.cdiv(rows, 16), triton.cdiv(outputs, 64))](
        source.contiguous(), weight, bias if bias is not None else weight,
        residual.contiguous() if residual is not None else weight, result, rows, inputs, outputs,
        bias is not None, approximate, 16, 64, 32, num_warps=4,
    )
    return result


@triton.jit
def _inverse_and_merge(raw, target, scaler, queries: tl.constexpr, member_stride: tl.constexpr,
                       query_stride: tl.constexpr, quantile_stride: tl.constexpr):
    query = tl.program_id(0)
    column = tl.arange(0, 128)
    valid = column < 99
    offset = query * query_stride + column * quantile_stride
    left = tl.load(raw + offset, valid, other=0).to(tl.float32)
    right = tl.load(raw + member_stride + offset, valid, other=0).to(tl.float32)
    scale = tl.load(scaler)
    mean = tl.load(scaler + 1)
    left = (left.to(tl.float64) * scale).to(tl.float32)
    right = (right.to(tl.float64) * scale).to(tl.float32)
    left = (left.to(tl.float64) + mean).to(tl.float32)
    right = (right.to(tl.float64) + mean).to(tl.float32)
    tl.store(target + query * 99 + column, (left + right) * 0.5, valid)


def inverse_and_merge(raw, output, scaler):
    queries = raw.shape[1]
    _inverse_and_merge[(queries,)](
        raw, output, scaler, queries, *raw.stride(), enable_fp_fusion=False, num_warps=4,
    )
