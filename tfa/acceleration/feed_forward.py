"""Small static CUDA kernels for two-view, single-row TabICLv2 ICL inference."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


TORCH_FLOATS = (torch.float16, torch.bfloat16, torch.float32)
TRITON_TYPES = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}


@triton.jit
def _residual_layer_norm(
    residual, update, weight, bias, summed, normalized,
    width: tl.constexpr, size: tl.constexpr, epsilon: tl.constexpr,
    has_weight: tl.constexpr, has_bias: tl.constexpr,
):
    row = tl.program_id(0)
    indexes = tl.arange(0, size)
    mask = indexes < width
    offsets = row * width + indexes
    left = tl.load(residual + offsets, mask, 0).to(tl.float32)
    right = tl.load(update + offsets, mask, 0).to(tl.float32)
    # Keep the rounded residual for the final add, and normalize that same
    # value, as if the original torch.add tensor had been written and read.
    result = (left + right).to(summed.dtype.element_ty)
    tl.store(summed + offsets, result, mask)
    value = result.to(tl.float32)
    mean = tl.sum(value, axis=0) / width
    centered = tl.where(mask, value - mean, 0.0)
    variance = tl.sum(centered * centered, axis=0) / width
    normalized_value = centered * tl.rsqrt(variance + epsilon)
    if has_weight:
        normalized_value *= tl.load(weight + indexes, mask, 0).to(tl.float32)
    if has_bias:
        normalized_value += tl.load(bias + indexes, mask, 0).to(tl.float32)
    tl.store(normalized + offsets, normalized_value, mask)


@triton.jit
def _activated_linear(
    inputs, weights, bias, output,
    in_features: tl.constexpr, out_features: tl.constexpr,
    tile_in: tl.constexpr, tile_out: tl.constexpr,
    activation_type: tl.constexpr, has_bias: tl.constexpr, use_tanh: tl.constexpr,
):
    out_index = tl.program_id(0) * tile_out + tl.arange(0, tile_out)
    in_index = tl.arange(0, tile_in)
    in_mask = in_index < in_features
    out_mask = out_index < out_features
    weights_tile = tl.load(weights + out_index[:, None] * in_features + in_index[None, :],
                           out_mask[:, None] & in_mask[None, :], 0).to(activation_type).to(tl.float32)
    first = tl.load(inputs + in_index, in_mask, 0).to(activation_type).to(tl.float32)
    second = tl.load(inputs + in_features + in_index, in_mask, 0).to(activation_type).to(tl.float32)
    out_first = tl.sum(weights_tile * first[None, :], axis=1)
    out_second = tl.sum(weights_tile * second[None, :], axis=1)
    if has_bias:
        biases = tl.load(bias + out_index, out_mask, 0).to(activation_type).to(tl.float32)
        out_first += biases
        out_second += biases
    # Native linear1 writes its dtype before a separate GELU kernel reads it.
    # Preserve this cast even when computing both in one launch.
    out_first = out_first.to(activation_type).to(tl.float32)
    out_second = out_second.to(activation_type).to(tl.float32)
    if use_tanh:
        first_curve = libdevice.tanh(0.7978845608028654 * (out_first + 0.044715 * out_first * out_first * out_first))
        second_curve = libdevice.tanh(0.7978845608028654 * (out_second + 0.044715 * out_second * out_second * out_second))
    else:
        first_curve = libdevice.erf(0.7071067811865476 * out_first)
        second_curve = libdevice.erf(0.7071067811865476 * out_second)
    tl.store(output + out_index, (0.5 * out_first) * (1.0 + first_curve), out_mask)
    tl.store(output + out_features + out_index, (0.5 * out_second) * (1.0 + second_curve), out_mask)


def _eligible_input(tensor):
    return (tensor.is_cuda and tensor.ndim == 3 and tensor.shape[0] == 2
            and 0 < tensor.shape[-1] <= 1024 and tensor.dtype in TORCH_FLOATS
            and tensor.is_contiguous())


def _eligible_parameter(value, shape, device):
    return (value is None or (tuple(value.shape) == tuple(shape) and value.device == device
                              and value.dtype in TORCH_FLOATS and value.is_contiguous()))


def supports_residual_layer_norm(residual, update, norm):
    return (_eligible_input(residual) and _eligible_input(update) and residual.shape == update.shape
            and residual.device == update.device and type(norm) is torch.nn.LayerNorm
            and tuple(norm.normalized_shape) == (residual.shape[-1],)
            and math.isfinite(norm.eps) and norm.eps > 0
            and _eligible_parameter(norm.weight, norm.normalized_shape, residual.device)
            and _eligible_parameter(norm.bias, norm.normalized_shape, residual.device))


def residual_layer_norm(residual, update, norm):
    """Return the native-dtype residual and its LayerNorm in one CUDA launch."""
    if not supports_residual_layer_norm(residual, update, norm):
        raise ValueError('Expected two contiguous CUDA query rows and the original LayerNorm')
    width = residual.shape[-1]
    residual_dtype = torch.promote_types(residual.dtype, update.dtype)
    norm_dtype = torch.float32 if torch.is_autocast_enabled('cuda') else residual_dtype
    result = torch.empty(residual.shape, dtype=residual_dtype, device=residual.device)
    normalized = torch.empty(residual.shape, dtype=norm_dtype, device=residual.device)
    _residual_layer_norm[(residual.shape[0] * residual.shape[1],)](
        residual, update, norm.weight if norm.weight is not None else residual,
        norm.bias if norm.bias is not None else residual, result, normalized,
        width, triton.next_power_of_2(width), norm.eps, norm.weight is not None, norm.bias is not None,
        num_warps=4, enable_fp_fusion=False,
    )
    return result, normalized


def _linear_dtype(x):
    return torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else x.dtype


def supports_linear_gelu(x, linear, *, approximate='none'):
    if not (_eligible_input(x) and type(linear) is torch.nn.Linear and approximate in ('none', 'tanh')
            and x.shape[-1] == linear.in_features and 0 < linear.out_features <= 8192
            and _eligible_parameter(linear.weight, (linear.out_features, linear.in_features), x.device)
            and _eligible_parameter(linear.bias, (linear.out_features,), x.device)
            and _linear_dtype(x) in TORCH_FLOATS):
        return False
    return torch.is_autocast_enabled('cuda') or (x.dtype == linear.weight.dtype and
           (linear.bias is None or x.dtype == linear.bias.dtype))


def linear_gelu(x, linear, *, approximate='none', packed=None):
    """Fuse linear1 and GELU for the two query views."""
    if not supports_linear_gelu(x, linear, approximate=approximate):
        raise ValueError('Expected the original CUDA linear layer and two contiguous query rows')
    dtype = _linear_dtype(x)
    if x.shape[1] > 1:
        from .batch_kernels import linear_epilogue

        weight, bias = packed
        return linear_epilogue(x, weight, bias, approximate=approximate)
    result = torch.empty((*x.shape[:-1], linear.out_features), dtype=dtype, device=x.device)
    tile_out = 8
    _activated_linear[(triton.cdiv(linear.out_features, tile_out),)](
        x, linear.weight, linear.bias if linear.bias is not None else x, result, linear.in_features,
        linear.out_features, triton.next_power_of_2(linear.in_features), tile_out,
        TRITON_TYPES[dtype], linear.bias is not None, approximate == 'tanh',
        num_warps=4, enable_fp_fusion=False,
    )
    return result


def _linear_parameters(linear, dtype):
    weight = linear.weight.detach().to(dtype).contiguous()
    bias = linear.bias.detach().to(dtype).contiguous() if linear.bias is not None else None
    return weight, bias


@triton.jit
def _down_projection_residual(activation, weight, bias, residual, output,
                              tile_out: tl.constexpr, has_bias: tl.constexpr):
    inputs = tl.arange(0, 1024)
    outputs = tl.program_id(0) * tile_out + tl.arange(0, tile_out)
    matrix = tl.load(weight + outputs[:, None] * 1024 + inputs[None, :]).to(tl.float32)
    first = tl.load(activation + inputs).to(tl.float32)
    second = tl.load(activation + 1024 + inputs).to(tl.float32)
    first_down = tl.sum(matrix * first[None, :], axis=1)
    second_down = tl.sum(matrix * second[None, :], axis=1)
    if has_bias:
        bias_term = tl.load(bias + outputs).to(tl.float32)
        first_down += bias_term
        second_down += bias_term

    # The original linear writes its autocast dtype before residual addition.
    first_down = first_down.to(weight.dtype.element_ty).to(tl.float32)
    second_down = second_down.to(weight.dtype.element_ty).to(tl.float32)
    first_residual = tl.load(residual + outputs).to(tl.float32)
    second_residual = tl.load(residual + 512 + outputs).to(tl.float32)
    tl.store(output + outputs, first_down + first_residual)
    tl.store(output + 512 + outputs, second_down + second_residual)


class LinearResidual:
    """Pack the same frozen linear weights once and use a single CUDA launch per layer."""

    def __init__(self, linear, dtype=torch.float16, tile_out=2):
        if (type(linear) is not torch.nn.Linear or linear.training
                or (linear.in_features, linear.out_features) != (1024, 512)
                or not linear.weight.is_cuda or dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError('Expected a frozen CUDA ICL down projection from 1024 to 512')
        if tile_out not in (2, 4, 8, 16):
            raise ValueError('Expected a supported output tile width')
        self.dtype = dtype
        self.tile_out = tile_out
        self.weight = linear.weight.detach().to(dtype).contiguous()
        self.bias = linear.bias.detach().to(dtype).contiguous() if linear.bias is not None else None

    def __call__(self, activation, residual):
        native_dtype = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else activation.dtype
        if activation.shape[1] > 1:
            from .batch_kernels import linear_epilogue

            return linear_epilogue(activation, self.weight, self.bias, residual=residual)
        if (tuple(activation.shape) != (2, 1, 1024) or tuple(residual.shape) != (2, 1, 512)
                or activation.device != self.weight.device or residual.device != activation.device
                or activation.dtype != self.dtype or native_dtype != self.dtype
                or residual.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or not activation.is_contiguous() or not residual.is_contiguous()):
            raise ValueError('Expected two contiguous frozen ICL activation and residual rows at the packed dtype')
        output = torch.empty(residual.shape, dtype=torch.promote_types(residual.dtype, self.dtype),
                             device=residual.device)
        _down_projection_residual[(512 // self.tile_out,)](
            activation, self.weight, self.bias if self.bias is not None else self.weight, residual, output,
            self.tile_out, self.bias is not None, num_warps=4, enable_fp_fusion=False,
        )
        return output


def install(estimator, cache):
    """Fuse the residual, normalization, and two ICL feed-forward projections."""
    from types import MethodType

    blocks = estimator.model_.icl_predictor.tf_icl.blocks
    if len(blocks) != 12 or set(cache.icl_cache.kv) != set(range(len(blocks))):
        raise ValueError("Expected the fitted twelve-layer ICL cache.")

    def patch(block):
        activation = block.activation
        if activation is torch.nn.functional.gelu:
            approximation = "none"
        elif type(activation) is torch.nn.GELU:
            approximation = activation.approximate
        else:
            raise ValueError("The ICL feed-forward block requires GELU.")
        if not block.norm_first or block.training:
            raise ValueError("Expected a frozen, pre-normalized ICL block.")
        down = LinearResidual(block.linear2)
        up = _linear_parameters(block.linear1, torch.float16)

        def forward(instance, q, k=None, v=None, cached_kv=None, key_padding_mask=None,
                    attn_mask=None, train_size=None, rope=None, need_kv=False):
            if (cached_kv is None or q.ndim != 3 or q.shape[0] != 2
                    or key_padding_mask is not None or attn_mask is not None or need_kv
                    or train_size is not None):
                raise ValueError("Expected two one-query views and their full ICL cache.")
            attention = instance._attn_block(instance.norm1(q), cached_kv=cached_kv, rope=rope)
            residual, normalized = residual_layer_norm(q, attention, instance.norm2)
            activated = linear_gelu(normalized, instance.linear1, approximate=approximation, packed=up)
            return down(activated, residual)

        block.forward = MethodType(forward, block)

    for block in blocks:
        patch(block)
