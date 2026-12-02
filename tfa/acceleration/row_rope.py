"""Cache the frozen row position coefficients and fuse each Q/K rotation."""

from types import MethodType

import torch
import triton
import triton.language as tl


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_HEADS = 8
_WIDTH = 16


@triton.jit
def _rotate(source, cosine, sine, output,
            length: tl.constexpr, batch_stride: tl.constexpr, head_stride: tl.constexpr,
            position_stride: tl.constexpr, channel_stride: tl.constexpr,
            block: tl.constexpr, arithmetic_dtype: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    channel = offsets % 16
    position = offsets // 16 % length
    batch_head = offsets // (16 * length)
    head = batch_head % 8
    batch = batch_head // 8
    valid = batch_head < 16

    base = batch * batch_stride + head * head_stride + position * position_stride
    partner_channel = channel ^ 8
    current = tl.load(source + base + channel * channel_stride, valid, 0).to(tl.float32)
    partner = tl.load(source + base + partner_channel * channel_stride, valid, 0).to(tl.float32)
    partner = tl.where(channel < 8, -partner, partner)
    coefficient = position * 8 + channel % 8
    cos_value = tl.load(cosine + coefficient, valid, 0).to(tl.float32)
    sin_value = tl.load(sine + coefficient, valid, 0).to(tl.float32)

    # Match the two separately rounded products in the original position op.
    left = (current * cos_value).to(arithmetic_dtype).to(tl.float32)
    right = (partner * sin_value).to(arithmetic_dtype).to(tl.float32)
    tl.store(output + offsets, (left + right).to(arithmetic_dtype), valid)


def _coefficients(rope, tensor):
    """Use the original position, frequency and trigonometric arithmetic."""
    with torch.no_grad():
        positions = rope.get_seq_pos(tensor.shape[-2], device=tensor.device, dtype=tensor.dtype, offset=0)
        angles = torch.einsum('..., f -> ... f', positions.to(rope.freqs.dtype), rope.freqs)
        with torch.autocast('cuda', enabled=False):
            cosine, sine = angles.cos().contiguous(), angles.sin().contiguous()
    dtype = torch.promote_types(tensor.dtype, angles.dtype)
    types = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}
    return cosine, sine, types[dtype]


class RowRoPE:
    def __init__(self, estimator):
        row = estimator.model_.row_interactor
        encoder = row.tf_row
        self.rope = encoder.rope
        if (getattr(estimator, 'n_estimators', None) != 2 or row.training or row.num_cls != 4
                or row.embed_dim != 128 or len(encoder.blocks) != 3 or self.rope is None
                or self.rope.default_seq_dim != -2 or self.rope.interleaved or self.rope.use_xpos
                or self.rope.learned_freq or tuple(self.rope.freqs.shape) != (8,)
                or any(block.attn.num_heads != _HEADS for block in encoder.blocks)):
            raise ValueError('Expected the frozen two-view, three-layer row encoder and contiguous-half RoPE')
        self.original = self.rope.rotate_queries_or_keys
        cache = estimator.model_kv_cache_['power']
        self.lengths = (row.num_cls, cache.train_shape[-1] + row.num_cls)
        self.cache = {}

        def rotate(module, tensor, seq_dim=None, offset=0, scale=None):
            return self._forward(tensor, seq_dim, offset, scale)

        self.patched = MethodType(rotate, self.rope)
        self.rope.rotate_queries_or_keys = self.patched

    def _forward(self, tensor, seq_dim, offset, scale):
        if (tensor.ndim not in (4, 5)
                or tensor.shape[-3] != _HEADS or tensor.shape[-2] not in self.lengths
                or tensor.shape[-1] != _WIDTH or not tensor.is_cuda or tensor.dtype not in _FLOAT_DTYPES
                or seq_dim not in (None, -2) or offset != 0 or scale is not None):
            return self.original(tensor, seq_dim=seq_dim, offset=offset, scale=scale)
        length = tensor.shape[-2]
        amp = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else None
        key = (tensor.device, tensor.dtype, length, amp)
        capturing = torch.cuda.is_current_stream_capturing()
        if key not in self.cache:
            if capturing:
                raise RuntimeError('Prepare row RoPE coefficients before CUDA Graph capture')
            self.cache[key] = _coefficients(self.rope, tensor)
        cos, sin, dtype = self.cache[key]
        if tuple(tensor.shape[:-3]) not in ((2,), (2, 1)):
            from .batch_kernels import rotate_rows

            return rotate_rows(tensor, cos, sin, dtype)
        result = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
        _rotate[(triton.cdiv(result.numel(), 256),)](
            tensor, cos, sin, result, length, tensor.stride(0), tensor.stride(-3),
            tensor.stride(-2), tensor.stride(-1), 256, dtype, num_warps=4, enable_fp_fusion=False,
        )
        return result


def install(estimator):
    """Install before the first eager reference so the graph can reuse its tables."""
    return RowRoPE(estimator)
