"""Fuse fixed TabICLv2 column grouping and its input projection on CUDA."""

from collections import OrderedDict
from types import MethodType

import torch
import triton
import triton.language as tl
from tabicl._model.layers import SkippableLinear


@triton.jit
def _project_groups(
    rows, weights, bias, output,
    input_stride: tl.constexpr, feature_stride: tl.constexpr,
    features: tl.constexpr, groups: tl.constexpr, reserved: tl.constexpr,
    width: tl.constexpr, has_bias: tl.constexpr, tile: tl.constexpr,
):
    pos = tl.program_id(0) * tile + tl.arange(0, tile)
    member = pos // (groups * width)
    group = pos // width % groups
    channel = pos % width
    column = tl.maximum(group - reserved, 0)
    active = member < 2
    original_group = active & (group >= reserved)
    start = rows + member * input_stride
    dtype: tl.constexpr = weights.dtype.element_ty
    x0 = tl.load(start + ((column + 1) % features) * feature_stride, original_group, other=-100.0)
    x1 = tl.load(start + ((column + 2) % features) * feature_stride, original_group, other=-100.0)
    x2 = tl.load(start + ((column + 4) % features) * feature_stride, original_group, other=-100.0)
    skipped = (x0 == -100.0) & (x1 == -100.0) & (x2 == -100.0)

    w0 = tl.load(weights + 3 * channel).to(tl.float32)
    w1 = tl.load(weights + 3 * channel + 1).to(tl.float32)
    w2 = tl.load(weights + 3 * channel + 2).to(tl.float32)
    z = x0.to(dtype).to(tl.float32) * w0
    z = z + x1.to(dtype).to(tl.float32) * w1
    z = z + x2.to(dtype).to(tl.float32) * w2
    if has_bias:
        # The fitted 3-wide AMP linear rounds its matrix product before
        # applying the bias. Keep that boundary across the fused projection.
        z = z.to(dtype).to(tl.float32) + tl.load(bias + channel).to(tl.float32)
    tl.store(output + pos, tl.where(skipped, -100.0, z), active)


def project_groups(rows, weight, bias, reserved):
    """Project two one-row views, including the original -100 CLS padding."""
    if rows.shape[1] > 1:
        from .batch_kernels import project_columns

        return project_columns(rows, weight, bias, reserved)
    features = rows.shape[-1]
    groups = features + reserved
    width = weight.shape[0]
    result = torch.empty((2, groups, 1, width), dtype=weight.dtype, device=rows.device)
    _project_groups[(triton.cdiv(result.numel(), 256),)](
        rows, weight, bias if bias is not None else weight, result,
        rows.stride(0), rows.stride(2), features, groups, reserved, width, bias is not None,
        256, num_warps=4, enable_fp_fusion=False,
    )
    return result


class ColumnProjection:
    def __init__(self, estimator):
        self.column = column = estimator.model_.col_embedder
        if (column.training or estimator.n_estimators != 2 or column.affine
                or column.feature_group not in (True, 'same') or column.feature_group_size != 3
                or column.reserve_cls_tokens != 4 or not isinstance(column.in_linear, SkippableLinear)
                or column.in_linear.skip_value != -100.0
                or tuple(column.in_linear.weight.shape) != (128, 3)):
            raise ValueError('Expected the fitted two-view TabICLv2 three-feature group projection')
        self.previous_bound = column.forward_with_cache
        self.feature_count = estimator.model_kv_cache_['power'].train_shape[-1]
        self.weights = {}

        def project_and_encode(rows, col_cache):
            linear = column.in_linear
            amp_dtype = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else rows.dtype
            key = (rows.device, amp_dtype)
            capturing = torch.cuda.is_current_stream_capturing()
            if key not in self.weights:
                if capturing:
                    raise RuntimeError('Warm up the column projection weights before graph capture')
                self.weights[key] = (linear.weight.detach().to(amp_dtype).contiguous(),
                                     linear.bias.detach().to(amp_dtype).contiguous() if linear.bias is not None else None)
            weight, bias = self.weights[key]
            projected = project_groups(rows, weight, bias, column.reserve_cls_tokens)
            return column.tf_col.forward_with_cache(projected, col_cache=col_cache,
                                                    use_cache=True, store_cache=False)

        def forward(instance, X, col_cache, y_train=None, use_cache=False, store_cache=True, mgr_config=None):
            if (not X.is_cuda or X.ndim != 3 or X.shape[0] != 2
                    or X.shape[-1] != self.feature_count or not use_cache or store_cache or y_train is not None
                    or mgr_config is None or instance.training):
                return self.previous_bound(X, col_cache, y_train=y_train, use_cache=use_cache,
                                           store_cache=store_cache, mgr_config=mgr_config)
            instance.inference_mgr.configure(**mgr_config)
            # The original single-row CUDA Graph already uses the non-batched manager.
            # Invoke it explicitly so the ungrouped input arrives under the same AMP policy.
            embeddings = instance.inference_mgr(project_and_encode,
                inputs=OrderedDict(rows=X, col_cache=col_cache), auto_batch=False)
            return embeddings.transpose(1, 2)

        self.wrapper = MethodType(forward, column)
        column.forward_with_cache = self.wrapper


def install(estimator):
    return ColumnProjection(estimator)
