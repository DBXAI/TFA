"""Run both view forwards and the quantile merge in one CUDA Graph."""

from threading import Lock

import numpy as np
import torch

from .batch_kernels import inverse_and_merge


class QuantileGraph:
    """Keep fitted context on device and replay each new request through static buffers."""

    def __init__(self, estimator, cache):
        self.estimator = estimator
        self.cache = cache
        self.device = next(iter(cache.icl_cache.kv.values())).key.device
        self.single = self._buffers(1)
        self.batch = None
        scaler = estimator.y_scaler_
        self.scaler = torch.tensor([scaler.scale_[0], scaler.mean_[0]], dtype=torch.float64, device=self.device)
        self.graph = None
        self.alphas = None
        self.lock = Lock()

    def _buffers(self, count):
        input_cpu = torch.empty((2, count, self.cache.train_shape[2]), dtype=torch.float32, pin_memory=True)
        output_cpu = torch.empty((count, 99), dtype=torch.float32, pin_memory=True)
        return (input_cpu, output_cpu, torch.empty_like(input_cpu, device=self.device),
                torch.empty_like(output_cpu, device=self.device))

    def _forward(self, input_gpu, output_gpu):
        raw = self.estimator.model_.predict_stats_with_cache(
            X_test=input_gpu, output_type="quantiles", alphas=self.alphas,
            cache=self.cache, inference_config=self.estimator.inference_config_,
        )
        if raw.shape != (2, input_gpu.shape[1], 99):
            raise ValueError("Expected 99 quantiles for each of the two fitted views.")
        inverse_and_merge(raw, output_gpu, self.scaler)

    def _capture(self, stream):
        warmup = torch.cuda.Stream(device=self.device)
        warmup.wait_stream(stream)
        with torch.cuda.stream(warmup):
            for _ in range(3):
                self._forward(*self.single[2:])
        stream.wait_stream(warmup)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=warmup):
            self._forward(*self.single[2:])
        stream.wait_stream(warmup)
        self.graph = graph

    def predict(self, query, output_type="quantiles", alphas=None):
        if output_type != "quantiles" or alphas is None or len(alphas) != 99:
            raise ValueError("The CUDA path requires the 99 TFA quantile levels.")
        query = np.asarray(query)
        if query.ndim != 2 or query.shape[1] != self.estimator.n_features_in_ or not 1 <= len(query) <= 512:
            raise ValueError("Expected 1–512 encoded queries.")
        with self.lock, torch.cuda.device(self.device), torch.no_grad():
            levels = tuple(alphas)
            if self.alphas is not None and levels != self.alphas:
                raise ValueError("Quantile levels cannot change after CUDA Graph capture.")
            self.alphas = levels
            if len(query) == 1:
                input_cpu, output_cpu, input_gpu, output_gpu = self.single
            else:
                if self.batch is None or self.batch[0].shape[1] != len(query):
                    self.batch = self._buffers(len(query))
                input_cpu, output_cpu, input_gpu, output_gpu = self.batch

            encoded = self.estimator.X_encoder_.transform(query)
            views = self.estimator.ensemble_generator_.transform(encoded, mode="test")["power"][0]
            if views.shape != input_cpu.shape:
                raise ValueError("Inference features differ from the fitted view layout.")
            np.copyto(input_cpu.numpy(), views, casting="unsafe")

            stream = torch.cuda.current_stream(self.device)
            input_gpu.copy_(input_cpu, non_blocking=True)
            if len(query) == 1:
                if self.graph is None:
                    self._capture(stream)
                self.graph.replay()
            else:
                self._forward(input_gpu, output_gpu)
            output_cpu.copy_(output_gpu, non_blocking=True)
            stream.synchronize()
            return output_cpu.numpy().copy()
