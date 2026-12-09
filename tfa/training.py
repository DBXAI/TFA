"""Fit and score TFA models using PostgreSQL execution records."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import numpy as np
from tqdm import tqdm

from .dataset import encode_records, fit_feature_schema, read_records
from .foundation import SUMMARY_NAMES, fit_base, predict_base_oof
from .model import fit_correction, operator_matrix, predict_log_ms, q_error
from .operators import _ANCESTORS, fit_node_models


CONTEXT_FILE = "context.jsonl.gz"
METRIC_NAMES = ("median", "p90", "p95", "p99", "mean", "max")


def _fit_base(features, times, checkpoint, device, batch):
    return fit_base(
        features, times, checkpoint=checkpoint, device=device,
        allow_auto_download=checkpoint is None, query_batch_size=512 if batch else 192,
    )


def _write_context(path, training):
    with gzip.open(path, "wt", encoding="utf-8") as target:
        for qid, features, time in zip(training["qid"], training["query_features"],
                                       training["actual_ms"], strict=True):
            row = {"qid": str(qid), "query_features": features.tolist(), "actual_ms": float(time)}
            target.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def fit_workload_base(model_dir, *, checkpoint=None, device="auto", batch=False, heldout_ids=()):
    """Fit the frozen foundation model's context from saved training features and labels."""
    path = Path(model_dir) / CONTEXT_FILE
    features, times = [], []
    heldout_ids = set(heldout_ids)
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("qid") in heldout_ids:
                raise ValueError(f"Query {row['qid']!r} also occurs in the fitted training context.")
            features.append(row["query_features"])
            times.append(row["actual_ms"])
    return _fit_base(features, times, checkpoint, device, batch)


def _base_blocks(foundation, features, *, batch, quantiles=False):
    step = 512 if batch and foundation.backend == "cuda-fp8" else 192
    progress = tqdm(
        range(0, len(features), step), desc=f"Predicting with TabICLv2 ({foundation.backend})",
        unit="batch", disable=None, dynamic_ncols=True,
    )
    if quantiles:
        return np.concatenate([
            foundation.predict_quantiles(features[start:start + step], batch_cuda=batch)
            for start in progress
        ])
    return np.concatenate([
        foundation.predict(features[start:start + step], batch_cuda=batch).features
        for start in progress
    ])


def score_workload(data, model_dir, metadata, *, checkpoint=None, device="auto", batch=False, foundation=None):
    """Predict log-milliseconds with the workload's saved context and fitted trees."""
    if not len(data["qid"]):
        raise ValueError("No queries to predict.")
    if foundation is None:
        foundation = fit_workload_base(model_dir, checkpoint=checkpoint, device=device, batch=batch)
    features = data["query_features"]
    if foundation.backend != "cuda-fp8":
        with_base = dict(data, base_features=_base_blocks(foundation, features, batch=batch))
        return predict_log_ms(with_base, metadata, model_dir)

    from .acceleration.native import score_residual

    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(operator_matrix, data, metadata, model_dir, native=True)
        quantiles = _base_blocks(foundation, features, batch=batch, quantiles=True)
        operators = pending.result()
    return score_residual(
        features, quantiles, operators, metadata["correction_columns"], Path(model_dir) / "correction.txt",
    )


def train_workload(*, training_path, validation_path, model_dir, query_schema, group_names,
                   checkpoint=None, device="auto", batch=False):
    """Fit the operator and residual models, selecting rounds on validation queries."""
    model_dir = Path(model_dir)
    if model_dir.exists():
        raise FileExistsError(f"Choose a new model directory. Already exists: {model_dir}")
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_dir.parent) as temporary, tqdm(
        total=6, desc=f"Training {model_dir.name}", unit="stage", disable=None, dynamic_ncols=True,
    ) as progress:
        output = Path(temporary) / "models"
        output.mkdir()
        progress.set_postfix_str("encoding plans")
        feature_schema, categories = fit_feature_schema(read_records(training_path, labeled=True), query_schema)
        training = encode_records(
            read_records(training_path, labeled=True), feature_schema, query_schema, operator_labels=True,
        )
        if len(training["qid"]) < 4:
            raise ValueError("The four out-of-fold TabICLv2 fits require at least four successful training queries.")
        validation = encode_records(read_records(validation_path, labeled=True), feature_schema, query_schema)
        if len(np.intersect1d(training["qid"], validation["qid"])):
            raise ValueError("Training and validation data contain overlapping query IDs.")
        progress.update()

        if group_names is None:
            kinds = set(training["node_type"])
            group_names = ["all", *(f"type.{kind}" for kind in sorted(kinds))]
            group_names.extend(f"under.{kind}" for kind in _ANCESTORS[:-1] if kind in kinds)
            if training["one_time_filter"].any():
                group_names.append("under.One-Time Filter")

        metadata = {
            "feature_schema": feature_schema,
            "group_names": list(group_names),
            "node_categorical_indices": list(categories),
            "base_feature_names": list(SUMMARY_NAMES),
        }
        progress.set_postfix_str("fitting operator models")
        predictions, node_metadata = fit_node_models(
            training["node_features"], training["plan_rows"], training["actual_rows"], training["actual_loops"],
            training["parent"], output, categories,
        )
        training["rows"], training["counts"], training["probability"] = predictions
        metadata.update(node_metadata)
        progress.update()

        progress.set_postfix_str("TabICLv2 out-of-fold predictions")

        def mark_fold(done, total):
            progress.set_postfix_str(f"TabICLv2 out-of-fold predictions {done}/{total}")

        base = predict_base_oof(
            training["query_features"], training["actual_ms"], checkpoint=checkpoint, device=device,
            allow_auto_download=checkpoint is None, on_fold=mark_fold,
        )
        training["base_features"] = base.features
        del base
        progress.update()

        progress.set_postfix_str("predicting validation with the training context")
        foundation = _fit_base(training["query_features"], training["actual_ms"], checkpoint, device, batch)
        validation["base_features"] = _base_blocks(foundation, validation["query_features"], batch=batch)
        del foundation
        progress.update()

        progress.set_postfix_str("selecting residual rounds on validation")
        metadata["correction_columns"] = fit_correction(training, metadata, output, output, validation=validation)
        prediction = predict_log_ms(validation, metadata, output)
        count = len(validation["qid"])
        scores = q_error(validation, prediction, np.ones(count, dtype=bool))
        iterations = lgb.Booster(model_file=str(output / "correction.txt")).current_iteration()
        metadata["validation"] = {
            "queries": count, "correction_rounds": iterations,
            "q_error": dict(zip(METRIC_NAMES, scores.tolist(), strict=True)),
        }
        metadata["validation_qids"] = validation["qid"].tolist()
        progress.update()

        progress.set_postfix_str("saving models and training context")
        _write_context(output / CONTEXT_FILE, training)
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if model_dir.exists():
            raise FileExistsError(f"Choose a new model directory. Already exists: {model_dir}")
        output.rename(model_dir)
        progress.update()
    return metadata
