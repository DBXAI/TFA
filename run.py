"""Evaluate Table 1, refit the TFA correction, and predict query execution times."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from tfa.model import CORRECTION_ROUNDS, fit_correction, operator_matrix, predict_log_ms, q_error


ROOT = Path(__file__).resolve().parent
WORKLOADS = {"job": "JOB", "ceb": "CEB", "tpch": "TPC-H", "tpcds": "TPC-DS"}


@lru_cache(maxsize=1)
def read_query_schema():
    return json.loads((ROOT / "models" / "query_schema.json").read_text())


def read_arrays(path, *, workload=None):
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    features = arrays["query_features"]
    width = len(read_query_schema()["columns"])
    if features.ndim == 2 and features.shape[1] == width:
        return arrays
    if workload is not None and features.ndim == 2:
        active, reference = legacy_query_layout(workload)
        if features.shape[1] == len(active):
            aligned = np.broadcast_to(reference, (len(features), width)).copy()
            aligned[:, active] = features
            arrays["query_features"] = aligned
            return arrays
    raise ValueError(f"Expected {width} query features per row in {path}.")


@lru_cache(maxsize=len(WORKLOADS))
def legacy_query_layout(workload):
    """Recover pre-277 column positions and constants from the training context."""
    features = read_arrays(ROOT / "data" / workload / "train.npz")["query_features"]
    return np.flatnonzero(np.ptp(features, axis=0) > 0), features[0].copy()


def read_metadata(model_dir, correction_dir=None):
    metadata_path = model_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if correction_dir is not None:
        columns = json.loads((correction_dir / "columns.json").read_text())
        width = len(read_query_schema()["columns"])
        if isinstance(columns, list):
            active, _ = legacy_query_layout(model_dir.name)
            previous = np.asarray(columns, dtype=np.int64)
            query_columns = previous < len(active)
            aligned = previous + width - len(active)
            aligned[query_columns] = active[previous[query_columns]]
            columns = {"query_width": width, "columns": aligned.tolist()}
        if columns["query_width"] != width:
            raise ValueError("The fitted residual model uses an incompatible query layout.")
        metadata["correction_columns"] = columns["columns"]
    return metadata


def read_plans(path, metadata):
    """Encode EXPLAIN plans and their PostgreSQL settings from JSON records."""
    from tfa.features import encode_query

    query_schema = read_query_schema()
    ids, records = [], []
    node_offset = 0
    with path.open() as source:
        lines = (source.read(),) if path.suffix == ".json" else source
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                encoded = encode_query(
                    record["plan"], record["config"], metadata["feature_schema"], query_schema,
                )
                ids.append(str(record["qid"]))
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid plan record at line {line_number}: {error}") from error
            parent = encoded["parent"]
            parent[parent >= 0] += node_offset
            node_offset += len(parent)
            records.append(encoded)
    if not records:
        raise ValueError("The plan file is empty.")

    result = {name: np.concatenate([record[name] for record in records]) for name in records[0]
              if name != "query_features"}
    result["query_features"] = np.stack([record["query_features"] for record in records])
    result["qid"] = np.asarray(ids)
    return result


def evaluate(args):
    results = []
    workloads = (args.workload,) if args.workload else WORKLOADS
    for workload in tqdm(workloads, desc="Evaluating Table 1", unit="workload", disable=None):
        model_dir = ROOT / "models" / workload
        correction_dir = args.correction / workload if args.correction else None
        data = read_arrays(ROOT / "data" / workload / "test.npz")
        prediction = predict_log_ms(data, read_metadata(model_dir, correction_dir), model_dir, correction_dir)
        cohort = data["table1"]
        results.append((WORKLOADS[workload], int(cohort.sum()), q_error(data, prediction, cohort)))

    headers = ("Median", "P90", "P95", "P99", "Mean", "Max")
    print(f"{'Workload':<12} {'Queries':>7}" + "".join(f"{name:>9}" for name in headers))
    print("-" * 74)
    for workload, queries, metrics in results:
        print(f"{workload:<12} {queries:>7}" + "".join(f"{value:>9.3f}" for value in metrics))


def train(args):
    workloads = (args.workload,) if args.workload else WORKLOADS
    outputs = [(workload, args.output / workload) for workload in workloads]
    for _, output in outputs:
        if output.exists():
            raise FileExistsError(f"Choose a new output directory. Already exists: {output}")
    with tqdm(total=CORRECTION_ROUNDS * len(outputs), desc="Fitting corrections", unit="round", disable=None) as progress:
        def advance(_):
            progress.update()

        for workload, output in outputs:
            progress.set_postfix_str(WORKLOADS[workload])
            model_dir = ROOT / "models" / workload
            data = read_arrays(ROOT / "data" / workload / "train.npz")
            output.mkdir(parents=True)
            try:
                columns = fit_correction(data, read_metadata(model_dir), model_dir, output, advance)
                layout = {"query_width": data["query_features"].shape[1], "columns": columns}
                (output / "columns.json").write_text(json.dumps(layout) + "\n")
            except Exception:
                (output / "correction.txt").unlink(missing_ok=True)
                (output / "columns.json").unlink(missing_ok=True)
                output.rmdir()
                raise
    print(f"Saved {len(outputs)} correction model(s) to {args.output}")


def predict(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new prediction file. Already exists: {args.output}")
    model_dir = ROOT / "models" / args.workload
    correction_dir = args.correction / args.workload if args.correction else None
    metadata = read_metadata(model_dir, correction_dir)
    data = (
        read_plans(args.input, metadata) if args.input.suffix in (".json", ".jsonl")
        else read_arrays(args.input, workload=args.workload)
    )
    if not len(data["qid"]):
        raise ValueError("No queries to predict.")
    operators = None
    quantiles = None
    if args.checkpoint is not None or "base_features" not in data:
        from tfa.foundation import fit_base

        training = read_arrays(ROOT / "data" / args.workload / "train.npz")
        print("Preparing TabICLv2", flush=True)
        foundation = fit_base(training["query_features"], training["actual_ms"],
                              checkpoint=args.checkpoint, device=args.device,
                              allow_auto_download=args.checkpoint is None,
                              query_batch_size=512 if args.batch else 192)
        gpu = foundation.backend == "cuda-fp8"
        step = 512 if args.batch and gpu else 192
        blocks = range(0, len(data["qid"]), step)
        progress = tqdm(blocks, desc=f"Predicting · {foundation.backend}", unit="batch", disable=None)
        features = data["query_features"]
        with ThreadPoolExecutor(max_workers=1) as worker:
            if gpu:
                pending = worker.submit(operator_matrix, data, metadata, model_dir, native=True)
                quantiles = np.concatenate([
                    foundation.predict_quantiles(features[start:start + step], batch_cuda=args.batch)
                    for start in progress
                ])
                operators = pending.result()
            else:
                data["base_features"] = np.concatenate([
                    foundation.predict(features[start:start + step]).features for start in progress
                ])
    if quantiles is None:
        log_ms = predict_log_ms(data, metadata, model_dir, correction_dir)
    else:
        from tfa.acceleration.native import score_residual

        log_ms = score_residual(
            data["query_features"], quantiles, operators, metadata["correction_columns"],
            (correction_dir or model_dir) / "correction.txt",
        )
    output = args.output
    with output.open("x", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("query_id", "predicted_ms"))
        writer.writerows(zip(data["qid"], np.exp(log_ms)))
    print(f"Saved {len(log_ms):,} predictions to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("evaluate", help="Report the Q-errors for the Table 1 cohorts.")
    score.add_argument("--workload", choices=WORKLOADS)
    score.add_argument("--correction", type=Path, help="Directory of separately fitted corrections.")
    score.set_defaults(run=evaluate)

    fit = commands.add_parser("train", help="Refit the correction using supplied OOF features.")
    fit.add_argument("--workload", choices=WORKLOADS)
    fit.add_argument("--output", required=True, type=Path)
    fit.set_defaults(run=train)

    inference = commands.add_parser("predict", help="Predict query times in milliseconds.")
    inference.add_argument("--workload", required=True, choices=WORKLOADS)
    inference.add_argument("--input", required=True, type=Path, help="PostgreSQL plan .json/.jsonl or encoded .npz.")
    inference.add_argument("--output", required=True, type=Path, help="New predictions .csv file.")
    inference.add_argument("--correction", type=Path, help="Directory of separately fitted corrections.")
    inference.add_argument("--checkpoint", type=Path, help="Frozen TabICLv2 model for live base inference.")
    inference.add_argument("--device", default="auto", help="auto (default), cpu, cuda, or cuda:N.")
    inference.add_argument("--batch", action="store_true", help="Use vectorized CUDA batches of up to 512 queries.")
    inference.set_defaults(run=predict)

    args = parser.parse_args()
    try:
        args.run(args)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
