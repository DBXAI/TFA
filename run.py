"""Prepare PostgreSQL datasets, train TFA, and evaluate or predict query times."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASETS = ROOT / "data" / "dataset"
SAVED_MODELS = ROOT / "saved_models"
WORKLOADS = {"job": "JOB", "ceb": "CEB", "tpch": "TPC-H", "tpcds": "TPC-DS"}
SPLIT_EXTENSIONS = (".jsonl.gz", ".jsonl", ".json.gz", ".json")
COLUMNS = ("Median", "P90", "P95", "P99", "Mean", "Max")


@lru_cache(maxsize=1)
def read_query_schema():
    return json.loads((ROOT / "tfa" / "query_schema.json").read_text(encoding="utf-8"))


def workload_name(value):
    if value in ("", ".", "..") or Path(value).name != value:
        raise argparse.ArgumentTypeError("Use a workload name without directory components.")
    return value


def selected_workloads(args):
    return (args.workload,) if args.workload else WORKLOADS


def split_file(dataset, workload, split, *, single=False):
    directories = [dataset / workload]
    if single:
        directories.append(dataset)
    for folder in directories:
        for extension in SPLIT_EXTENSIONS:
            path = folder / f"{split}{extension}"
            if path.is_file():
                return path
    raise FileNotFoundError(
        f"No {split} JSONL or JSON file for {workload} under {dataset}."
    )


def workload_model(models, workload, *, single=False):
    path = models / workload
    if single and not (path / "metadata.json").is_file() and (models / "metadata.json").is_file():
        path = models
    return path


def progress_records(path, label, *, labeled):
    from tqdm import tqdm

    from tfa.dataset import read_records

    return tqdm(read_records(path, labeled=labeled), desc=label, unit="query",
                disable=None, dynamic_ncols=True)


def load_split(path, label, metadata):
    from tfa.dataset import encode_records

    return encode_records(
        progress_records(path, label, labeled=True), metadata["feature_schema"], read_query_schema(),
    )


def scoring_context(args, workload, directory, metadata, *, history=None, heldout_ids=()):
    from tfa.foundation import fit_base
    from tfa.training import CONTEXT_FILE, fit_workload_base

    options = model_options(args)
    if (directory / CONTEXT_FILE).is_file():
        foundation = fit_workload_base(directory, **options, heldout_ids=heldout_ids)
    else:
        if history is None:
            training_path = split_file(args.dataset, workload, "train", single=bool(args.workload))
            history = load_split(training_path, f"{workload} training context", metadata)
        foundation = fit_base(
            history["query_features"], history["actual_ms"], checkpoint=args.checkpoint,
            device=args.device, allow_auto_download=args.checkpoint is None,
            query_batch_size=512 if args.batch else 192,
        )
    return foundation


def model_options(args):
    return {"checkpoint": args.checkpoint, "device": args.device, "batch": args.batch}


def check_splits(paths):
    from tfa.dataset import read_records

    previous = set()
    for path in paths:
        ids = set()
        for row in read_records(path, labeled=True):
            qid = row["qid"]
            if qid in ids:
                raise ValueError(f"Duplicate query ID {qid!r} in {path}.")
            ids.add(qid)
        if not ids:
            raise ValueError(f"No successful measured queries in {path}.")
        overlap = previous.intersection(ids)
        if overlap:
            sample = min(overlap)
            raise ValueError(f"Query {sample!r} appears in more than one split ({path}).")
        previous.update(ids)


def print_scores(results):
    print(f"{'Workload':<12} {'Queries':>7}" + "".join(f"{name:>9}" for name in COLUMNS))
    print("-" * 74)
    for workload, count, metrics in results:
        name = WORKLOADS.get(workload, workload)
        print(f"{name:<12} {count:>7}" + "".join(f"{metric:>9.3f}" for metric in metrics))


def train(args):
    from tfa.training import METRIC_NAMES, train_workload

    if args.output.resolve().is_relative_to(SAVED_MODELS.resolve()):
        raise ValueError("Choose an output directory outside saved_models.")
    single = bool(args.workload)
    jobs = []
    for workload in selected_workloads(args):
        model_dir = args.output / workload
        if model_dir.exists():
            raise FileExistsError(f"Choose a new model directory. Already exists: {model_dir}")
        train_path, val_path, test_path = [
            split_file(args.dataset, workload, split, single=single)
            for split in ("train", "val", "test")
        ]
        check_splits((train_path, val_path, test_path))
        jobs.append((workload, model_dir, train_path, val_path))

    schema = read_query_schema()
    results = []
    for workload, model_dir, train_path, val_path in jobs:
        metadata = train_workload(
            training_path=train_path, validation_path=val_path, model_dir=model_dir,
            query_schema=schema, group_names=schema["groups_by_workload"].get(workload),
            **model_options(args),
        )
        stats = metadata["validation"]
        results.append((workload, stats["queries"], [stats["q_error"][key] for key in METRIC_NAMES]))
        print(f"Saved {workload} models to {model_dir} ({stats['correction_rounds']} correction rounds).")
    print("Validation Q-error")
    print_scores(results)


def evaluate(args):
    import numpy as np

    from tfa.model import q_error
    from tfa.table1 import table1_scores

    saved_root = SAVED_MODELS.resolve()
    model_path = args.models.resolve()
    bundled_models = model_path == saved_root or (
        args.workload is not None and model_path == saved_root / args.workload
    )
    official = (
        args.split == "test" and args.checkpoint is None
        and bundled_models and args.dataset.resolve() == DATASETS.resolve()
    )
    results = []
    single = bool(args.workload)
    for workload in selected_workloads(args):
        directory = workload_model(args.models, workload, single=single)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        path = split_file(args.dataset, workload, args.split, single=single)
        if official:
            records = progress_records(path, f"{workload} Table 1", labeled=True)
            count, metrics = table1_scores(records, directory, metadata, read_query_schema())
            results.append((workload, count, metrics))
            continue

        from tfa.training import CONTEXT_FILE, score_workload

        data = load_split(path, f"{workload} {args.split}", metadata)
        if args.split == "test" and set(data["qid"]).intersection(metadata.get("validation_qids", ())):
            raise ValueError(f"{workload} validation and test query IDs overlap.")

        history = None
        if not (directory / CONTEXT_FILE).is_file():
            training_path = split_file(args.dataset, workload, "train", single=single)
            history = load_split(training_path, f"{workload} training context", metadata)
            if len(np.intersect1d(history["qid"], data["qid"])):
                raise ValueError(f"{workload} training and {args.split} query IDs overlap.")
        foundation = scoring_context(args, workload, directory, metadata, history=history,
                                     heldout_ids=data["qid"])
        prediction = score_workload(data, directory, metadata, foundation=foundation, batch=args.batch)
        count = len(data["qid"])
        results.append((workload, count, q_error(data, prediction, np.ones(count, dtype=bool))))
        del foundation
    print("Table 1 Q-error" if official else f"{args.split.capitalize()} Q-error")
    print_scores(results)


def predict(args):
    import numpy as np

    from tfa.dataset import encode_records
    from tfa.training import score_workload

    if args.output.exists():
        raise FileExistsError(f"Choose a new prediction file. Already exists: {args.output}")
    directory = workload_model(args.models, args.workload, single=True)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    input_path = args.input
    if not input_path.exists() and input_path.parts[:1] == ("examples",):
        input_path = ROOT / "data" / input_path
    data = encode_records(
        progress_records(input_path, "Encoding queries", labeled=False),
        metadata["feature_schema"], read_query_schema(),
    )
    foundation = scoring_context(args, args.workload, directory, metadata)
    log_ms = score_workload(data, directory, metadata, foundation=foundation, batch=args.batch)
    with args.output.open("x", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(("query_id", "predicted_ms"))
        writer.writerows(zip(data["qid"], np.exp(log_ms), strict=True))
    print(f"Saved {len(log_ms):,} predictions to {args.output}")


def prepare_dataset(args):
    from data.prepare.prepare_data import prepare

    prepare(args, ROOT)


def add_model_options(parser, *, load_models=False, require_workload=False):
    parser.add_argument("--dataset", type=Path, default=DATASETS,
                        help="Root with workload folders containing train, val, and test JSONL or JSON.")
    parser.add_argument("--workload", type=workload_name, required=require_workload,
                        help="Workload folder name, such as job, ceb, tpch, or tpcds.")
    if load_models:
        parser.add_argument("--models", type=Path, default=SAVED_MODELS,
                            help="Model directory produced by train; defaults to saved_models.")
    parser.add_argument("--checkpoint", type=Path, help="Local pretrained TabICLv2 checkpoint.")
    parser.add_argument("--device", default="auto", help="auto (default), cpu, cuda, or cuda:N.")
    parser.add_argument("--batch", action="store_true", help="Use vectorized CUDA inference batches.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-data", help="Export collected pairs or prepare a new SQL pool.")
    prepare.add_argument("--sql-dir", type=Path, help="Input SQL root; omit to export the collected dataset.")
    prepare.add_argument("--output", required=True, type=Path, help="New dataset JSONL file.")
    prepare.set_defaults(run=prepare_dataset)

    fit = commands.add_parser(
        "train", help="Fit all TFA components from raw training and validation records.",
        epilog="Successful records need query_id, plan, config and runtime_ms. Training plans must also "
               "contain the Actual Rows and Actual Loops reported by PostgreSQL EXPLAIN ANALYZE.",
    )
    add_model_options(fit)
    fit.add_argument("--output", required=True, type=Path, help="Directory for the newly fitted workloads.")
    fit.set_defaults(run=train)

    assess = commands.add_parser(
        "evaluate", help="Score the saved Table 1 models or evaluate a newly fitted model.",
        epilog="With the bundled models and dataset, evaluate uses the original Table 1 cohort and "
               "archived base predictions. Selecting another model directory or checkpoint recomputes "
               "base predictions on the chosen split.",
    )
    add_model_options(assess, load_models=True)
    assess.add_argument("--split", choices=("test", "val"), default="test")
    assess.set_defaults(run=evaluate)

    inference = commands.add_parser("predict", help="Predict query times from PostgreSQL plans and settings.")
    add_model_options(inference, load_models=True, require_workload=True)
    inference.add_argument("--input", required=True, type=Path, help="PostgreSQL plan JSON or JSONL, optionally gzip.")
    inference.add_argument("--output", required=True, type=Path, help="New predictions CSV file.")
    inference.set_defaults(run=predict)

    args = parser.parse_args()
    try:
        checkpoint = getattr(args, "checkpoint", None)
        if checkpoint is not None and not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
        args.run(args)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
