"""Evaluate the saved Table 1 models on their original test cohort."""

import gzip
import json

import numpy as np

from .dataset import encode_records
from .model import predict_log_ms, q_error


def table1_scores(records, model_dir, metadata, query_schema):
    """Use the archived foundation outputs and recompute the operator and residual predictions."""
    path = model_dir / "table1_base_features.jsonl.gz"
    base = {}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            qid = row["qid"]
            if qid in base:
                raise ValueError(f"Duplicate Table 1 query {qid!r} in {path}.")
            base[qid] = row["base_features"]

    plans = {}
    for record in records:
        qid = record["qid"]
        if qid in base:
            if qid in plans:
                raise ValueError(f"Duplicate query {qid!r} in the test split.")
            plans[qid] = record
    missing = base.keys() - plans.keys()
    if missing:
        raise ValueError(f"The test split is missing {len(missing)} Table 1 queries, including {min(missing)!r}.")

    data = encode_records((plans[qid] for qid in base), metadata["feature_schema"], query_schema)
    data["base_features"] = np.asarray(list(base.values()), dtype=np.float64)
    prediction = predict_log_ms(data, metadata, model_dir)
    count = len(data["qid"])
    return count, q_error(data, prediction, np.ones(count, dtype=bool))
