"""Load raw query records and assemble model features in query order."""

import gzip
import json
import math
from pathlib import Path

import numpy as np

from .features import _CATEGORIES, _PREDICATES, _walk, encode_query


_BASE_NODE_FEATURES = (
    "type_id", "relation_id", "index_id", "depth", "parent_local", "plan_rows",
    "plan_width", "startup_cost", "total_cost", "child_rows_sum", "child_width_max",
    "child_bytes_sum", "child_count", "parallel_aware", "inner_unique",
    *(f"has_{predicate}" for predicate in _PREDICATES),
    "workers_planned", "sort_pressure", "hash_pressure",
    *(f"predicate_charhash_{index}" for index in range(32)),
)


def _read_json(path):
    compressed = path.suffix == ".gz"
    extension = path.with_suffix("").suffix if compressed else path.suffix
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8") as source:
        if extension.lower() == ".json":
            try:
                contents = json.load(source)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}: {error}") from error
            if isinstance(contents, dict) and "samples" in contents:
                contents = contents["samples"]
            rows = contents if isinstance(contents, list) else [contents]
            for index, row in enumerate(rows, start=1):
                yield f"{path}, record {index}", row
        else:
            for number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                location = f"{path}, line {number}"
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {location}: {error}") from error
                yield location, row


def _root_plan(plan):
    if isinstance(plan, list):
        if not plan:
            raise ValueError("The PostgreSQL plan array is empty.")
        plan = plan[0]
    if isinstance(plan, dict):
        root = plan.get("Plan", plan)
        if isinstance(root, dict) and "Node Type" in root:
            return root
    raise ValueError("Expected a PostgreSQL plan with a root Node Type.")


def _elapsed_ms(value):
    if isinstance(value, bool):
        raise ValueError("Execution time must be a positive finite number in milliseconds.")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Execution time must be a positive finite number in milliseconds.")
    return result


def read_records(path, *, labeled=False):
    """Yield query ID, plan, settings and optional elapsed time from JSON or JSONL.

    A labeled split keeps successful measurements. Unlabeled input is suitable
    for live prediction and does not need an execution-time field.
    """
    for location, source in _read_json(Path(path)):
        try:
            if not isinstance(source, dict):
                raise ValueError("Expected a query object.")
            if labeled and source.get("status", "ok") != "ok":
                continue
            query_id = source.get("qid", source.get("query_id"))
            if not isinstance(query_id, (int, str)) or isinstance(query_id, bool) or not str(query_id).strip():
                raise ValueError("Expected a nonempty qid or query_id.")
            plan = source["plan"]
            _root_plan(plan)
            config = source["config"]
            if not isinstance(config, dict):
                raise ValueError("Expected a configuration object.")
            record = {"qid": str(query_id), "plan": plan, "config": config}
            if labeled:
                runtime = source["actual_ms"] if "actual_ms" in source else source["runtime_ms"]
                record["actual_ms"] = _elapsed_ms(runtime)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid query in {location}: {error}") from error
        yield record


def fit_feature_schema(records, query_schema):
    """Learn categorical IDs only from training plans and describe node columns."""
    values = {key: set() for key in _CATEGORIES}
    for record in records:
        try:
            for node, _, _ in _walk(_root_plan(record["plan"])):
                for key in _CATEGORIES:
                    if key in node:
                        values[key].add(str(node[key]))
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid training plan for {record['qid']}: {error}") from error
    if not values[_CATEGORIES[0]]:
        raise ValueError("Training data contains no query plans.")

    config_fields = query_schema["config_fields"]
    names = [*_BASE_NODE_FEATURES, *(f"config.{key}" for key in config_fields)]
    # The context appended by the encoder starts with the parent's type,
    # relation and index IDs, in the same order as the child's categories.
    config_start = len(_BASE_NODE_FEATURES)
    parent_start = len(names)
    categorical = [
        *range(len(_CATEGORIES)),
        *(config_start + index for index, key in enumerate(config_fields)
          if key in query_schema["config_enums"]),
        *range(parent_start, parent_start + len(_CATEGORIES)),
    ]
    schema = {
        "node_feature_names": names,
        "train_fitted_vocab": {
            key: {value: index for index, value in enumerate(sorted(items), start=1)}
            for key, items in values.items()
        },
    }
    return schema, categorical


def _operator_targets(plan):
    rows, loops = [], []
    for index, (node, _, _) in enumerate(_walk(_root_plan(plan))):
        count = float(node["Actual Loops"])
        row_value = float(node.get("Actual Rows", np.nan))
        if not math.isfinite(count) or count < 0:
            raise ValueError(f"Node {index} has invalid Actual Loops.")
        if count > 0 and (not math.isfinite(row_value) or row_value < 0):
            raise ValueError(f"Executed node {index} has invalid Actual Rows.")
        loops.append(count)
        rows.append(row_value)
    return np.asarray(rows, dtype=np.float64), np.asarray(loops, dtype=np.float64)


def encode_records(records, feature_schema, query_schema, *, operator_labels=False):
    """Encode the same node traversal used for operator targets and inference."""
    ids, times, queries = [], [], []
    node_offset = 0
    for record in records:
        qid = record["qid"]
        try:
            encoded = encode_query(record["plan"], record["config"], feature_schema, query_schema)
            if operator_labels:
                encoded["actual_rows"], encoded["actual_loops"] = _operator_targets(record["plan"])
            if operator_labels or "actual_ms" in record:
                times.append(_elapsed_ms(record["actual_ms"]))
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, IndexError) as error:
            raise ValueError(f"Invalid plan or labels for {qid}: {error}") from error

        parent = encoded["parent"]
        parent[parent >= 0] += node_offset
        node_offset += len(parent)
        queries.append(encoded)
        ids.append(qid)
    if not queries:
        raise ValueError("Dataset contains no eligible queries.")
    if times and len(times) != len(queries):
        raise ValueError("Execution times must be supplied for every query or omitted from all queries.")

    arrays = {
        name: np.concatenate([query[name] for query in queries])
        for name in queries[0]
        if name != "query_features"
    }
    arrays["query_features"] = np.stack([query["query_features"] for query in queries])
    arrays["qid"] = np.asarray(ids, dtype=str)
    if times:
        arrays["actual_ms"] = np.asarray(times, dtype=np.float64)
    return arrays
