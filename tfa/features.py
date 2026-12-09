"""Encode PostgreSQL plans and captured session parameters for Table 1."""

from collections import Counter
from functools import lru_cache
import re

import numpy as np


_PREDICATES = (
    "Filter", "Index Cond", "Recheck Cond", "Hash Cond", "Merge Cond",
    "Join Filter", "One-Time Filter",
)
_CATEGORIES = ("Node Type", "Relation Name", "Index Name")
_CONTEXTS = ("Limit", "Materialize", "Memoize", "Nested Loop", "One-Time Filter")
_CONTROLS = (
    "one_time_false", "one_time_true", "one_time_nonconstant", "initplan", "subplan",
    "cte_scan", "limit", "materialize", "memoize", "sort", "nested_loop",
    "aggregate", "hash", "append", "recursive_union",
)
_PARAMETER_REFERENCE = re.compile(r"\$[0-9]+\b")


def _walk(root):
    records = []
    stack = [(root, -1, 0)]
    while stack:
        node, parent, depth = stack.pop()
        index = len(records)
        records.append((node, parent, depth))
        stack.extend((child, index, depth + 1) for child in reversed(node.get("Plans", ())))
    return records


@lru_cache(maxsize=65536)
def _predicate_hash(text):
    source = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
    if len(source) == 0:
        return np.zeros(32, dtype=np.float64)
    if len(source) >= 3:
        bins = (source[:-2] * 65599 + source[1:-1] * 257 + source[2:]) % 32
    else:
        bins = source % 32
    return np.bincount(bins, minlength=32).astype(np.float64) / len(bins)


def _constant_filter(value):
    if value is None:
        return None
    literal = re.sub(r"[\s()]", "", str(value)).lower()
    if literal in ("false", "false::boolean", "'false'::boolean"):
        return "false"
    if literal in ("true", "true::boolean", "'true'::boolean"):
        return "true"
    return "nonconstant"


def _structure_features(records):
    subtree = np.asarray([
        (1.0, float(node.get("Plan Rows", 0.0)), float(node.get("Total Cost", 0.0)))
        for node, _, _ in records
    ], dtype=np.float64)
    child_indices = [[] for _ in records]
    for index, (_, parent, _) in enumerate(records):
        if parent >= 0:
            child_indices[parent].append(index)
    for index in range(len(records) - 1, -1, -1):
        _, parent, _ = records[index]
        if parent >= 0:
            subtree[parent] += subtree[index]

    groups = {name: [] for name in _CONTROLS}
    ancestors = np.zeros((len(records), 8), dtype=bool)
    intrinsic = np.zeros_like(ancestors)
    references, filter_lengths, row_products, cost_products = [], [], [], []
    parameters = 0
    for index, (node, parent, _) in enumerate(records):
        kind = node["Node Type"]
        predicate = _constant_filter(node.get("One-Time Filter"))
        relationship = node.get("Parent Relationship", "")
        subplan_name = str(node.get("Subplan Name", ""))
        initplan = relationship == "InitPlan" or subplan_name.startswith("InitPlan")
        subplan = relationship == "SubPlan" or subplan_name.startswith("SubPlan")
        matches = (
            predicate == "false", predicate == "true", predicate == "nonconstant",
            initplan, subplan, kind == "CTE Scan", kind == "Limit", kind == "Materialize",
            kind == "Memoize", kind in ("Sort", "Incremental Sort"), kind == "Nested Loop",
            kind == "Aggregate", kind == "Hash", kind in ("Append", "Merge Append"),
            kind == "Recursive Union",
        )
        for name, match in zip(_CONTROLS, matches):
            if match:
                groups[name].append(index)

        inner = (
            parent >= 0 and records[parent][0]["Node Type"] == "Nested Loop"
            and (
                relationship == "Inner"
                or len(child_indices[parent]) > 1 and child_indices[parent][1] == index
            )
        )
        intrinsic[index] = (
            predicate == "false", predicate is not None, kind == "Limit",
            kind == "Materialize", kind == "Memoize", initplan, subplan, inner,
        )
        if parent >= 0:
            ancestors[index] = ancestors[parent] | intrinsic[parent]
        if inner:
            ancestors[index, -1] = True
        if kind == "CTE Scan" and "CTE Name" in node:
            references.append(str(node["CTE Name"]))
        if predicate is not None:
            filter_lengths.append(len(str(node["One-Time Filter"])))
        parameters += sum(
            len(_PARAMETER_REFERENCE.findall(str(node.get(key, ""))))
            for key in (*_PREDICATES, "Subplan Name")
        )

        if kind == "Nested Loop":
            children = child_indices[index]
            outer = [child for child in children if records[child][0].get("Parent Relationship") == "Outer"]
            inner_nodes = [child for child in children if records[child][0].get("Parent Relationship") == "Inner"]
            outer = outer or children[:1]
            inner_nodes = inner_nodes or children[1:2]
            if outer and inner_nodes:
                outer_rows = float(records[outer[0]][0].get("Plan Rows", 0.0))
                row_products.append(outer_rows * subtree[inner_nodes[0], 1])
                cost_products.append(outer_rows * subtree[inner_nodes[0], 2])

    result = []
    for indices in groups.values():
        if indices:
            result.extend((
                len(indices), subtree[indices, 0].sum(), subtree[indices, 0].max(),
                subtree[indices, 1].sum(), subtree[indices, 1].max(), subtree[indices, 2].sum(),
            ))
        else:
            result.extend([0.0] * 6)
    result.extend(ancestors.sum(axis=0).tolist())
    result.extend((
        sum(row_products), max(row_products, default=0),
        sum(cost_products), max(cost_products, default=0),
    ))
    counts = Counter(references)
    result.extend((
        len(counts), max(counts.values(), default=0), sum(count > 1 for count in counts.values()),
        sum(filter_lengths), max(filter_lengths, default=0), parameters,
    ))
    return np.log1p(np.asarray(result, dtype=np.float64))


def _node_context(local, parent, operator_vocab, names):
    fields = ("type_id", "relation_id", "index_id", "plan_rows", "plan_width", "startup_cost", "total_cost")
    parent_columns = [names.index(name) for name in fields]
    operator_ids = local[:, names.index("type_id")].astype(int)
    own = np.column_stack([
        *(operator_ids == operator_vocab.get(kind, -999) for kind in _CONTEXTS[:-1]),
        local[:, names.index("has_One-Time Filter")] > 0,
    ])
    context = np.zeros((len(local), len(fields) + 1 + len(_CONTEXTS)))
    for node, owner in enumerate(parent):
        if owner >= 0:
            context[node, :len(fields)] = local[owner, parent_columns]
            context[node, len(fields)] = 1.0
            context[node, len(fields) + 1:] = context[owner, len(fields) + 1:] + own[owner]
    return np.column_stack((local, context))


def encode_query(plan, config, feature_schema, query_schema):
    """Encode a query in the shared feature order and its nodes for the fitted trees.

    The plan can be a PostgreSQL EXPLAIN FORMAT JSON list, a Plan wrapper, or
    a root node. Configuration values use the capture format, with numeric
    work_mem in kilobytes. The output node indices are local to this query.
    """
    wrapper = plan[0] if isinstance(plan, list) else plan
    root = wrapper.get("Plan", wrapper)
    records = _walk(root)
    vocab = feature_schema["train_fitted_vocab"]
    names = feature_schema["node_feature_names"]
    enums = query_schema["config_enums"]
    config_fields = query_schema["config_fields"]
    missing = set(config_fields).difference(config)
    if missing:
        raise ValueError(f"Missing session parameters: {', '.join(sorted(missing))}")
    config_features = []
    for key in config_fields:
        value = config[key]
        encoded = value if isinstance(value, (int, float)) else enums[key].get(str(value), 0)
        config_features.append(float(encoded))
    summaries = {kind: np.zeros(5, dtype=np.float64) for kind in query_schema["operator_types"]}
    sort_budget = float(config["work_mem"]) * 1024
    hash_budget = sort_budget * float(config["hash_mem_multiplier"])
    pressures = {"sort": [], "hash": []}
    predicate_hashes, feature_rows = [], []
    parents, types, relationships, one_time_filters = [], [], [], []

    for node, parent, depth in records:
        kind = node["Node Type"]
        rows, width = float(node["Plan Rows"]), float(node["Plan Width"])
        cost = float(node["Total Cost"])
        children = node.get("Plans", ())
        if kind in summaries:
            summary = summaries[kind]
            summary[0] += 1
            summary[1] += rows
            summary[2] = max(summary[2], rows)
            summary[3] += rows * width
            summary[4] += cost
        child_rows = sum(float(child["Plan Rows"]) for child in children)
        child_width = max((float(child["Plan Width"]) for child in children), default=0)
        child_bytes = sum(float(child["Plan Rows"]) * float(child["Plan Width"]) for child in children)
        first_bytes = float(children[0]["Plan Rows"]) * float(children[0]["Plan Width"]) if children else 0
        sort_pressure, hash_pressure = 0.0, 0.0
        if kind in ("Sort", "Incremental Sort"):
            sort_pressure = first_bytes / sort_budget
            pressures["sort"].append(sort_pressure)
        if kind == "Hash":
            hash_pressure = first_bytes / hash_budget
            pressures["hash"].append(hash_pressure)
        hashed = _predicate_hash(" | ".join(str(node[key]) for key in _PREDICATES if key in node))
        predicate_hashes.append(hashed)
        feature_rows.append([
            *(vocab[key].get(str(node.get(key, "")), 0) for key in _CATEGORIES),
            depth, parent, rows, width, float(node["Startup Cost"]), cost,
            child_rows, child_width, child_bytes, len(children),
            float(bool(node.get("Parallel Aware", False))), float(bool(node.get("Inner Unique", False))),
            *(float(key in node) for key in _PREDICATES),
            float(node.get("Workers Planned", 0)), sort_pressure, hash_pressure,
            *hashed, *config_features,
        ])
        parents.append(parent)
        types.append(kind)
        relationships.append(node.get("Parent Relationship", ""))
        one_time_filters.append(str(node.get("One-Time Filter", "")) != "")

    root_cost = float(root["Total Cost"])
    jit = config["jit"] == "on"
    threshold = float(config["jit_above_cost"])
    gate = jit and threshold >= 0 and root_cost > threshold
    jit_features = [jit, gate]
    for key in ("jit_inline_above_cost", "jit_optimize_above_cost"):
        local_threshold = float(config[key])
        jit_features.append(gate and local_threshold >= 0 and root_cost > local_threshold)
    pressure_features = []
    for samples in pressures.values():
        values = np.asarray(samples or [0.0], dtype=np.float64)
        pressure_features.extend((values.sum(), values.max(), np.log1p(values).sum(), np.log1p(values).max()))

    raw_query = np.concatenate((
        *summaries.values(),
        [root["Plan Rows"], root["Plan Width"], root["Startup Cost"], root_cost,
         len(records), max(depth for _, _, depth in records)],
        config_features, jit_features, pressure_features, np.mean(predicate_hashes, axis=0),
        _structure_features(records),
    ))
    local = np.asarray(feature_rows, dtype=np.float64)
    parent = np.asarray(parents, dtype=np.int64)
    query_x = raw_query[query_schema["columns"]]
    if not np.isfinite(query_x).all() or not np.isfinite(local).all():
        raise ValueError("Encoded query and node features must be finite.")
    return {
        "query_features": query_x,
        "node_features": _node_context(local, parent, vocab["Node Type"], names),
        "parent": parent,
        "node_type": np.asarray(types),
        "relationship": np.asarray(relationships),
        "plan_rows": local[:, names.index("plan_rows")],
        "plan_width": local[:, names.index("plan_width")],
        "one_time_filter": np.asarray(one_time_filters, dtype=bool),
    }
