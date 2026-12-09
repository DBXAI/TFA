"""Operator prediction and grouped execution features used for Table 1."""

from pathlib import Path

import numpy as np


_ANCESTORS = ("Limit", "Materialize", "Memoize", "Nested Loop", "One-Time Filter")
_STOP_OPERATORS = {"Gather", "Gather Merge", "Limit"}

# These positions are used only when reading previously encoded node arrays.
_LEGACY_NODE_WIDTH = 123
_COMPACT_LOCAL_NODE_WIDTH = 87
_LEGACY_UNUSED_NODE_COLUMNS = (61, *range(64, 83), 94, 106, 108)


def _restore_rows(log_residual, plan_rows):
    return np.expm1(np.maximum(np.log1p(plan_rows) + log_residual, 0.0))


def _restore_counts(log_counts):
    return np.expm1(np.maximum(log_counts, 0.0))


def predict_nodes(node_features, plan_rows, model_dir, metadata, *, native=False):
    """Predict rows per execution, initial execution counts, and execution probability."""
    import lightgbm as lgb

    node_features = np.asarray(node_features, dtype=np.float64)
    plan_rows = np.asarray(plan_rows, dtype=np.float64)
    if node_features.ndim != 2 or plan_rows.shape != (len(node_features),):
        raise ValueError("Node features and planner row estimates must align.")

    local_names = metadata.get("feature_schema", {}).get("node_feature_names", ())
    if node_features.shape[1] == _LEGACY_NODE_WIDTH and len(local_names) == _COMPACT_LOCAL_NODE_WIDTH:
        node_features = np.delete(node_features, _LEGACY_UNUSED_NODE_COLUMNS, axis=1)

    def predict(kind):
        columns = metadata["node_columns"][kind]
        if kind == "probability" and columns is None:
            return np.ones(len(plan_rows))
        if not len(plan_rows):
            return np.empty(0, dtype=np.float64)
        model = lgb.Booster(model_file=str(Path(model_dir) / f"{kind}.txt"))
        features = node_features[:, columns]
        if native:
            from .acceleration.native import predict_tree

            return predict_tree(model, features)
        return model.predict(features, num_threads=1)

    return (
        _restore_rows(predict("rows"), plan_rows),
        _restore_counts(predict("counts")),
        predict("probability"),
    )


def adjust_counts(rows, counts, parent, node_type, relationship, one_time_filter):
    """Adjust only the input-start relationships used by the Table 1 run."""
    rows = np.asarray(rows, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    parent = np.asarray(parent)
    node_type = np.asarray(node_type, dtype=str)
    relationship = np.asarray(relationship, dtype=str)
    one_time_filter = np.asarray(one_time_filter, dtype=bool)

    adjusted = counts.copy()
    adjusted[parent < 0] = 1.0
    blocked = np.zeros(len(parent), dtype=bool)
    outer_child = {}
    for child, owner in enumerate(parent):
        if owner < 0:
            continue
        role = relationship[child]
        blocked[child] = (
            blocked[owner]
            or node_type[owner] in _STOP_OPERATORS
            or one_time_filter[owner]
            or role in {"InitPlan", "SubPlan"}
        )
        if node_type[owner] == "Nested Loop" and role == "Outer":
            if owner in outer_child:
                raise ValueError("A Nested Loop has more than one direct outer child.")
            outer_child[owner] = child

    for child, owner in enumerate(parent):
        if owner < 0 or blocked[child]:
            continue
        kind, role = node_type[owner], relationship[child]
        if kind == "Nested Loop" and role == "Inner":
            if owner not in outer_child:
                raise ValueError("An eligible Nested Loop has no direct outer child.")
            adjusted[child] = adjusted[owner] * rows[outer_child[owner]]
        elif kind in {"Aggregate", "Nested Loop"} and role == "Outer":
            adjusted[child] = adjusted[owner]
    return adjusted


def _query_indices(parent):
    """Return each node's query index and the number of queries."""
    if parent.ndim != 1 or parent.dtype.kind not in "iu":
        raise ValueError("Parent indices must be a one-dimensional integer array.")
    if np.any(parent < -1) or np.any(parent >= np.arange(len(parent))):
        raise ValueError("Each nonroot node must follow its parent.")

    roots = np.flatnonzero(parent == -1)
    query_index = np.repeat(np.arange(len(roots)), np.diff(np.r_[roots, len(parent)]))
    has_parent = parent >= 0
    if np.any(query_index[parent[has_parent]] != query_index[has_parent]):
        raise ValueError("A parent must be in the same query as its child.")
    return query_index, len(roots)


def _group_membership(parent, node_type, one_time_filter, group_names):
    known_types = {name[5:] for name in group_names if name.startswith("type.")}
    own = np.column_stack([
        *((node_type == kind) & (kind in known_types) for kind in _ANCESTORS[:-1]),
        one_time_filter,
    ])
    ancestors = np.zeros_like(own)
    for node, owner in enumerate(parent):
        if owner >= 0:
            ancestors[node] = ancestors[owner] | own[owner]

    for group in group_names:
        if group == "all":
            yield np.ones(len(parent), dtype=bool)
        elif group.startswith("type."):
            yield node_type == group[5:]
        elif group.startswith("under.") and group[6:] in _ANCESTORS:
            yield ancestors[:, _ANCESTORS.index(group[6:])]
        else:
            raise ValueError(f"Unknown operator group: {group}")


def group_features(
    rows, counts, probability, parent, node_type, relationship,
    plan_rows, plan_width, one_time_filter, group_names,
):
    """Apply guarded count adjustment and return four columns per group in schema order."""
    parent = np.asarray(parent)
    query_index, query_count = _query_indices(parent)
    group_names = tuple(group_names)
    node_type = np.asarray(node_type, dtype=str)
    relationship = np.asarray(relationship, dtype=str)
    one_time_filter = np.asarray(one_time_filter, dtype=bool)
    rows = np.asarray(rows, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    probability = np.asarray(probability, dtype=np.float64)
    plan_rows = np.asarray(plan_rows, dtype=np.float64)
    plan_width = np.asarray(plan_width, dtype=np.float64)
    columns = (rows, counts, probability, node_type, relationship, plan_rows, plan_width, one_time_filter)
    if any(column.shape != parent.shape for column in columns):
        raise ValueError("Every node column must align with the parent indices.")
    if not group_names:
        return np.empty((query_count, 0), dtype=np.float64)

    counts = adjust_counts(rows, counts, parent, node_type, relationship, one_time_filter)
    total_rows = rows * counts
    total_bytes = total_rows * plan_width
    plan_bytes = plan_rows * plan_width
    output = []
    for group in _group_membership(parent, node_type, one_time_filter, group_names):
        query = query_index[group]
        size = np.bincount(query, minlength=query_count)
        probability_sum = np.bincount(query, weights=probability[group], minlength=query_count)
        activity_delta = np.divide(
            probability_sum, size, out=np.ones(query_count), where=size > 0,
        ) - 1
        count_delta = np.log1p(np.bincount(query, weights=counts[group], minlength=query_count)) - np.log1p(size)
        rows_delta = (
            np.log1p(np.bincount(query, weights=total_rows[group], minlength=query_count))
            - np.log1p(np.bincount(query, weights=plan_rows[group], minlength=query_count))
        )
        bytes_delta = (
            np.log1p(np.bincount(query, weights=total_bytes[group], minlength=query_count))
            - np.log1p(np.bincount(query, weights=plan_bytes[group], minlength=query_count))
        )
        output.extend((activity_delta, count_delta, rows_delta, bytes_delta))

    features = np.column_stack(output)
    if not np.isfinite(features).all():
        raise ValueError("Grouped operator features must be finite.")
    return features


def fit_node_models(
    node_features, plan_rows, actual_rows, actual_loops, parent, model_dir, categorical_indices,
):
    """Fit full-training heads and return three-fold OOF predictions and model metadata.

    Supply training queries in split order, with each plan's nodes contiguous and
    in parent-first order. Categorical indices refer to the complete node matrix.
    """
    import lightgbm as lgb
    from sklearn.model_selection import KFold

    node_features = np.asarray(node_features, dtype=np.float64)
    plan_rows = np.asarray(plan_rows, dtype=np.float64)
    actual_rows = np.asarray(actual_rows, dtype=np.float64)
    actual_loops = np.asarray(actual_loops, dtype=np.float64)
    parent = np.asarray(parent)
    query_index, query_count = _query_indices(parent)
    if node_features.ndim != 2 or len(node_features) != len(parent):
        raise ValueError("Node features must align with the parent indices.")
    if any(array.shape != parent.shape for array in (plan_rows, actual_rows, actual_loops)):
        raise ValueError("Training node labels and estimates must align with the parent indices.")
    if not np.isfinite(actual_loops).all() or np.any(actual_loops < 0):
        raise ValueError("Actual Loops must be finite and nonnegative.")
    active = actual_loops > 0
    if not np.isfinite(actual_rows[active]).all() or np.any(actual_rows[active] < 0):
        raise ValueError("Executed nodes require a finite, nonnegative Actual Rows value.")

    row_target = np.full(len(parent), np.nan)
    row_target[active] = np.log1p(actual_rows[active]) - np.log1p(plan_rows[active])
    targets = {
        "rows": row_target,
        "counts": np.log1p(actual_loops),
        "probability": active.astype(np.float64),
    }
    common_params = dict(
        learning_rate=0.05, num_leaves=31, min_data_in_leaf=20, lambda_l2=1,
        max_bin=255, num_threads=8, seed=13, deterministic=True,
        force_col_wise=True, verbosity=-1, feature_pre_filter=False,
    )
    parameters = {
        "rows": dict(common_params, objective="regression", metric="l2", num_threads=4),
        "counts": dict(common_params, objective="regression", metric="l2"),
        "probability": dict(common_params, objective="binary", metric="binary_logloss"),
    }
    folds = [
        (np.isin(query_index, fit), np.isin(query_index, held))
        for fit, held in KFold(n_splits=3, shuffle=True, random_state=13).split(np.arange(query_count))
    ]

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    categorical_indices = set(categorical_indices)
    predictions = {}
    node_columns = {}
    for kind, target in targets.items():
        if kind == "probability" and active.all():
            predictions[kind] = np.ones(len(parent))
            node_columns[kind] = None
            continue
        for fit_nodes, held_nodes in [*folds, (np.ones(len(parent), dtype=bool), None)]:
            fit_nodes = fit_nodes & np.isfinite(target)
            training = node_features[fit_nodes]
            labels = target[fit_nodes]
            if not len(training):
                raise ValueError(f"No training labels for the {kind} head.")
            if kind == "probability" and len(np.unique(labels)) != 2:
                raise ValueError("A probability-training fold is missing one of the two classes.")
            columns = np.flatnonzero(np.ptp(training, axis=0) > 0)
            if not len(columns):
                raise ValueError(f"No varying features for the {kind} head.")
            categorical = [i for i, column in enumerate(columns) if column in categorical_indices]
            training = training[:, columns]
            if kind == "counts":
                training = np.ascontiguousarray(training)
            model = lgb.train(
                parameters[kind], lgb.Dataset(training, label=labels, categorical_feature=categorical),
                num_boost_round=200,
            )
            if held_nodes is None:
                model.save_model(str(model_dir / f"{kind}.txt"))
                node_columns[kind] = columns.tolist()
            else:
                if kind not in predictions:
                    predictions[kind] = np.empty(len(parent), dtype=np.float64)
                predictions[kind][held_nodes] = model.predict(node_features[held_nodes][:, columns])

    return (
        _restore_rows(predictions["rows"], plan_rows),
        _restore_counts(predictions["counts"]),
        predictions["probability"],
    ), {"node_columns": node_columns}
