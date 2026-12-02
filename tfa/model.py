"""Combine query, foundation-model, and operator features for runtime prediction."""

from pathlib import Path

import lightgbm as lgb
import numpy as np

from .operators import group_features, predict_nodes


NODE_FIELDS = ("parent", "node_type", "relationship", "plan_rows", "plan_width", "one_time_filter")
CORRECTION_ROUNDS = 200


def operator_matrix(data, metadata, model_dir, *, out_of_fold=False, native=False):
    """Return one vector of predicted operator features per query."""
    if "node_features" in data and not out_of_fold:
        node_predictions = predict_nodes(data["node_features"], data["plan_rows"], model_dir, metadata, native=native)
    else:
        node_predictions = (data["rows"], data["counts"], data["probability"])
    aggregate = group_features
    if native:
        from .acceleration.operator_state import group_features_native

        aggregate = group_features_native
    return aggregate(
        *node_predictions, *(data[name] for name in NODE_FIELDS), metadata["group_names"],
    )


def design_matrix(data, operator_features):
    """Build the residual regressor's input in training column order."""
    query = np.asarray(data["query_features"], dtype=np.float64)
    foundation = np.asarray(data["base_features"], dtype=np.float64)
    if (
        query.ndim != 2 or foundation.shape != (len(query), 7)
        or len(operator_features) != len(query) or np.shape(data["qid"]) != (len(query),)
    ):
        raise ValueError("Query IDs, query features, foundation features, and plans must align.")
    return np.column_stack((query, foundation, operator_features))


def _cosh_objective(prediction, dataset):
    error = prediction - dataset.get_label()
    return np.sinh(error), np.cosh(error)


def fit_correction(data, metadata, model_dir, output, callback=None):
    """Fit the correction on training queries using out-of-fold features."""
    features = design_matrix(data, operator_matrix(data, metadata, model_dir, out_of_fold=True))
    log_actual_ms = _log_actual(data, len(features))
    columns = np.flatnonzero(np.ptp(features, axis=0) > 0)
    if not len(columns):
        raise ValueError("Correction training requires at least one varying feature.")
    settings = dict(
        objective=_cosh_objective, metric="None", learning_rate=0.03, num_leaves=31,
        min_data_in_leaf=50, num_threads=8, seed=13, deterministic=True, force_col_wise=True,
        feature_fraction=1.0, bagging_fraction=1.0, bagging_freq=0, boost_from_average=False,
        verbosity=-1,
    )
    target = log_actual_ms - features[:, data["query_features"].shape[1]]
    training = lgb.Dataset(np.ascontiguousarray(features[:, columns]), label=target)
    callbacks = [callback] if callback is not None else None
    model = lgb.train(settings, training, num_boost_round=CORRECTION_ROUNDS, callbacks=callbacks)
    output = Path(output)
    model.save_model(str(output / "correction.txt"))
    return columns.tolist()


def predict_log_ms(data, metadata, model_dir, correction_dir=None):
    """Predict natural-log milliseconds using the frozen base and learned correction."""
    features = design_matrix(data, operator_matrix(data, metadata, model_dir))
    correction_dir = Path(correction_dir) if correction_dir is not None else Path(model_dir)
    model = lgb.Booster(model_file=str(correction_dir / "correction.txt"))
    matrix = np.ascontiguousarray(features[:, metadata["correction_columns"]])
    return data["base_features"][:, 0] + model.predict(matrix, num_threads=1)


def _log_actual(data, query_count):
    actual = np.asarray(data["actual_ms"], dtype=np.float64)
    if actual.shape != (query_count,) or not np.isfinite(actual).all() or np.any(actual <= 0):
        raise ValueError("Each query requires one positive, finite execution time in milliseconds.")
    return np.log(actual)


def q_error(data, prediction, mask):
    """Return median, P90, P95, P99, mean, and maximum Q-error for the selected queries."""
    mask = np.asarray(mask)
    if mask.dtype.kind != "b" or mask.shape != prediction.shape or not mask.any():
        raise ValueError("The evaluation mask must select at least one query.")
    error = np.exp(np.abs(prediction[mask] - _log_actual(data, len(prediction))[mask]))
    return np.r_[np.quantile(error, [0.5, 0.9, 0.95, 0.99]), error.mean(), error.max()]
