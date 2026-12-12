import inspect
import time

import joblib
import numpy as np


BOOSTERS = {"catboost", "lightgbm", "xgboost", "history_boost"}


def boost_input(dataset, history, rows, model_name):
    if model_name == "catboost":
        from catboost import FeaturesData
        # The categorical slots are the same fitted vocabulary available to the neural models.
        parts = dataset.category[rows]
        encoded = np.empty(parts.shape, dtype=object)
        for column in range(parts.shape[1]):
            lookup = np.array([str(i).encode("ascii") for i in range(parts[:, column].max(initial=0)+1)], dtype=object)
            encoded[:, column] = lookup[parts[:, column]]
        numeric = dataset.numeric[rows]
        if history is not None:
            numeric = np.concatenate((numeric, history[rows]), axis=1)
        return FeaturesData(
            num_feature_data=np.ascontiguousarray(numeric, dtype=np.float32),
            cat_feature_data=encoded if parts.shape[1] else None,
        )
    n_num = dataset.numeric.shape[1]
    n_cat = dataset.category.shape[1]
    n_hist = history.shape[1] if history is not None else 0
    values = np.empty((len(rows), n_num + n_cat + n_hist), dtype=np.float32)
    values[:, :n_num] = dataset.numeric[rows]
    values[:, n_num:n_num+n_cat] = dataset.category[rows]
    if history is not None:
        values[:, n_num+n_cat:] = history[rows]
    return values


def booster_scores(model, values, kind, threads):
    if kind == "catboost":
        return model.predict(values, prediction_type="RawFormulaVal", thread_count=threads)
    if kind in {"lightgbm", "history_boost"}:
        return model.predict(values, raw_score=True, validate_features=False, num_threads=threads)
    return model.predict(values, output_margin=True)


def fit_booster(dataset, history, config, checkpoint, train_rows=None, validation_rows=None):
    kind = config["model"]["name"]
    params = config["model"]["params"]
    seed, threads = config["seed"], config["threads"]
    device = config["resolved_device"]
    train = dataset.rows("train", config["train"].get("max_targets")) if train_rows is None else train_rows
    y = dataset.labels[train]
    validation = dataset.rows("val", config["evaluation"].get("max_targets")) if validation_rows is None else validation_rows
    numeric = dataset.numeric.shape[1]
    categorical = dataset.category.shape[1]
    categorical_indices = list(range(numeric, numeric+categorical))
    start = time.perf_counter()
    x = boost_input(dataset, history, train, kind)
    x_val = boost_input(dataset, history, validation, kind)
    y_val = dataset.labels[validation]
    preparation = time.perf_counter() - start
    if kind == "catboost":
        from catboost import CatBoostClassifier, Pool
        defaults = {
            "iterations": 250, "depth": 6, "random_seed": seed, "thread_count": threads,
            "allow_writing_files": False, "verbose": False, "task_type": "GPU" if device == "cuda" else "CPU",
        }
        model = CatBoostClassifier(**(defaults | params))
        x = Pool(x, y)
        arguments = {"eval_set": Pool(x_val, y_val), "use_best_model": False}
    elif kind in {"lightgbm", "history_boost"}:
        from lightgbm import LGBMClassifier
        defaults = {
            "n_estimators": 250, "random_state": seed, "n_jobs": threads, "verbosity": -1,
            "deterministic": device == "cpu", "force_col_wise": device == "cpu",
            "device_type": "gpu" if device == "cuda" else "cpu",
        }
        model = LGBMClassifier(**(defaults | params))
        arguments = {"categorical_feature": categorical_indices}
        if "eval_X" in inspect.signature(model.fit).parameters:
            arguments.update(eval_X=x_val, eval_y=y_val)
        else:
            arguments["eval_set"] = [(x_val, y_val)]
    else:
        from xgboost import XGBClassifier
        historical = history.shape[1] if history is not None else 0
        defaults = {
            "n_estimators": 250, "max_depth": 6, "random_state": seed, "n_jobs": threads, "tree_method": "hist",
            "enable_categorical": True, "feature_types": ["q"]*numeric + ["c"]*categorical + ["q"]*historical,
            "device": device,
        }
        model = XGBClassifier(**(defaults | params))
        arguments = {"eval_set": [(x_val, y_val)], "verbose": False}
    start = time.perf_counter()
    model.fit(x, None if kind == "catboost" else y, **arguments)
    elapsed = time.perf_counter() - start
    del x, x_val, arguments
    joblib.dump(model, checkpoint, compress=3)
    if kind == "catboost":
        trees = model.tree_count_
        leaves = int(model.get_tree_leaf_counts().sum())
        curve = model.get_evals_result()
    elif kind in {"lightgbm", "history_boost"}:
        trees = model.booster_.num_trees()
        leaves = sum(tree["num_leaves"] for tree in model.booster_.dump_model()["tree_info"])
        curve = model.evals_result_
    else:
        trees = model.get_booster().num_boosted_rounds()
        leaves = int((model.get_booster().trees_to_dataframe()["Feature"] == "Leaf").sum())
        curve = model.evals_result()
    return model, {"iterations": curve, "selection": "fixed_rounds"}, {"training_s": elapsed, "training_input_s": preparation,
                   "parameters": None, "fitted_trees": trees, "fitted_tree_leaves": leaves, "training_sampling_s": 0.0}
