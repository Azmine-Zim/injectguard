"""Run course-classifier experiments for prompt-injection and jailbreak detection."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from association import class_association_rules, top_class_tokens
from features import FeatureExtractor, keyword_baseline_predict
from metrics_utils import classification_metrics, decision_scores

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
SEED = 42


def load_split(task: str) -> dict[str, pd.DataFrame]:
    folder = PROCESSED / task
    return {
        split: pd.read_csv(folder / f"{split}.csv")
        for split in ("train", "val", "test")
    }


def concat_train_val(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([splits["train"], splits["val"]], ignore_index=True)


def make_model(name: str, params: dict | None = None):
    params = params or {}
    if name == "majority":
        return DummyClassifier(strategy="most_frequent", random_state=SEED)
    if name == "naive_bayes":
        return MultinomialNB(alpha=params.get("alpha", 1.0))
    if name == "decision_tree":
        return DecisionTreeClassifier(
            criterion="entropy",
            max_depth=params.get("max_depth", 20),
            min_samples_leaf=params.get("min_samples_leaf", 2),
            random_state=SEED,
        )
    if name == "svm":
        return LinearSVC(C=params.get("C", 1.0), random_state=SEED, max_iter=20000, dual="auto")
    if name == "knn":
        return KNeighborsClassifier(
            n_neighbors=params.get("n_neighbors", 5),
            metric="cosine",
            weights=params.get("weights", "distance"),
        )
    if name == "bagging":
        tree = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=params.get("max_depth", 20),
            random_state=SEED,
        )
        return BaggingClassifier(
            estimator=tree,
            n_estimators=params.get("n_estimators", 25),
            random_state=SEED,
            n_jobs=-1,
        )
    if name == "adaboost":
        stump = DecisionTreeClassifier(max_depth=1, random_state=SEED)
        return AdaBoostClassifier(
            estimator=stump,
            n_estimators=params.get("n_estimators", 50),
            learning_rate=params.get("learning_rate", 0.8),
            random_state=SEED,
        )
    raise ValueError(name)


def fit_eval(model_name, feature_kind, train_df, eval_df, label_col, average, params=None):
    extractor = FeatureExtractor(kind=feature_kind)
    t0 = time.perf_counter()
    X_train = extractor.fit_transform(train_df["text"])
    X_eval = extractor.transform(eval_df["text"])
    y_train = train_df[label_col].to_numpy()
    y_eval = eval_df[label_col].to_numpy()

    if model_name == "keyword":
        y_pred = keyword_baseline_predict(eval_df["text"])
        scores = y_pred.astype(float)
        fit_time = 0.0
        pred_time = time.perf_counter() - t0
        metrics = classification_metrics(y_eval, y_pred, scores=scores, average=average)
        metrics.update(
            {
                "model": model_name,
                "features": "lexical_rules",
                "fit_seconds": fit_time,
                "predict_seconds": pred_time,
                "n_features": 0,
            }
        )
        return metrics, extractor, None

    model = make_model(model_name, params)
    fit_start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - fit_start
    pred_start = time.perf_counter()
    y_pred = model.predict(X_eval)
    scores = decision_scores(model, X_eval)
    pred_time = time.perf_counter() - pred_start
    metrics = classification_metrics(y_eval, y_pred, scores=scores, average=average)
    metrics.update(
        {
            "model": model_name,
            "features": feature_kind,
            "params": params or {},
            "fit_seconds": fit_time,
            "predict_seconds": pred_time,
            "n_features": int(X_train.shape[1]),
        }
    )
    return metrics, extractor, model


def tune_on_val(model_name, feature_kind, train_df, val_df, label_col, average, grid):
    best = None
    trials = []
    for params in grid:
        metrics, _, _ = fit_eval(
            model_name, feature_kind, train_df, val_df, label_col, average, params=params
        )
        trials.append({"params": params, "val_f1": metrics["f1"], "val_accuracy": metrics["accuracy"]})
        if best is None or metrics["f1"] > best["val_f1"]:
            best = {"params": params, "val_f1": metrics["f1"], "val_accuracy": metrics["accuracy"]}
    return best, trials


def cross_validate(model_name, feature_kind, df, label_col, average, params=None, folds=5):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    rows = []
    X_text = df["text"].tolist()
    y = df[label_col].to_numpy()
    for fold, (tr, te) in enumerate(skf.split(X_text, y), start=1):
        train_df = df.iloc[tr]
        test_df = df.iloc[te]
        metrics, _, _ = fit_eval(
            model_name, feature_kind, train_df, test_df, label_col, average, params=params
        )
        metrics["fold"] = fold
        rows.append(metrics)
    summary = {
        "model": model_name,
        "features": feature_kind,
        "params": params or {},
        "folds": folds,
        "accuracy_mean": float(np.mean([r["accuracy"] for r in rows])),
        "accuracy_std": float(np.std([r["accuracy"] for r in rows])),
        "f1_mean": float(np.mean([r["f1"] for r in rows])),
        "f1_std": float(np.std([r["f1"] for r in rows])),
        "precision_mean": float(np.mean([r["precision"] for r in rows])),
        "recall_mean": float(np.mean([r["recall"] for r in rows])),
        "fold_metrics": rows,
    }
    return summary


def top_linear_features(extractor, model, top_k=15):
    if not hasattr(model, "coef_"):
        return []
    names = extractor.feature_names()
    coef = np.asarray(model.coef_)
    if coef.ndim == 1 or coef.shape[0] == 1:
        weights = coef.ravel()
        order_pos = np.argsort(weights)[::-1][:top_k]
        order_neg = np.argsort(weights)[:top_k]
        return {
            "positive": [{"feature": names[i], "weight": float(weights[i])} for i in order_pos],
            "negative": [{"feature": names[i], "weight": float(weights[i])} for i in order_neg],
        }
    out = {}
    for class_idx, row in enumerate(coef):
        order = np.argsort(row)[::-1][:top_k]
        out[str(class_idx)] = [{"feature": names[i], "weight": float(row[i])} for i in order]
    return out


def run_task(task_name: str, label_col: str, average: str, positive_name: str | None):
    splits = load_split(task_name)
    train, val, test = splits["train"], splits["val"], splits["test"]
    train_val = concat_train_val(splits)

    model_grids = {
        "naive_bayes": [{"alpha": a} for a in (0.1, 0.5, 1.0, 2.0)],
        "decision_tree": [{"max_depth": d} for d in (5, 10, 20, None)],
        "svm": [{"C": c} for c in (0.1, 0.5, 1.0, 2.0, 5.0)],
        "knn": [{"n_neighbors": k} for k in (3, 5, 11, 21)],
        "bagging": [{"n_estimators": n} for n in (10, 25, 50)],
        "adaboost": [{"n_estimators": n} for n in (25, 50, 100)],
    }

    results = {
        "task": task_name,
        "label_col": label_col,
        "average": average,
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "tuning": {},
        "test_metrics": [],
        "cv": [],
        "ablation_features": [],
        "ablation_models": [],
    }

    # Baselines on test, trained/fitted using train+val where needed.
    for baseline in ("majority", "keyword"):
        if baseline == "keyword" and average != "binary":
            continue
        metrics, _, _ = fit_eval(baseline, "tfidf", train_val, test, label_col, average)
        results["test_metrics"].append(metrics)

    if average == "binary":
        # Length-only baseline: longer prompts are more often malicious in these corpora.
        thresh = float(train_val["text"].str.len().median())
        y_pred = (test["text"].str.len() >= thresh).astype(int).to_numpy()
        y_eval = test[label_col].to_numpy()
        length_metrics = classification_metrics(y_eval, y_pred, scores=test["text"].str.len().to_numpy(), average="binary")
        length_metrics.update(
            {
                "model": "length",
                "features": "char_length",
                "fit_seconds": 0.0,
                "predict_seconds": 0.0,
                "n_features": 1,
                "threshold": thresh,
            }
        )
        results["test_metrics"].append(length_metrics)

    best_params = {}
    for model_name, grid in model_grids.items():
        best, trials = tune_on_val(
            model_name, "tfidf", train, val, label_col, average, grid
        )
        best_params[model_name] = best["params"]
        results["tuning"][model_name] = {"best": best, "trials": trials}
        metrics, extractor, model = fit_eval(
            model_name,
            "tfidf",
            train_val,
            test,
            label_col,
            average,
            params=best["params"],
        )
        results["test_metrics"].append(metrics)
        if model_name in {"naive_bayes", "svm"}:
            results.setdefault("top_features", {})[model_name] = top_linear_features(
                extractor, model
            )

    # 5-fold CV on train+val with tuned hyperparameters.
    for model_name in ("naive_bayes", "decision_tree", "svm", "knn", "bagging", "adaboost"):
        results["cv"].append(
            cross_validate(
                model_name,
                "tfidf",
                train_val,
                label_col,
                average,
                params=best_params[model_name],
            )
        )

    # Feature ablation with SVM and Naive Bayes.
    for feature_kind in ("bow", "tfidf", "lexical", "combined"):
        for model_name in ("naive_bayes", "svm", "decision_tree"):
            if model_name == "naive_bayes" and feature_kind == "lexical":
                # MultinomialNB needs non-negative features; lexical values are non-negative after scaling? 
                # MaxAbsScaler keeps sign; lexical values are already non-negative.
                pass
            metrics, _, _ = fit_eval(
                model_name,
                feature_kind,
                train_val,
                test,
                label_col,
                average,
                params=best_params[model_name],
            )
            results["ablation_features"].append(metrics)

    # Model ablation already covered by test_metrics; copy a compact view.
    results["ablation_models"] = [
        {
            "model": row["model"],
            "features": row["features"],
            "accuracy": row["accuracy"],
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "roc_auc": row["roc_auc"],
        }
        for row in results["test_metrics"]
    ]

    if positive_name is not None:
        results["association_rules"] = class_association_rules(
            train_val["text"].tolist(),
            train_val["label_name"].tolist(),
            positive_label=positive_name,
            min_support=0.03 if task_name != "prompt_injection" else 0.04,
            min_confidence=0.65,
            max_len=2,
            top_k=20,
        )
        results["top_tokens"] = top_class_tokens(
            train_val["text"].tolist(),
            train_val["label_name"].tolist(),
            positive_label=positive_name,
            top_k=20,
        )
    return results, best_params, train_val, test


def cross_dataset(train_task, test_task, best_params):
    train_splits = load_split(train_task)
    test_splits = load_split(test_task)
    train_val = concat_train_val(train_splits)
    # Use only the held-out target test split so combined-source training cannot leak labels.
    target = test_splits["test"]
    rows = []
    for model_name in ("naive_bayes", "svm", "decision_tree", "bagging", "adaboost"):
        metrics, _, _ = fit_eval(
            model_name,
            "tfidf",
            train_val,
            target,
            "binary_label",
            "binary",
            params=best_params.get(model_name),
        )
        metrics["train_task"] = train_task
        metrics["test_task"] = test_task
        rows.append(metrics)
    return rows


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    all_results = {}

    pi_results, pi_params, _, _ = run_task(
        "prompt_injection", "binary_label", "binary", "injection"
    )
    jb_results, jb_params, _, _ = run_task(
        "jailbreak", "binary_label", "binary", "jailbreak"
    )
    comb_bin_results, comb_bin_params, _, _ = run_task(
        "combined_binary", "binary_label", "binary", None
    )
    comb_multi_results, _, _, _ = run_task(
        "combined_multiclass", "label", "macro", None
    )

    transfer = {
        "pi_to_jailbreak": cross_dataset("prompt_injection", "jailbreak", pi_params),
        "jailbreak_to_pi": cross_dataset("jailbreak", "prompt_injection", jb_params),
        "combined_to_pi": cross_dataset("combined_binary", "prompt_injection", comb_bin_params),
        "combined_to_jailbreak": cross_dataset("combined_binary", "jailbreak", comb_bin_params),
    }

    all_results = {
        "prompt_injection": pi_results,
        "jailbreak": jb_results,
        "combined_binary": comb_bin_results,
        "combined_multiclass": comb_multi_results,
        "cross_dataset": transfer,
        "best_params": {
            "prompt_injection": pi_params,
            "jailbreak": jb_params,
            "combined_binary": comb_bin_params,
        },
    }

    out_path = TABLES / "experiment_results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Flat CSV summaries for the report tables.
    rows = []
    for task, payload in [
        ("prompt_injection", pi_results),
        ("jailbreak", jb_results),
        ("combined_binary", comb_bin_results),
        ("combined_multiclass", comb_multi_results),
    ]:
        for metric in payload["test_metrics"]:
            rows.append(
                {
                    "task": task,
                    "model": metric["model"],
                    "features": metric["features"],
                    "accuracy": metric["accuracy"],
                    "precision": metric["precision"],
                    "recall": metric["recall"],
                    "f1": metric["f1"],
                    "roc_auc": metric["roc_auc"],
                    "fit_seconds": metric["fit_seconds"],
                }
            )
    pd.DataFrame(rows).to_csv(TABLES / "main_test_metrics.csv", index=False)

    ablation_rows = []
    for task, payload in [
        ("prompt_injection", pi_results),
        ("jailbreak", jb_results),
        ("combined_binary", comb_bin_results),
    ]:
        for metric in payload["ablation_features"]:
            ablation_rows.append(
                {
                    "task": task,
                    "model": metric["model"],
                    "features": metric["features"],
                    "accuracy": metric["accuracy"],
                    "precision": metric["precision"],
                    "recall": metric["recall"],
                    "f1": metric["f1"],
                    "roc_auc": metric["roc_auc"],
                }
            )
    pd.DataFrame(ablation_rows).to_csv(TABLES / "feature_ablation.csv", index=False)

    transfer_rows = []
    for name, metrics_list in transfer.items():
        for metric in metrics_list:
            transfer_rows.append(
                {
                    "setting": name,
                    "model": metric["model"],
                    "accuracy": metric["accuracy"],
                    "precision": metric["precision"],
                    "recall": metric["recall"],
                    "f1": metric["f1"],
                    "roc_auc": metric["roc_auc"],
                }
            )
    pd.DataFrame(transfer_rows).to_csv(TABLES / "cross_dataset.csv", index=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
