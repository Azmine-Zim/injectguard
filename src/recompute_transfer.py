"""Recompute leakage-safe cross-dataset transfer metrics and multiclass SVM AUC."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from metrics_utils import classification_metrics, decision_scores
from run_experiments import cross_dataset, fit_eval, load_split, concat_train_val

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"


def main() -> None:
    results = json.loads((TABLES / "experiment_results.json").read_text(encoding="utf-8"))
    pi_params = results["best_params"]["prompt_injection"]
    jb_params = results["best_params"]["jailbreak"]
    comb_params = results["best_params"]["combined_binary"]

    transfer = {
        "pi_to_jailbreak": cross_dataset("prompt_injection", "jailbreak", pi_params),
        "jailbreak_to_pi": cross_dataset("jailbreak", "prompt_injection", jb_params),
        "combined_to_pi": cross_dataset("combined_binary", "prompt_injection", comb_params),
        "combined_to_jailbreak": cross_dataset("combined_binary", "jailbreak", comb_params),
    }
    results["cross_dataset"] = transfer

    splits = load_split("combined_multiclass")
    train_val = concat_train_val(splits)
    test = splits["test"]
    metrics, _, model = fit_eval(
        "svm",
        "tfidf",
        train_val,
        test,
        "label",
        "macro",
        params={"C": 1.0},
    )
    for i, row in enumerate(results["combined_multiclass"]["test_metrics"]):
        if row["model"] == "svm":
            results["combined_multiclass"]["test_metrics"][i]["roc_auc"] = metrics["roc_auc"]
            break

    (TABLES / "experiment_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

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

    main_df = pd.read_csv(TABLES / "main_test_metrics.csv")
    mask = (main_df["task"] == "combined_multiclass") & (main_df["model"] == "svm")
    main_df.loc[mask, "roc_auc"] = metrics["roc_auc"]
    main_df.to_csv(TABLES / "main_test_metrics.csv", index=False)
    print("Updated transfer metrics and multiclass SVM AUC")
    print(pd.DataFrame(transfer_rows).to_string(index=False))
    print("multiclass SVM AUC", metrics["roc_auc"])


if __name__ == "__main__":
    main()
