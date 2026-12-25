"""Create report figures from frozen data and experiment outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, roc_curve
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from features import FeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
SEED = 42

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["font.size"] = 11


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)


def plot_class_distribution(stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in [
        (axes[0], "prompt_injection", "Prompt-injection corpus"),
        (axes[1], "jailbreak", "Jailbreak corpus"),
    ]:
        counts = stats[key]["label_counts"]
        labels = list(counts.keys())
        values = [counts[k] for k in labels]
        ax.bar(labels, values, color=["#4C78A8", "#E45756"][: len(labels)])
        ax.set_title(title)
        ax.set_ylabel("Number of prompts")
        for i, v in enumerate(values):
            ax.text(i, v + max(values) * 0.02, str(v), ha="center")
    fig.suptitle("Class distribution of the cleaned corpora", y=1.03)
    save(fig, "fig_class_distribution.png")


def plot_length_distribution() -> None:
    pi = pd.read_csv(PROCESSED / "prompt_injection_full.csv")
    jb = pd.read_csv(PROCESSED / "jailbreak_full.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, df, title in [
        (axes[0], pi, "Prompt-injection corpus"),
        (axes[1], jb, "Jailbreak corpus"),
    ]:
        positive = "injection" if "injection" in set(df["label_name"]) else "jailbreak"
        for label, color in [("benign", "#4C78A8"), (positive, "#E45756")]:
            subset = df[df["label_name"] == label]["text"].str.len().clip(upper=4000)
            ax.hist(subset, bins=30, alpha=0.65, label=label, color=color)
        ax.set_title(title)
        ax.set_xlabel("Prompt length in characters")
        ax.set_ylabel("Count")
        ax.legend()
    fig.suptitle("Prompt-length distributions by class", y=1.03)
    save(fig, "fig_length_distribution.png")


def plot_framework() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 2.6))
    ax.set_xlim(0.1, 11.3)
    ax.set_ylim(1.15, 2.95)
    ax.axis("off")
    boxes = [
        (0.3, 1.35, "Public\nprompt corpora"),
        (2.5, 1.35, "Cleaning and\nstratified split"),
        (4.7, 1.35, "TF-IDF, BoW,\nlexical features"),
        (6.9, 1.35, "Course\nclassifiers"),
        (9.1, 1.35, "Metrics, ablation,\nassociation rules"),
    ]
    for x, y, text in boxes:
        rect = plt.Rectangle((x, y), 1.9, 1.3, fill=True, facecolor="#D6EAF8", edgecolor="#1F4E79", lw=1.5)
        ax.add_patch(rect)
        ax.text(x + 0.95, y + 0.65, text, ha="center", va="center", fontsize=10)
    for x in (2.2, 4.4, 6.6, 8.8):
        ax.annotate("", xy=(x + 0.3, 2.00), xytext=(x, 2.00), arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.set_title("Overall detection framework", pad=8)
    save(fig, "fig_framework.png")


def plot_main_metrics(df: pd.DataFrame, task: str, filename: str, title: str) -> None:
    sub = df[df["task"] == task].copy()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(sub))
    width = 0.18
    ax.bar(x - 1.5 * width, sub["accuracy"], width, label="Accuracy")
    ax.bar(x - 0.5 * width, sub["precision"], width, label="Precision")
    ax.bar(x + 0.5 * width, sub["recall"], width, label="Recall")
    ax.bar(x + 1.5 * width, sub["f1"], width, label="F1")
    ax.set_xticks(x)
    ax.set_xticklabels(sub["model"], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=9)
    save(fig, filename)


def plot_confusion(results: dict, task: str, model: str, labels: list[str], filename: str, title: str) -> None:
    row = next(m for m in results[task]["test_metrics"] if m["model"] == model)
    cm = np.asarray(row["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    save(fig, filename)


def plot_ablation(df: pd.DataFrame, task: str, filename: str, title: str) -> None:
    sub = df[df["task"] == task]
    pivot = sub.pivot(index="features", columns="model", values="f1")
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    pivot.plot(kind="bar", ax=ax, rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_xlabel("Feature representation")
    ax.set_title(title, pad=10)
    ax.legend(title="Model", loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)
    save(fig, filename)


def plot_hyperparams(results: dict, task: str, filename: str, title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    specs = [
        ("svm", "C", axes[0, 0], "Linear SVM"),
        ("knn", "n_neighbors", axes[0, 1], "k-nearest neighbor"),
        ("decision_tree", "max_depth", axes[1, 0], "Decision tree"),
        ("adaboost", "n_estimators", axes[1, 1], "AdaBoost"),
    ]
    for model, key, ax, name in specs:
        trials = results[task]["tuning"][model]["trials"]
        xs = [t["params"][key] if t["params"][key] is not None else 30 for t in trials]
        ys = [t["val_f1"] for t in trials]
        ax.plot(xs, ys, marker="o")
        ax.set_title(name)
        ax.set_xlabel(key)
        ax.set_ylabel("Validation F1")
        ax.set_ylim(0, 1.05)
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, filename)


def plot_cv(results: dict, task: str, filename: str, title: str) -> None:
    rows = results[task]["cv"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    models = [r["model"] for r in rows]
    means = [r["f1_mean"] for r in rows]
    stds = [r["f1_std"] for r in rows]
    ax.bar(models, means, yerr=stds, capsize=4, color="#4C78A8")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean F1 ± std")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    save(fig, filename)


def plot_transfer(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    sns.barplot(data=df, x="model", y="f1", hue="setting", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_title("Cross-dataset transfer performance")
    ax.legend(fontsize=8, title="Train to test", loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.26)
    save(fig, "fig_cross_dataset.png")


def plot_roc(task: str, filename: str, title: str) -> None:
    train = pd.concat(
        [
            pd.read_csv(PROCESSED / task / "train.csv"),
            pd.read_csv(PROCESSED / task / "val.csv"),
        ],
        ignore_index=True,
    )
    test = pd.read_csv(PROCESSED / task / "test.csv")
    extractor = FeatureExtractor(kind="tfidf")
    X_train = extractor.fit_transform(train["text"])
    X_test = extractor.transform(test["text"])
    y_train = train["binary_label"].to_numpy()
    y_test = test["binary_label"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    nb = MultinomialNB(alpha=1.0).fit(X_train, y_train)
    svm = LinearSVC(C=1.0, random_state=SEED, max_iter=8000).fit(X_train, y_train)
    RocCurveDisplay.from_predictions(y_test, nb.predict_proba(X_test)[:, 1], name="Naive Bayes", ax=ax)
    RocCurveDisplay.from_predictions(y_test, svm.decision_function(X_test), name="Linear SVM", ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_title(title)
    save(fig, filename)


def plot_top_tokens(results: dict, task: str, filename: str, title: str) -> None:
    rows = results[task]["top_tokens"][:12]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    tokens = [r["token"] for r in rows][::-1]
    diffs = [r["rate_diff"] for r in rows][::-1]
    ax.barh(tokens, diffs, color="#E45756")
    ax.set_xlabel("Class-conditional rate difference")
    ax.set_title(title)
    save(fig, filename)


def main() -> None:
    stats = json.loads((PROCESSED / "dataset_stats.json").read_text(encoding="utf-8"))
    results = json.loads((TABLES / "experiment_results.json").read_text(encoding="utf-8"))
    main_df = pd.read_csv(TABLES / "main_test_metrics.csv")
    ablation_df = pd.read_csv(TABLES / "feature_ablation.csv")
    transfer_df = pd.read_csv(TABLES / "cross_dataset.csv")

    plot_framework()
    plot_class_distribution(stats)
    plot_length_distribution()
    plot_main_metrics(main_df, "prompt_injection", "fig_pi_metrics.png", "Prompt-injection test performance")
    plot_main_metrics(main_df, "jailbreak", "fig_jb_metrics.png", "Jailbreak test performance")
    plot_main_metrics(main_df, "combined_binary", "fig_combined_metrics.png", "Combined binary test performance")
    plot_main_metrics(
        main_df, "combined_multiclass", "fig_multiclass_metrics.png", "Combined three-class test performance"
    )
    plot_confusion(
        results, "prompt_injection", "svm", ["benign", "injection"], "fig_pi_cm_svm.png", "SVM confusion matrix: prompt injection"
    )
    plot_confusion(
        results, "jailbreak", "svm", ["benign", "jailbreak"], "fig_jb_cm_svm.png", "SVM confusion matrix: jailbreak"
    )
    plot_confusion(
        results,
        "combined_multiclass",
        "svm",
        ["benign", "injection", "jailbreak"],
        "fig_multi_cm_svm.png",
        "SVM confusion matrix: three-class task",
    )
    plot_ablation(ablation_df, "jailbreak", "fig_jb_ablation.png", "Feature ablation on the jailbreak task")
    plot_ablation(ablation_df, "prompt_injection", "fig_pi_ablation.png", "Feature ablation on the prompt-injection task")
    plot_hyperparams(results, "jailbreak", "fig_jb_hyperparams.png", "Validation hyperparameter study: jailbreak task")
    plot_hyperparams(results, "prompt_injection", "fig_pi_hyperparams.png", "Validation hyperparameter study: prompt-injection task")
    plot_cv(results, "jailbreak", "fig_jb_cv.png", "Five-fold cross-validation F1: jailbreak task")
    plot_cv(results, "prompt_injection", "fig_pi_cv.png", "Five-fold cross-validation F1: prompt-injection task")
    plot_transfer(transfer_df)
    plot_roc("jailbreak", "fig_jb_roc.png", "ROC curves on the jailbreak test set")
    plot_roc("prompt_injection", "fig_pi_roc.png", "ROC curves on the prompt-injection test set")
    plot_top_tokens(results, "jailbreak", "fig_jb_tokens.png", "Tokens most enriched in jailbreak prompts")
    plot_top_tokens(results, "prompt_injection", "fig_pi_tokens.png", "Tokens most enriched in injection prompts")
    print(f"Wrote figures to {FIGURES}")


if __name__ == "__main__":
    main()
