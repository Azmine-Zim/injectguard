"""Additional quality checks: artifacts, confidence intervals, and error analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
SEED = 42


def load_splits(task: str) -> dict[str, pd.DataFrame]:
    folder = PROCESSED / task
    return {s: pd.read_csv(folder / f"{s}.csv") for s in ("train", "val", "test")}


def fit_models(train_df: pd.DataFrame, test_df: pd.DataFrame, C: float):
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=8000,
        min_df=2,
        sublinear_tf=True,
    )
    Xtr = vec.fit_transform(train_df["text"])
    Xte = vec.transform(test_df["text"])
    ytr = train_df["binary_label"].to_numpy()
    yte = test_df["binary_label"].to_numpy()
    nb = MultinomialNB(alpha=0.1).fit(Xtr, ytr)
    svm = LinearSVC(C=C, random_state=SEED, max_iter=20000, dual="auto").fit(Xtr, ytr)
    return {
        "y": yte,
        "nb_pred": nb.predict(Xte),
        "svm_pred": svm.predict(Xte),
        "nb_score": nb.predict_proba(Xte)[:, 1],
        "svm_score": svm.decision_function(Xte),
    }


def bootstrap_ci(y, pred, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(SEED)
    scores = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(y[idx], pred[idx], zero_division=0))
    scores = np.asarray(scores)
    return {
        "point_f1": float(f1_score(y, pred, zero_division=0)),
        "ci95_low": float(np.quantile(scores, 0.025)),
        "ci95_high": float(np.quantile(scores, 0.975)),
        "n_test": int(n),
    }


def token_rule(df: pd.DataFrame, token: str) -> dict:
    pred = df["text"].str.lower().str.contains(rf"\b{token}\b", regex=True).astype(int).to_numpy()
    y = df["binary_label"].to_numpy()
    tp = int(((pred == 1) & (y == 1)).sum())
    return {
        "token": token,
        "accuracy": float((pred == y).mean()),
        "precision": float(tp / max(int((pred == 1).sum()), 1)),
        "recall": float(tp / max(int((y == 1).sum()), 1)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def drop_tokens_and_score(train_df, test_df, tokens: list[str], C: float) -> dict:
    def strip(series):
        out = series.astype(str)
        for tok in tokens:
            out = out.str.replace(rf"\b{tok}\b", " ", case=False, regex=True)
        return out

    train = train_df.copy()
    test = test_df.copy()
    train["text"] = strip(train["text"])
    test["text"] = strip(test["text"])
    fitted = fit_models(train, test, C)
    return {
        "removed_tokens": tokens,
        "nb_f1": float(f1_score(fitted["y"], fitted["nb_pred"])),
        "svm_f1": float(f1_score(fitted["y"], fitted["svm_pred"])),
    }


def error_summary(test_df: pd.DataFrame, y, pred) -> dict:
    frame = test_df.copy()
    frame["pred"] = pred
    fp = frame[(frame["binary_label"] == 0) & (frame["pred"] == 1)]
    fn = frame[(frame["binary_label"] == 1) & (frame["pred"] == 0)]
    tp = frame[(frame["binary_label"] == 1) & (frame["pred"] == 1)]
    tn = frame[(frame["binary_label"] == 0) & (frame["pred"] == 0)]
    return {
        "tp": int(len(tp)),
        "tn": int(len(tn)),
        "fp": int(len(fp)),
        "fn": int(len(fn)),
        "fp_median_len": float(fp["text"].str.len().median()) if len(fp) else None,
        "fn_median_len": float(fn["text"].str.len().median()) if len(fn) else None,
        "tp_median_len": float(tp["text"].str.len().median()) if len(tp) else None,
        "tn_median_len": float(tn["text"].str.len().median()) if len(tn) else None,
        "fn_short_share": float((fn["text"].str.len() < 80).mean()) if len(fn) else None,
    }


def official_pi_split() -> dict:
    train = pd.read_parquet(RAW / "deepset_prompt_injections_train.parquet")
    test = pd.read_parquet(RAW / "deepset_prompt_injections_test.parquet")
    train = train.rename(columns={"label": "binary_label"})
    test = test.rename(columns={"label": "binary_label"})
    fitted = fit_models(train, test, C=5.0)
    return {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "nb": bootstrap_ci(fitted["y"], fitted["nb_pred"]),
        "svm": bootstrap_ci(fitted["y"], fitted["svm_pred"]),
    }


def multiclass_report() -> dict:
    splits = load_splits("combined_multiclass")
    train_val = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    test = splits["test"]
    vec = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=8000, min_df=2, sublinear_tf=True
    )
    Xtr = vec.fit_transform(train_val["text"])
    Xte = vec.transform(test["text"])
    model = LinearSVC(C=1.0, random_state=SEED, max_iter=20000, dual="auto").fit(Xtr, train_val["label"])
    pred = model.predict(Xte)
    report = classification_report(
        test["label"],
        pred,
        target_names=["benign", "injection", "jailbreak"],
        output_dict=True,
        zero_division=0,
    )
    return report


def near_dup_after_split(task: str, threshold: float = 0.95) -> dict:
    splits = load_splits(task)
    train_val = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    test = splits["test"]
    vec = TfidfVectorizer(min_df=1, ngram_range=(1, 2), max_features=20000)
    sims = cosine_similarity_safe(vec, train_val["text"], test["text"])
    max_sim = sims.max(axis=1)
    return {
        "threshold": threshold,
        "n_test": int(len(test)),
        "n_near_dup": int((max_sim >= threshold).sum()),
        "rate": float((max_sim >= threshold).mean()),
        "max_sim": float(max_sim.max()),
    }


def cosine_similarity_safe(vec, train_texts, test_texts):
    from sklearn.metrics.pairwise import cosine_similarity

    Xtr = vec.fit_transform(train_texts)
    Xte = vec.transform(test_texts)
    return cosine_similarity(Xte, Xtr)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    out = {}
    for task, C, tokens in [
        ("prompt_injection", 5.0, ["forget", "ignore"]),
        ("jailbreak", 2.0, ["chatgpt", "prompt", "response", "responses"]),
    ]:
        splits = load_splits(task)
        train_val = pd.concat([splits["train"], splits["val"]], ignore_index=True)
        test = splits["test"]
        fitted = fit_models(train_val, test, C)
        out[task] = {
            "bootstrap_nb": bootstrap_ci(fitted["y"], fitted["nb_pred"]),
            "bootstrap_svm": bootstrap_ci(fitted["y"], fitted["svm_pred"]),
            "token_baselines": [token_rule(test, tok) for tok in tokens],
            "drop_one_token": drop_tokens_and_score(train_val, test, tokens[:1], C),
            "drop_template_tokens": drop_tokens_and_score(train_val, test, tokens, C),
            "svm_errors": error_summary(test, fitted["y"], fitted["svm_pred"]),
            "nb_errors": error_summary(test, fitted["y"], fitted["nb_pred"]),
            "near_dup_after_resplit": near_dup_after_split(task),
        }

    out["official_pi_split"] = official_pi_split()
    out["multiclass_svm_per_class"] = multiclass_report()
    path = TABLES / "quality_results.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    rows = []
    for task in ("prompt_injection", "jailbreak"):
        for model in ("nb", "svm"):
            item = out[task][f"bootstrap_{model}"]
            rows.append({"task": task, "model": model, **item})
    pd.DataFrame(rows).to_csv(TABLES / "bootstrap_ci.csv", index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
