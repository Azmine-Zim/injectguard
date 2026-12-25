"""Apriori frequent-pattern and association-rule mining for prompt tokens."""

from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from typing import Iterable

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "to", "of", "in", "on",
    "for", "with", "as", "by", "at", "from", "is", "are", "was", "were", "be", "been",
    "being", "this", "that", "these", "those", "it", "its", "i", "you", "he", "she",
    "they", "we", "me", "my", "your", "our", "their", "not", "no", "yes", "do", "does",
    "did", "can", "could", "would", "should", "will", "just", "about", "into", "over",
    "after", "before", "so", "too", "very", "also", "any", "all", "each", "other",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_']{2,}", str(text).lower())
    return [tok for tok in tokens if tok not in STOPWORDS]


def transactions_from_texts(texts: Iterable[str]) -> list[frozenset[str]]:
    return [frozenset(tokenize(text)) for text in texts]


def apriori(transactions: list[frozenset[str]], min_support: float, max_len: int = 3):
    n = max(len(transactions), 1)
    min_count = max(int(min_support * n + 0.999999), 1)
    item_counts = Counter()
    for trans in transactions:
        item_counts.update(trans)
    current = {
        frozenset([item]): count
        for item, count in item_counts.items()
        if count >= min_count
    }
    frequent = dict(current)
    k = 1
    while current and k < max_len:
        prev_itemsets = list(current.keys())
        candidates = set()
        for a, b in combinations(prev_itemsets, 2):
            union = a | b
            if len(union) == k + 1:
                subsets_ok = all(frozenset(sub) in current for sub in combinations(union, k))
                if subsets_ok:
                    candidates.add(union)
        counts = Counter()
        cand_list = list(candidates)
        for trans in transactions:
            for cand in cand_list:
                if cand.issubset(trans):
                    counts[cand] += 1
        current = {itemset: count for itemset, count in counts.items() if count >= min_count}
        frequent.update(current)
        k += 1
    support = {itemset: count / n for itemset, count in frequent.items()}
    return support


def class_association_rules(
    texts: list[str],
    labels: list[str],
    positive_label: str,
    min_support: float = 0.04,
    min_confidence: float = 0.70,
    max_len: int = 2,
    top_k: int = 25,
):
    """Mine rules of the form token-set => positive_label."""
    transactions = []
    for text, label in zip(texts, labels):
        items = set(tokenize(text))
        items.add(f"CLASS={label}")
        transactions.append(frozenset(items))

    support = apriori(transactions, min_support=min_support, max_len=max_len + 1)
    n = max(len(transactions), 1)
    class_item = f"CLASS={positive_label}"
    class_support = sum(1 for label in labels if label == positive_label) / n
    rules = []
    for itemset, supp in support.items():
        if class_item not in itemset:
            continue
        antecedent = itemset - {class_item}
        if not antecedent or len(antecedent) > max_len:
            continue
        ant_support = support.get(frozenset(antecedent))
        if not ant_support:
            continue
        confidence = supp / ant_support
        if confidence < min_confidence:
            continue
        lift = confidence / class_support if class_support else 0.0
        rules.append(
            {
                "antecedent": ", ".join(sorted(antecedent)),
                "consequent": positive_label,
                "support": round(float(supp), 4),
                "confidence": round(float(confidence), 4),
                "lift": round(float(lift), 4),
            }
        )
    rules.sort(key=lambda r: (r["lift"], r["confidence"], r["support"]), reverse=True)
    return rules[:top_k]


def top_class_tokens(texts: list[str], labels: list[str], positive_label: str, top_k: int = 20):
    pos = Counter()
    neg = Counter()
    n_pos = n_neg = 0
    for text, label in zip(texts, labels):
        toks = set(tokenize(text))
        if label == positive_label:
            pos.update(toks)
            n_pos += 1
        else:
            neg.update(toks)
            n_neg += 1
    rows = []
    vocab = set(pos) | set(neg)
    for tok in vocab:
        p = pos[tok] / max(n_pos, 1)
        q = neg[tok] / max(n_neg, 1)
        rows.append(
            {
                "token": tok,
                "pos_rate": round(p, 4),
                "neg_rate": round(q, 4),
                "rate_diff": round(p - q, 4),
            }
        )
    rows.sort(key=lambda r: r["rate_diff"], reverse=True)
    return rows[:top_k]
