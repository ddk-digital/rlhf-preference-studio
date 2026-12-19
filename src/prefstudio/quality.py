"""Annotation quality: gold accuracy, Fleiss' kappa, position-bias rate and weighted consensus."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from .store import CHOICES, Item, Label


def fleiss_kappa(counts: list[list[int]]) -> float:
    """Fleiss' kappa from an items x categories matrix of rating counts.

    Every row must have the same number of raters (n). Items with fewer ratings should be dropped
    or the matrix built from a fixed-size sample.
    """
    if not counts:
        raise ValueError("no items")
    n = sum(counts[0])
    if n < 2 or any(sum(r) != n for r in counts):
        raise ValueError("every item needs the same number (>= 2) of ratings")
    N, k = len(counts), len(counts[0])
    p_j = [sum(r[j] for r in counts) / (N * n) for j in range(k)]
    P_i = [(sum(c * c for c in r) - n) / (n * (n - 1)) for r in counts]
    P_bar = sum(P_i) / N
    P_e = sum(p * p for p in p_j)
    if P_e == 1:
        return 1.0
    return (P_bar - P_e) / (1 - P_e)


@dataclass
class AnnotatorStats:
    annotator: str
    labels: int
    gold_seen: int
    gold_correct: int
    left_rate: float  # share of non-tie votes for whichever response was shown on the left
    agreement_with_majority: float | None

    @property
    def gold_accuracy(self) -> float | None:
        return self.gold_correct / self.gold_seen if self.gold_seen else None

    @property
    def flagged(self) -> list[str]:
        flags = []
        if self.gold_accuracy is not None and self.gold_seen >= 3 and self.gold_accuracy < 0.7:
            flags.append("low gold accuracy")
        if self.labels >= 10 and abs(self.left_rate - 0.5) > 0.3:
            flags.append("position bias")
        if self.agreement_with_majority is not None and self.agreement_with_majority < 0.4:
            flags.append("disagrees with consensus")
        return flags


def _shown_left(label: Label) -> str:
    return "B" if label.shown_swapped else "A"


def majority(labels: list[Label], weights: dict[str, float] | None = None) -> dict[str, tuple[str, float]]:
    """Per item: (winning choice, share of weighted vote). Confidence (1-3) scales each vote."""
    votes: dict[str, Counter] = defaultdict(Counter)
    for lb in labels:
        w = (weights or {}).get(lb.annotator, 1.0) * lb.confidence
        votes[lb.item_id][lb.choice] += w
    out = {}
    for item_id, c in votes.items():
        (choice, top), total = c.most_common(1)[0], sum(c.values())
        if list(c.values()).count(top) > 1:
            choice = "tie"  # unresolved split
        out[item_id] = (choice, top / total if total else 0.0)
    return out


def annotator_stats(items: list[Item], labels: list[Label]) -> list[AnnotatorStats]:
    gold = {i.id: i.gold for i in items if i.gold}
    consensus = majority([lb for lb in labels if lb.item_id not in gold])
    per: dict[str, list[Label]] = defaultdict(list)
    for lb in labels:
        per[lb.annotator].append(lb)
    out = []
    for name, lbs in sorted(per.items()):
        g = [lb for lb in lbs if lb.item_id in gold]
        decided = [lb for lb in lbs if lb.choice != "tie"]
        left = sum(lb.choice == _shown_left(lb) for lb in decided)
        comparable = [lb for lb in lbs if lb.item_id in consensus and lb.item_id not in gold]
        agree = (sum(lb.choice == consensus[lb.item_id][0] for lb in comparable) / len(comparable)
                 if comparable else None)
        out.append(AnnotatorStats(name, len(lbs), len(g), sum(lb.choice == gold[lb.item_id] for lb in g),
                                  left / len(decided) if decided else 0.5, agree))
    return out


def gold_weights(stats: list[AnnotatorStats], prior: float = 0.8, strength: float = 4) -> dict[str, float]:
    """Smoothed gold accuracy as a vote weight (beta-style prior so 1/1 correct isn't weight 1.0)."""
    return {s.annotator: (s.gold_correct + prior * strength) / (s.gold_seen + strength) for s in stats}


def item_kappa(labels: list[Label], raters_per_item: int) -> float | None:
    """Fleiss' kappa over items that have at least `raters_per_item` labels (first n used)."""
    by_item: dict[str, list[str]] = defaultdict(list)
    for lb in labels:
        by_item[lb.item_id].append(lb.choice)
    rows = [[v[:raters_per_item].count(c) for c in CHOICES]
            for v in by_item.values() if len(v) >= raters_per_item]
    return fleiss_kappa(rows) if rows else None
