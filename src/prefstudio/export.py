"""Turn labels into training data and summaries.

DPO / reward-model format, one JSON object per line:
    {"prompt": ..., "chosen": ..., "rejected": ..., "agreement": 0.83, "n_labels": 3}
Items are exported only when the weighted consensus is decisive (not a tie) and agreement
clears `min_agreement`, because noisy preference pairs actively hurt reward models.
"""
from __future__ import annotations

import json

from .quality import annotator_stats, gold_weights, item_kappa, majority
from .ranking import leaderboard
from .store import Store


def consensus(store: Store) -> dict[str, tuple[str, float]]:
    items = store.items()
    labels = store.labels()
    gold_ids = {i.id for i in items if i.gold}
    weights = gold_weights(annotator_stats(items, labels))
    return majority([lb for lb in labels if lb.item_id not in gold_ids], weights)


def dpo_records(store: Store, *, min_agreement: float = 0.6, min_labels: int = 2) -> list[dict]:
    counts: dict[str, int] = {}
    for lb in store.labels():
        counts[lb.item_id] = counts.get(lb.item_id, 0) + 1
    out = []
    votes = consensus(store)
    for item in store.items():
        if item.gold or item.id not in counts:
            continue
        choice, agreement = votes.get(item.id, ("tie", 0.0))
        if choice == "tie" or agreement < min_agreement or counts[item.id] < min_labels:
            continue
        chosen, rejected = ((item.response_a, item.response_b) if choice == "A"
                            else (item.response_b, item.response_a))
        out.append({"id": item.id, "prompt": item.prompt, "chosen": chosen, "rejected": rejected,
                    "agreement": round(agreement, 3), "n_labels": counts[item.id]})
    return out


def dpo_jsonl(store: Store, **kw) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dpo_records(store, **kw))


def model_comparisons(store: Store) -> list[tuple[str, str, float]]:
    """One comparison per label (not per consensus), so the leaderboard reflects all human signal."""
    items = {i.id: i for i in store.items() if not i.gold}
    outcome = {"A": 1.0, "B": 0.0, "tie": 0.5}
    return [(items[lb.item_id].model_a, items[lb.item_id].model_b, outcome[lb.choice])
            for lb in store.labels() if lb.item_id in items]


def stats(store: Store) -> dict:
    items, labels = store.items(), store.labels()
    ann = annotator_stats(items, labels)
    comps = model_comparisons(store)
    return {
        "items": len(items),
        "gold_items": sum(1 for i in items if i.gold),
        "labels": len(labels),
        "fleiss_kappa": (lambda k: None if k is None else round(k, 3))(item_kappa(labels, store.target_labels)),
        "annotators": [{"name": a.annotator, "labels": a.labels, "gold_accuracy": a.gold_accuracy,
                        "left_rate": round(a.left_rate, 3), "agreement": a.agreement_with_majority,
                        "flags": a.flagged} for a in ann],
        "leaderboard": leaderboard(comps) if comps else [],
        "exportable_pairs": len(dpo_records(store)),
    }
