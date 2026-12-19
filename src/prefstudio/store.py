"""SQLite storage for comparison items, annotators and labels, plus task assignment.

Assignment policy for an annotator:
  1. never show an item they already labelled;
  2. with probability `gold_rate`, serve a gold (known-answer) item for quality control;
  3. otherwise serve the non-gold item with the fewest labels that still needs more (`target_labels`).
Display order (which response appears on the left) is randomised per (item, annotator) to cancel
position bias; labels are always stored in canonical A/B terms.
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
import time
from dataclasses import dataclass

CHOICES = ("A", "B", "tie")

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY, prompt TEXT NOT NULL, response_a TEXT NOT NULL, response_b TEXT NOT NULL,
    model_a TEXT NOT NULL DEFAULT 'unknown', model_b TEXT NOT NULL DEFAULT 'unknown',
    gold TEXT CHECK (gold IN ('A','B','tie') OR gold IS NULL)
);
CREATE TABLE IF NOT EXISTS labels (
    item_id TEXT NOT NULL REFERENCES items(id), annotator TEXT NOT NULL,
    choice TEXT NOT NULL CHECK (choice IN ('A','B','tie')),
    confidence INTEGER NOT NULL CHECK (confidence BETWEEN 1 AND 3),
    rationale TEXT NOT NULL DEFAULT '', shown_swapped INTEGER NOT NULL, duration_ms INTEGER, created REAL NOT NULL,
    PRIMARY KEY (item_id, annotator)
);
CREATE INDEX IF NOT EXISTS labels_item ON labels(item_id);
"""


@dataclass
class Item:
    id: str
    prompt: str
    response_a: str
    response_b: str
    model_a: str = "unknown"
    model_b: str = "unknown"
    gold: str | None = None


@dataclass
class Label:
    item_id: str
    annotator: str
    choice: str
    confidence: int
    rationale: str
    shown_swapped: bool


class ValidationError(ValueError):
    pass


def swapped_for(item_id: str, annotator: str) -> bool:
    return hashlib.sha256(f"{item_id}|{annotator}".encode()).digest()[0] % 2 == 1


class Store:
    def __init__(self, path: str = ":memory:", *, target_labels: int = 3, gold_rate: float = 0.1,
                 seed: int | None = None) -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self.target_labels = target_labels
        self.gold_rate = gold_rate
        self.rng = random.Random(seed)

    # -- items
    def add_items(self, items: list[Item]) -> int:
        for it in items:
            if not it.id or not it.prompt or not it.response_a or not it.response_b:
                raise ValidationError(f"item {it.id!r}: id, prompt and both responses are required")
            if it.gold not in (None, *CHOICES):
                raise ValidationError(f"item {it.id!r}: gold must be A, B or tie")
        with self.lock, self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?)",
                [(i.id, i.prompt, i.response_a, i.response_b, i.model_a, i.model_b, i.gold) for i in items])
        return len(items)

    def import_jsonl(self, text: str) -> int:
        items = []
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    items.append(Item(**json.loads(line)))
                except (json.JSONDecodeError, TypeError) as exc:
                    raise ValidationError(f"line {n}: {exc}") from exc
        return self.add_items(items)

    def item(self, item_id: str) -> Item | None:
        row = self.db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        return Item(**dict(row)) if row else None

    def items(self) -> list[Item]:
        return [Item(**dict(r)) for r in self.db.execute("SELECT * FROM items ORDER BY id")]

    # -- assignment
    def next_item(self, annotator: str) -> tuple[Item, bool] | None:
        """Returns (item, swapped) or None when the annotator has nothing left."""
        with self.lock:
            done = "SELECT item_id FROM labels WHERE annotator=?"
            if self.rng.random() < self.gold_rate:
                row = self.db.execute(f"SELECT * FROM items WHERE gold IS NOT NULL AND id NOT IN ({done}) "
                                      "ORDER BY RANDOM() LIMIT 1", (annotator,)).fetchone()
                if row:
                    return Item(**dict(row)), swapped_for(row["id"], annotator)
            row = self.db.execute(
                f"""SELECT i.*, COUNT(l.item_id) AS n FROM items i LEFT JOIN labels l ON l.item_id = i.id
                    WHERE i.gold IS NULL AND i.id NOT IN ({done})
                    GROUP BY i.id HAVING n < ? ORDER BY n ASC, i.id ASC LIMIT 1""",
                (annotator, self.target_labels)).fetchone()
            if not row:
                return None
            d = dict(row)
            d.pop("n")
            return Item(**d), swapped_for(d["id"], annotator)

    # -- labels
    def add_label(self, item_id: str, annotator: str, shown_choice: str, confidence: int = 2,
                  rationale: str = "", duration_ms: int | None = None) -> Label:
        """`shown_choice` is what the annotator clicked: 'left', 'right' or 'tie'."""
        if not annotator or len(annotator) > 64:
            raise ValidationError("annotator name required (max 64 chars)")
        if shown_choice not in ("left", "right", "tie"):
            raise ValidationError("choice must be left, right or tie")
        if confidence not in (1, 2, 3):
            raise ValidationError("confidence must be 1, 2 or 3")
        if self.item(item_id) is None:
            raise ValidationError(f"unknown item {item_id!r}")
        swapped = swapped_for(item_id, annotator)
        canonical = {"left": "B" if swapped else "A", "right": "A" if swapped else "B", "tie": "tie"}[shown_choice]
        with self.lock, self.db:
            try:
                self.db.execute("INSERT INTO labels VALUES (?,?,?,?,?,?,?,?)",
                                (item_id, annotator, canonical, confidence, rationale[:2000], int(swapped),
                                 duration_ms, time.time()))
            except sqlite3.IntegrityError as exc:
                raise ValidationError("this annotator already labelled this item") from exc
        return Label(item_id, annotator, canonical, confidence, rationale, swapped)

    def labels(self) -> list[Label]:
        return [Label(r["item_id"], r["annotator"], r["choice"], r["confidence"], r["rationale"],
                      bool(r["shown_swapped"])) for r in self.db.execute("SELECT * FROM labels")]
