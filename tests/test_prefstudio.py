import json
import random
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from prefstudio.app import make_server
from prefstudio.export import dpo_records, model_comparisons, stats
from prefstudio.quality import annotator_stats, fleiss_kappa, majority
from prefstudio.ranking import fit_bradley_terry, leaderboard, win_probability
from prefstudio.store import Item, Store, ValidationError, swapped_for

EXAMPLES = (Path(__file__).resolve().parents[1] / "examples" / "items.jsonl").read_text(encoding="utf-8")


def loaded(**kw) -> Store:
    s = Store(seed=1, gold_rate=0.0, **kw)
    s.import_jsonl(EXAMPLES)
    return s


def click_for(item_id, annotator, canonical):
    """The UI button an annotator would press to express a canonical A/B/tie choice."""
    if canonical == "tie":
        return "tie"
    left_is_a = not swapped_for(item_id, annotator)
    return "left" if (canonical == "A") == left_is_a else "right"


# ------------------------------------------------------------ metrics

def test_fleiss_kappa_wikipedia_example():
    counts = [[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
              [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]]
    assert fleiss_kappa(counts) == pytest.approx(0.210, abs=1e-3)


def test_fleiss_kappa_validation():
    with pytest.raises(ValueError):
        fleiss_kappa([[1, 1], [2, 1]])


def test_bradley_terry_recovers_true_strengths():
    true = {"strong": 4.0, "mid": 1.0, "weak": 0.25}
    rng = random.Random(0)
    names = list(true)
    comps = []
    for _ in range(3000):
        a, b = rng.sample(names, 2)
        comps.append((a, b, 1.0 if rng.random() < true[a] / (true[a] + true[b]) else 0.0))
    p = fit_bradley_terry(comps)
    assert win_probability(p, "strong", "weak") == pytest.approx(16 / 17, abs=0.03)
    board = leaderboard(comps, n_boot=30)
    assert [r["model"] for r in board] == ["strong", "mid", "weak"]
    assert board[0]["ci95"][0] <= board[0]["elo"] <= board[0]["ci95"][1]


def test_bradley_terry_finite_for_undefeated_model():
    p = fit_bradley_terry([("a", "b", 1.0)] * 5)
    assert all(v > 0 and v < 1e6 for v in p.values())


# ------------------------------------------------------------ store

def test_display_order_is_randomised_but_stored_canonically():
    s = loaded()
    flips = {swapped_for("q1", f"ann{i}") for i in range(20)}
    assert flips == {True, False}
    for i in range(6):
        name = f"ann{i}"
        lb = s.add_label("q1", name, click_for("q1", name, "A"))
        assert lb.choice == "A"


def test_assignment_spreads_labels_and_respects_target():
    s = loaded(target_labels=2)
    seen = []
    for name in ["x", "y", "z"]:
        while (nxt := s.next_item(name)) is not None:
            seen.append(nxt[0].id)
            s.add_label(nxt[0].id, name, "tie")
    counts = {i: seen.count(i) for i in set(seen)}
    assert set(counts) == {"q1", "q2", "q3", "q4", "q5"}   # gold never served at gold_rate 0
    assert all(c == 2 for c in counts.values())


def test_gold_items_served_for_quality_control():
    s = Store(seed=3, gold_rate=1.0)
    s.import_jsonl(EXAMPLES)
    assert s.next_item("x")[0].gold is not None


@pytest.mark.parametrize("args,msg", [
    (("q1", "", "left"), "annotator"),
    (("q1", "x", "maybe"), "choice"),
    (("nope", "x", "left"), "unknown item"),
])
def test_label_validation(args, msg):
    with pytest.raises(ValidationError, match=msg):
        loaded().add_label(*args)


def test_duplicate_label_rejected():
    s = loaded()
    s.add_label("q1", "x", "left")
    with pytest.raises(ValidationError, match="already"):
        s.add_label("q1", "x", "right")


def test_bad_import():
    with pytest.raises(ValidationError):
        Store().import_jsonl('{"id": "a", "prompt": "p"}')


# ------------------------------------------------------------ quality + export

def _simulate(store: Store):
    """3 good annotators who pick the better answer, 1 spammer who always clicks left."""
    truth = {"q1": "A", "q2": "B", "q3": "tie", "q4": "B", "q5": "A", "gold1": "A", "gold2": "B"}
    for name in ["ana", "ben", "cara"]:
        for item_id, t in truth.items():
            store.add_label(item_id, name, click_for(item_id, name, t), confidence=3)
    for item_id in truth:
        store.add_label(item_id, "spam", "left", confidence=1)
    return truth


def test_quality_flags_spammer_and_exports_clean_pairs():
    s = loaded(target_labels=4)
    truth = _simulate(s)
    st = {a.annotator: a for a in annotator_stats(s.items(), s.labels())}
    assert st["ana"].gold_accuracy == 1.0 and not st["ana"].flagged
    assert st["spam"].left_rate == 1.0
    recs = {r["id"]: r for r in dpo_records(s)}
    assert set(recs) == {"q1", "q2", "q4", "q5"}          # tie item and gold items excluded
    item = s.item("q2")
    assert recs["q2"]["chosen"] == item.response_b and recs["q2"]["rejected"] == item.response_a
    assert all(r["agreement"] >= 0.6 for r in recs.values())
    assert truth["q3"] == "tie"


def test_majority_marks_split_as_tie():
    from prefstudio.store import Label
    labels = [Label("i", "a", "A", 2, "", False), Label("i", "b", "B", 2, "", False)]
    assert majority(labels)["i"][0] == "tie"


def test_stats_and_leaderboard():
    s = loaded(target_labels=4)
    _simulate(s)
    out = stats(s)
    assert out["labels"] == 28 and out["exportable_pairs"] == 4
    assert out["leaderboard"][0]["model"] == "model-alpha"
    assert len(model_comparisons(s)) == 20  # gold labels excluded


# ------------------------------------------------------------ HTTP API

@pytest.fixture()
def server():
    store = loaded()
    srv = make_server(store, port=0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers, r.read()


def _post(url, body: bytes, ctype="application/json"):
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_label_flow(server):
    status, headers, body = _get(server + "/")
    assert status == 200 and b"Preference Studio" in body
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    nxt = json.loads(_get(server + "/api/next?annotator=web")[2])
    assert "model_a" not in nxt and "left" in nxt          # blind judging
    status, out = _post(server + "/api/label", json.dumps(
        {"item_id": nxt["item_id"], "annotator": "web", "choice": "left", "confidence": 3}).encode())
    assert status == 201 and out["stored_as"] in ("A", "B")
    stats_ = json.loads(_get(server + "/api/stats")[2])
    assert stats_["labels"] == 1


def test_http_errors(server):
    assert _post(server + "/api/label", b"{bad")[0] == 400
    assert _post(server + "/api/label", json.dumps({"item_id": "q1", "annotator": "w", "choice": "x"}).encode())[0] == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(server + "/api/next")
    assert e.value.code == 400


def test_http_import_and_export(server):
    status, out = _post(server + "/api/items", b'{"id":"n1","prompt":"p","response_a":"a","response_b":"b"}\n',
                        "application/x-ndjson")
    assert status == 201 and out["imported"] == 1
    status, _, body = _get(server + "/api/export/dpo")
    assert status == 200 and body == b""   # nothing labelled yet
