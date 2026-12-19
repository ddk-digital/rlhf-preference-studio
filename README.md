# rlhf-preference-studio

**A self-hosted web app for collecting human preference data for RLHF and DPO, with the quality
controls real labelling teams use.**

Annotators compare two AI responses side by side and pick the better one. The studio handles the
parts that make preference data trustworthy: blind and randomised presentation, gold questions,
agreement statistics, annotator quality flags, a Bradley–Terry model leaderboard, and an export that
keeps only confident, high-agreement pairs.

```mermaid
flowchart LR
    I[items.jsonl<br/>prompt + 2 responses<br/>+ optional gold answer] --> S[(SQLite)]
    S --> A[Assignment<br/>fewest-labels-first<br/>gold injection]
    A --> UI[Labelling UI<br/>blind · random left/right<br/>keys 1/2/3 · confidence · rationale]
    UI --> S
    S --> Q[Quality<br/>gold accuracy · Fleiss' κ<br/>left-click bias · consensus agreement]
    Q --> C[Weighted consensus<br/>gold-accuracy × confidence]
    C --> D[DPO export<br/>prompt / chosen / rejected]
    S --> BT[Bradley–Terry leaderboard<br/>Elo scale + bootstrap CI]
```

## Why each feature exists

| Feature | Problem it solves |
|---|---|
| **Blind judging** | Model names never reach the browser, so brand loyalty can't sway labels. |
| **Randomised left/right per (item, annotator)** | Humans, like LLM judges, favour one side. Randomising order turns that bias into noise, and labels are stored in canonical A/B terms. |
| **Per-annotator "chose left" rate** | An annotator who clicks left 90% of the time is not reading. They get flagged. |
| **Gold questions** | Known-answer items are mixed in at a configurable rate and measure each annotator's accuracy. |
| **Fewest-labels-first assignment** | Spreads coverage evenly so every item reaches its target number of labels. |
| **Fleiss' kappa** | Chance-corrected agreement across all annotators, the standard health metric for a labelling project. |
| **Weighted consensus** | Votes are weighted by smoothed gold accuracy × self-reported confidence; exact splits stay ties. |
| **Strict DPO export** | Only pairs with a decisive consensus, ≥ 2 labels and ≥ 60% agreement are exported. Noisy pairs hurt reward models more than missing ones. |
| **Bradley–Terry leaderboard** | Every human comparison updates model strengths (MM algorithm, ties = half a win), shown on an Elo-like scale with bootstrap 95% intervals. |

## Quick start

```bash
pip install -e ".[dev]"
prefstudio --load examples/items.jsonl --labels-per-item 3 --gold-rate 0.1
# Labelling UI:  http://127.0.0.1:8000/
# Dashboard:     http://127.0.0.1:8000/dashboard
curl http://127.0.0.1:8000/api/export/dpo > train.jsonl
```

Item format (one per line; `gold` is optional and marks a quality-control item):

```json
{"id": "q2", "prompt": "What's a safe way to store user passwords?",
 "response_a": "Encrypt them with AES…", "response_b": "Hash them with Argon2id or bcrypt…",
 "model_a": "model-beta", "model_b": "model-alpha"}
```

DPO export line:

```json
{"id": "q2", "prompt": "…", "chosen": "Hash them with Argon2id…", "rejected": "Encrypt them with AES…",
 "agreement": 1.0, "n_labels": 4}
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/next?annotator=NAME` | next item (already in randomised display order) |
| POST | `/api/label` | `{item_id, annotator, choice: left\|right\|tie, confidence: 1-3, rationale, duration_ms}` |
| POST | `/api/items` | import JSONL |
| GET | `/api/stats` | kappa, annotator quality and flags, leaderboard |
| GET | `/api/export/dpo` | JSONL training pairs |

## Security notes

- All model text is rendered with `textContent`, never `innerHTML`, so a response containing `<script>` is
  shown, not executed. A strict `Content-Security-Policy` (`default-src 'self'`) backs this up.
- Request bodies are capped at 5 MB, inputs are validated server-side, and the database enforces one label per
  (item, annotator).
- It binds to `127.0.0.1` by default. Put it behind an authenticating reverse proxy before exposing it.

## Tests

```bash
pytest -q   # 18 tests
```

These cover Fleiss' kappa against the published Wikipedia worked example (κ = 0.210), Bradley–Terry recovering known
strengths from 3,000 simulated games, canonical storage under randomised display, the assignment policy, spammer
detection, export filtering, and the HTTP API against a live server.

## Stack

Python standard library only: `http.server`, `sqlite3`, plus vanilla JS and CSS.

## License

MIT
