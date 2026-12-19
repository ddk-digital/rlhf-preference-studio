"""Web app: a labelling UI and a small JSON API, on the standard-library HTTP server.

    GET  /                      labelling UI
    GET  /dashboard             quality + leaderboard dashboard
    GET  /api/next?annotator=   next item for this annotator (display order already randomised)
    POST /api/label             {item_id, annotator, choice: left|right|tie, confidence, rationale, duration_ms}
    POST /api/items             JSONL body of items to import
    GET  /api/stats             agreement, annotator flags, Bradley-Terry leaderboard
    GET  /api/export/dpo        DPO-ready JSONL of high-agreement pairs
"""
from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .export import dpo_jsonl, stats
from .store import Store, ValidationError

MAX_BODY = 5 * 1024 * 1024


def _page(name: str) -> bytes:
    return resources.files("prefstudio").joinpath("static", name).read_bytes()


def make_handler(store: Store):
    class Handler(BaseHTTPRequestHandler):
        server_version = "prefstudio"

        def log_message(self, fmt, *args):  # quiet by default
            pass

        def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode())

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise ValidationError("request body too large")
            return self.rfile.read(n)

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path == "/":
                return self._send(200, _page("label.html"), "text/html; charset=utf-8")
            if url.path == "/dashboard":
                return self._send(200, _page("dashboard.html"), "text/html; charset=utf-8")
            if url.path == "/app.js":
                return self._send(200, _page("app.js"), "text/javascript; charset=utf-8")
            if url.path == "/api/next":
                annotator = (q.get("annotator") or [""])[0].strip()
                if not annotator:
                    return self._json(400, {"error": "annotator is required"})
                nxt = store.next_item(annotator)
                if nxt is None:
                    return self._json(200, {"done": True})
                item, swapped = nxt
                left, right = (item.response_b, item.response_a) if swapped else (item.response_a, item.response_b)
                # Model names are deliberately not sent: annotators must judge blind.
                return self._json(200, {"done": False, "item_id": item.id, "prompt": item.prompt,
                                        "left": left, "right": right})
            if url.path == "/api/stats":
                return self._json(200, stats(store))
            if url.path == "/api/export/dpo":
                return self._send(200, dpo_jsonl(store).encode(), "application/x-ndjson")
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            url = urlparse(self.path)
            try:
                if url.path == "/api/label":
                    d = json.loads(self._body() or b"{}")
                    lb = store.add_label(str(d.get("item_id", "")), str(d.get("annotator", "")).strip(),
                                         d.get("choice"), int(d.get("confidence", 2)),
                                         str(d.get("rationale", "")), d.get("duration_ms"))
                    return self._json(201, {"ok": True, "stored_as": lb.choice})
                if url.path == "/api/items":
                    n = store.import_jsonl(self._body().decode("utf-8"))
                    return self._json(201, {"imported": n})
            except ValidationError as exc:
                return self._json(400, {"error": str(exc)})
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                return self._json(400, {"error": f"bad request: {exc}"})
            return self._json(404, {"error": "not found"})

    return Handler


def make_server(store: Store, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(store))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="prefstudio", description="RLHF preference-labelling studio")
    p.add_argument("--db", default="prefstudio.sqlite")
    p.add_argument("--load", help="JSONL file of items to import on start")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--labels-per-item", type=int, default=3)
    p.add_argument("--gold-rate", type=float, default=0.1)
    a = p.parse_args(argv)
    store = Store(a.db, target_labels=a.labels_per_item, gold_rate=a.gold_rate)
    if a.load:
        print(f"imported {store.import_jsonl(Path(a.load).read_text(encoding='utf-8'))} items")
    srv = make_server(store, port=a.port)
    print(f"Labelling UI:  http://127.0.0.1:{a.port}/\nDashboard:     http://127.0.0.1:{a.port}/dashboard")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
