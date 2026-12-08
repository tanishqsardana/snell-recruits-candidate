"""Read-only viewer for results.jsonl, logs/ and evals/.

    python3 tools/viewer/serve.py [--port 8765]

Files are reread on every page load; nothing is written.
"""

import argparse
import json
import pathlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = pathlib.Path(__file__).with_name("index.html")


def jsonl(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # blank, or a line still being written
    return rows


def load():
    threads = {}
    for name in ("dev", "batch"):
        path = ROOT / "data" / f"{name}_threads.json"
        if path.exists():
            for t in json.loads(path.read_text(encoding="utf-8")):
                threads[t["id"]] = {**t, "set": name}
    logs = sorted(ROOT.glob("logs/*.jsonl"), reverse=True) + sorted(ROOT.glob("evals/**/*log*/*.jsonl")) \
        + sorted(ROOT.glob("evals/*/*_log.jsonl"))
    runs = [{"name": str(p.relative_to(ROOT)), "records": jsonl(p)} for p in logs]
    outputs = [ROOT / "results.jsonl"] + sorted(ROOT.glob("evals/*/*_results.jsonl"))
    results = {str(p.relative_to(ROOT)): jsonl(p) for p in outputs if p.exists()}
    return {"threads": threads, "runs": [r for r in runs if r["records"]], "results": results}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body, kind = PAGE.read_bytes(), "text/html"
        elif self.path == "/data":
            body, kind = json.dumps(load()).encode(), "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    port = ap.parse_args().port
    print(f"http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
