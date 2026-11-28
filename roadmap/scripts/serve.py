"""Local preview server for the roadmap.

index.html is authored without the <!doctype>/<head> skeleton (the claude.ai artifact host adds it),
so this server wraps it on the fly. The GitHub Pages workflow does the same wrapping at build time.

    python3 roadmap/scripts/serve.py [port]
"""

from __future__ import annotations

import http.server
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAD = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
        '<style>:root{padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}'
        'body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>\n')


def wrap_page() -> bytes:
    return (HEAD + (ROOT / "index.html").read_text(encoding="utf-8") + "\n</body></html>\n").encode("utf-8")


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        if self.path.split("?")[0] in ("/", "/index.html"):
            body = wrap_page()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def end_headers(self):
        if self.path.endswith(".json") or self.path.endswith(".js"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(ROOT)))
    print(f"Serving roadmap at http://localhost:{port}")
    server.serve_forever()
