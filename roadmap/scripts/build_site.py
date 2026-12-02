"""Build the static roadmap site for GitHub Pages.

Wraps index.html in the document skeleton (as serve.py does) and copies app.js and data/.

    python3 roadmap/scripts/build_site.py _site
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from serve import ROOT, wrap_page  # noqa: E402


def build(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    (out / "index.html").write_bytes(wrap_page())
    shutil.copy2(ROOT / "app.js", out / "app.js")
    for f in sorted((ROOT / "data").glob("*.json")):
        shutil.copy2(f, out / "data" / f.name)
    (out / ".nojekyll").write_text("")
    print(f"Built {out} ({len(list((out / 'data').iterdir()))} data files)")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "_site"))
