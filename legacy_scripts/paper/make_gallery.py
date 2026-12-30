"""One HTML page with every figure, to pick the ones worth editing.

Run last, from the repo root:
    poetry run python scripts/paper/make_gallery.py
"""

# ================================================================
# 0. Section: IMPORTS
# ================================================================
from html import escape
from pathlib import Path

from paper_common import OUTPUT_ROOT

# ================================================================
# 1. Section: Inputs
# ================================================================
GALLERY_PATH: Path = OUTPUT_ROOT / "index.html"
STYLE: str = """
body { font-family: Diagramm, sans-serif; margin: 24px; }
section { display: grid; gap: 16px;
          grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); }
figure { margin: 0; border: 1px solid #c0c2c3; padding: 8px; }
img { width: 100%; height: 220px; object-fit: contain; }
figcaption { font-size: 13px; overflow-wrap: anywhere; }
"""


# ================================================================
# 2. Section: Functions
# ================================================================
def main() -> None:
    folders: dict[Path, list[Path]] = {}
    for path in sorted(OUTPUT_ROOT.rglob("*.png")):
        folders.setdefault(path.parent.relative_to(OUTPUT_ROOT), []).append(path)

    parts = [f"<!DOCTYPE html><meta charset='utf-8'><style>{STYLE}</style>"]
    parts.append("<title>Paper figures</title><h1>Paper figures</h1>")
    for folder, paths in folders.items():
        parts.append(f"<h2>{escape(str(folder))}</h2><section>")
        parts.extend(_card(path) for path in paths)
        parts.append("</section>")
    GALLERY_PATH.write_text("\n".join(parts), encoding="utf-8")
    print(f"saved {GALLERY_PATH} ({sum(map(len, folders.values()))} figures)")


# ──────────────────────────────────────────────────────
# 2.1 Subsection: Helper Functions
# ──────────────────────────────────────────────────────
def _card(path: Path) -> str:
    png = path.relative_to(OUTPUT_ROOT)
    svg = png.with_suffix(".svg")
    target = svg if (OUTPUT_ROOT / svg).exists() else png
    return (
        f"<figure><a href='{escape(str(target))}'>"
        f"<img loading='lazy' src='{escape(str(png))}'></a>"
        f"<figcaption>{escape(path.stem)}</figcaption></figure>"
    )


if __name__ == "__main__":
    main()
