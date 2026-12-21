"""List the slides whose content runs past the bottom of the slide, measured in Chrome.

    uv run --with playwright python scripts/check_slides.py            # every deck
    uv run --with playwright python scripts/check_slides.py ch02 ch03  # some decks

Exits with status 1 if any slide overflows. Needs Google Chrome.
"""

from __future__ import annotations

import sys
from pathlib import Path

HTML = Path(__file__).resolve().parents[1] / "wiki" / "afml" / "html"
MEASURE = """() => [...document.querySelectorAll('section[id]')].map((s, i) => {
  const box = s.getBoundingClientRect(), scale = box.height / s.offsetHeight || 1;
  const footer = s.querySelector('footer');
  const limit = footer ? footer.getBoundingClientRect().top : box.bottom;
  const body = [...s.children].filter(e => e !== footer && e.tagName !== 'HEADER');
  const low = Math.max(...body.map(e => e.getBoundingClientRect().bottom));
  return [i + 1, Math.round((low - limit) / scale), (s.querySelector('h1,h2') || {}).textContent];
})"""


def main() -> int:
    from playwright.sync_api import sync_playwright

    decks = [p for p in sorted(HTML.glob("*.html")) if p.name != "index.html"
             and (len(sys.argv) == 1 or p.name.startswith(tuple(sys.argv[1:])))]
    bad = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        for deck in decks:
            page.goto(deck.as_uri(), wait_until="load")
            page.add_style_tag(content="svg.bespoke-marp-slide{display:block!important}")
            page.evaluate("document.fonts.ready")
            for i, over, title in page.evaluate(MEASURE):
                if over > 0:
                    bad += 1
                    print(f"{deck.stem} slide {i}: {over}px too long · {title}")
        browser.close()
    print(f"{len(decks)} decks checked, {bad} slides too long")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
