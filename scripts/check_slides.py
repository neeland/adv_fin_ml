"""List the slides whose content runs past the bottom of the slide, measured in Chrome.

    uv run --with playwright python scripts/check_slides.py            # every deck
    uv run --with playwright python scripts/check_slides.py ch02 ch03  # some decks

Exits with status 1 if any slide overflows. Needs Google Chrome.
"""

from __future__ import annotations

import sys
from pathlib import Path

HTML = Path(__file__).resolve().parents[1] / "wiki" / "afml" / "html"
# Marp sizes display maths only on the slide being shown, so step through the slides one by one,
# and measure layout offsets (not screen boxes), which Marp's scaling of the slide cannot change.
MEASURE = """() => {
  const s = document.querySelector('svg.bespoke-marp-active section[id]');
  const footer = s.querySelector('footer');
  const limit = footer ? footer.offsetTop : s.offsetHeight;
  const body = [...s.children].filter(e => e !== footer && e.tagName !== 'HEADER');
  const low = Math.max(...body.map(e => e.offsetTop + e.offsetHeight));
  return [Math.round(low - limit), (s.querySelector('h1,h2') || {}).textContent];
}"""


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
            page.evaluate("document.fonts.ready")
            n = page.evaluate("document.querySelectorAll('svg.bespoke-marp-slide').length")
            for i in range(1, n + 1):
                page.evaluate(f"location.hash = '#{i}'")
                page.wait_for_function(f"document.querySelector('svg.bespoke-marp-active section[id=\"{i}\"]')")
                page.wait_for_timeout(40)
                over, title = page.evaluate(MEASURE)
                if over > 0:
                    bad += 1
                    print(f"{deck.stem} slide {i}: {over}px too long · {title}")
        browser.close()
    print(f"{len(decks)} decks checked, {bad} slides too long")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
