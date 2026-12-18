"""The GitHub wiki build, offline: pages link to each other, and nothing GitHub drops is left in."""

import re

import publish_github_wiki as wiki


def test_every_page_builds_with_working_links_and_no_stripped_html(tmp_path):
    (tmp_path / "Home.md").write_text("My own welcome.\n\nold text\n")
    figs = wiki.build(tmp_path, "0" * 40)
    pages = {p.stem: p.read_text() for p in tmp_path.glob("*.md")}
    assert sum(name.startswith("Chapter-") for name in pages) == 22
    images = {f["slug"] + ".png" for f in figs.values()}
    for name, text in pages.items():
        prose = re.sub(r"(?s)```.*?```|\$?`[^`\n]+`\$?", "", text)
        assert not re.search(r"<(svg|div|span)|\$\$|\t", prose), name
        assert set(re.findall(re.escape(wiki.W) + r"/([^)\s#]+)", text)) <= set(pages), name
        assert set(re.findall(re.escape(wiki.RAW) + r"/([^)\s]+)", text)) <= images, name


def test_home_keeps_the_owners_text_on_every_rebuild(tmp_path):
    home = tmp_path / "Home.md"
    home.write_text("My own welcome.\n")
    wiki.build(tmp_path, "0" * 40)
    first = home.read_text()
    assert first.startswith("My own welcome.\n\n" + wiki.MARKER)
    home.write_text(first.replace("My own welcome.", "Edited.\n\nTwo paragraphs."))
    wiki.build(tmp_path, "0" * 40)
    assert home.read_text() == first.replace("My own welcome.", "Edited.\n\nTwo paragraphs.")


def test_maths_is_rewritten_for_github_but_code_is_not():
    got = wiki.math("* a $x$ `$y$`:\n  $$\\operatorname{F}(x)$$\n")
    assert "$`x`$ `$y$`" in got
    assert "\n```math\n\\mathrm{F}(x)\n```\n" in got
