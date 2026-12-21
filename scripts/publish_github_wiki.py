"""Build the GitHub wiki from this checkout, and push it only when asked.

    uv run python scripts/publish_github_wiki.py          # build in data/cache/github_wiki, show changes
    uv run python scripts/publish_github_wiki.py --push   # the same, then commit and push the wiki

Sources: the Marp decks in ``wiki/afml/src``, ``docs/``, ``exercises/bug_hunts``, the tutor skills and
``research/claims.yml``. Run it from an up-to-date ``main``: pages link to files on ``main``.

Only the pages this script writes are touched. On Home, everything above the marker comment is yours.
GitHub wikis strip inline SVG and Marp's HTML, so charts become PNGs (needs Chrome or Chromium; set
``CHROME`` if it is not found) and slides become plain Markdown.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CLONE = ROOT / "data" / "cache" / "github_wiki"
REMOTE = "git@github.com:neeland/adv_fin_ml.wiki.git"
GH = "https://github.com/neeland/adv_fin_ml"
W = GH + "/wiki"
RAW = "https://raw.githubusercontent.com/wiki/neeland/adv_fin_ml/images"
PAGES = "https://neeland.github.io/adv_fin_ml"
MARKER = "<!-- Generated below by scripts/publish_github_wiki.py. Edit above this line only. -->"
MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def blob(path: str) -> str:
    path = path.rstrip("/")
    assert (ROOT / path).exists(), f"link to a missing file: {path}"
    return f"{GH}/{'tree' if (ROOT / path).is_dir() else 'blob'}/main/{path}"


PAGE = {
    "docs/datasets.md": "Datasets-Map",
    "docs/tutor-setup.md": "Learning-with-an-Agent",
    "docs/audit-2026-12.md": "Audit-Report-December-2026",
    "docs/curriculum.md": "Curriculum",
    "exercises/bug_hunts": "Bug-Hunts",
    "exercises/bug_hunts/README.md": "Bug-Hunts",
    ".claude/skills/socratic-tutor/SKILL.md": "Skill-Socratic-Tutor",
    ".claude/skills/check-my-work/SKILL.md": "Skill-Check-My-Work",
    ".claude/skills/leakage-audit/SKILL.md": "Skill-Leakage-Audit",
    ".claude/skills/frontier-lesson/SKILL.md": "Skill-Frontier-Lesson",
}


def math(text):
    """GitHub-safe maths; code spans and fences are left alone.

    Display equations go to the left margin: GitHub does not render a ```math block in a list item
    that also has inline maths. GitHub also refuses ``\\operatorname``.
    """
    keep = []

    def stash(m):
        keep.append(m.group(0))
        return f"\x00{len(keep) - 1}\x00"

    text = re.sub(r"(?ms)^[ ]*```.*?^[ ]*```[ ]*$", stash, text)
    text = re.sub(r"`[^`\n]+`|\\\$", stash, text)  # code spans and literal \$ signs
    text = re.sub(r"\\operatorname\{", r"\\mathrm{", text)

    def disp(m):
        body = " ".join(m.group(1).split())
        return f"\n```math\n{body}\n```\n"

    text = re.sub(r"(?ms)^[ ]*\$\$(.+?)\$\$[ ]*$", disp, text)
    assert "$$" not in text, text[text.index("$$") - 80 :][:200]
    text = re.sub(r"\$(?=\S)([^$\n]+?)(?<=\S)\$(?!\d)", lambda m: f"$`{m.group(1)}`$", text)
    text = re.sub(r"(?<!`)\$(?=1 (?:basket|index))", r"\\$", text)
    return re.sub("\x00(\\d+)\x00", lambda m: keep[int(m.group(1))], text)


def links(text, base):
    def f(m):
        t = m.group(1)
        if re.match(r"(https?:|#|mailto:)", t):
            return m.group(0)
        p, _, frag = t.partition("#")
        p = posixpath.normpath(posixpath.join(base, p))
        u = f"{W}/{PAGE[p]}" if p in PAGE else blob(p)
        return f"]({u}{'#' + frag if frag else ''})"

    return re.sub(r"\]\(([^)\s]+)\)", f, text)


def figure(name, alt, owner, figs):
    svg = (ROOT / "wiki/afml/html/img" / f"{name}.svg").read_text()
    h = hashlib.sha1(svg.encode()).hexdigest()
    if h not in figs:
        slug = f"{name}-{h[:8]}"  # a changed chart gets a new file name, so no stale cached image
        figs[h] = dict(
            slug=slug,
            svg=svg,
            title=re.split(r"\. ", alt)[0],
            alt=alt,
            owners=[],
        )
    if owner not in figs[h]["owners"]:
        figs[h]["owners"].append(owner)
    return f"![{figs[h]['alt']}]({RAW}/{figs[h]['slug']}.png)"


PILL = {"pill-ok": "✅", "pill-bad": "❌", "pill-mix": "⚖️", "pill-open": "🟡"}


def inline(s):
    s = re.sub(
        r'<span class="pill (pill-\w+)">(.*?)</span>',
        lambda m: f"{PILL[m.group(1)]} {m.group(2)}",
        s,
    )
    s = re.sub(r"<code>(.*?)</code>", lambda m: "`" + html.unescape(m.group(1)) + "`", s)
    return re.sub(r"<b[^>]*>(.*?)</b>", r"**\1**", s)


def deck(name, page, figs):
    s = (ROOT / "wiki/afml/src" / name).read_text()
    # the first one is a typo in the deck: the backslash-t of "to" was saved as a tab
    s = s.replace("$k \to T$", "k → T").replace("the $O(T^3)$ wall", "the O(T³) wall")
    assert "\t" not in s, name
    body = re.split(r"(?m)^---\s*$", s, maxsplit=2)[2]
    out = []
    for slide in re.split(r"(?m)^---\s*$", body):
        slide = re.sub(r"<!-- _class: \w+ -->", "", slide)
        k = re.search(r'<div class="kicker">(.*?)</div>', slide)
        kick = k.group(1) if k else ""
        if k:
            slide = slide.replace(k.group(0), "")
        slide = re.sub(r'(?m)^<div class="note"><a href="index.html">.*$', "", slide)
        slide = re.sub(r"(?m)^# .*$", "", slide)
        tiles = re.findall(r'<div class="tile"><b[^>]*>(.*?)</b><span>(.*?)</span></div>', slide)
        if tiles:
            row = " · ".join(f"**{a}** {b}" for a, b in tiles)
            slide = re.sub(r'(?s)<div class="tiles">.*?\n</div>', lambda m, row=row: "> " + row, slide)
        slide = re.sub(
            r"!\[([^\]]*)\]\(\.\./html/img/([\w-]+)\.svg\)",
            lambda m: figure(m.group(2), m.group(1), page, figs),
            slide,
        )
        slide = re.sub(r'<div class="note">(.*?)</div>', r"\1", slide)
        slide = re.sub(r"</?div[^>]*>", "\n", slide)
        slide = inline(slide)
        if re.match(r"Chapter \d+ · \d+ of \d+$", kick):
            pass  # a slide counter means nothing on a page
        elif re.search(r"(?m)^## ", slide):
            slide = re.sub(r"(?m)^(## .*)$", lambda m, kick=kick: f"{m.group(1)}\n\n*{kick}*", slide, count=1)
        else:
            slide = f"*{kick}*\n\n" + slide
        out.append(slide.strip())
    t = math(re.sub(r"\n{3,}", "\n\n", "\n\n".join(out)))
    return re.sub(r"\n{3,}", "\n\n", t) + "\n"


def flat(text):
    """A claims.yml field on one line, with absolute values as code."""
    return math(re.sub(r"\|(t|psr_naive - psr_ar1)\|", r"`|\1|`", " ".join(text.split())))


def write(out, page, text, src):
    foot = " · ".join(f"[`{p}`]({blob(p)})" for p in src)
    (out / f"{page}.md").write_text(text.rstrip() + f"\n\n---\n\nSource: {foot}\n")


def doc(path):
    s = (ROOT / path).read_text()
    s = re.sub(r"(?s)\A---\n.*?\n---\n", "", s)
    s = re.sub(r"(?m)\A\s*# .*\n", "", s)
    return math(links(s, posixpath.dirname(path))).strip() + "\n"


def intro(home: Path) -> str:
    """The owner's own text at the top of Home: all above the marker, or else the first paragraph."""
    text = home.read_text() if home.exists() else ""
    return (text.split(MARKER)[0] if MARKER in text else text.split("\n\n")[0]).strip()


def build(out: Path, sha: str) -> dict:
    """Write every page to ``out`` and return the charts they use."""
    figs: dict = {}
    # ---- chapters
    chap = []
    for p in sorted((ROOT / "wiki/afml/src").glob("ch*.md")):
        title = re.search(r"(?m)^# Ch\. \d+ · (.*)$", p.read_text()).group(1)
        n = int(p.name[2:4])
        chap.append(
            (
                n,
                title,
                p.name,
                f"Chapter-{n:02d}-" + re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-"),
            )
        )
    assert [c[0] for c in chap] == list(range(1, 23))

    def part(n):
        return 1 if n <= 5 else 2 if n <= 9 else 3 if n <= 16 else 4

    PARTS = {
        1: ("Part-1-Data-Analysis", "Part 1 · Data analysis", "02-part1-data-analysis.md"),
        2: ("Part-2-Modelling", "Part 2 · Modelling", "03-part2-modelling.md"),
        3: (
            "Part-3-Backtesting-and-Allocation",
            "Part 3 · Backtesting and allocation",
            "04-part3-backtesting.md",
        ),
        4: (
            "Parts-4-and-5-Features-and-HPC",
            "Parts 4 & 5 · Features and HPC",
            "05-part4-features-and-hpc.md",
        ),
    }
    nbs = sorted(f"notebooks/{p.name}" for p in (ROOT / "notebooks").glob("*.ipynb"))
    for i, (n, _, f, page) in enumerate(chap):
        nav = [f"[← Ch. {chap[i - 1][0]}]({W}/{chap[i - 1][3]})"] if i else []
        nav += [f"[{PARTS[part(n)][1]}]({W}/{PARTS[part(n)][0]})"]
        if i < 21:
            nav.append(f"[Ch. {n + 1} →]({W}/{chap[i + 1][3]})")
        nav = " · ".join(nav)
        own = [x for x in nbs if re.match(rf"notebooks/{n:02d}[a-z]?_", x)]
        extra = (
            ["**Notebooks:** " + " · ".join(f"[`{Path(x).stem}`]({blob(x)})" for x in own)]
            if own
            else []
        )
        extra.append(f"**Slides:** [this chapter as a deck]({PAGES}/{f[:-3]}.html)")
        if n in (7, 11):
            extra.append(f"**Exercise:** [bug hunt]({W}/Bug-Hunts)")
        extra.append(
            f'**Practise:** ask Claude Code *"teach me chapter {n}"* ([how]({W}/Learning-with-an-Agent))'
        )
        write(
            out,
            page,
            nav
            + "\n\n"
            + deck(f, page, figs)
            + "\n## Continue\n\n"
            + "\n".join("* " + e for e in extra)
            + "\n\n"
            + nav,
            [f"wiki/afml/src/{f}"],
        )
    for k, (page, _, f) in PARTS.items():
        lst = "\n".join(f"* [Ch. {n} · {t}]({W}/{pg})" for n, t, _, pg in chap if part(n) == k)
        write(
            out,
            page,
            "## Chapters in this part\n\n" + lst + "\n\n" + deck(f, page, figs),
            [f"wiki/afml/src/{f}"],
        )
    write(
        out,
        "Course-Map",
        deck("01-course-map.md", "Course-Map", figs),
        ["wiki/afml/src/01-course-map.md"],
    )

    # ---- frontier verdicts
    V = {
        "supported": "✅ supported",
        "not supported": "❌ not supported",
        "mixed": "⚖️ mixed",
        "not run": "🟡 not run",
    }
    t = (
        deck("06-frontier-and-ecosystem.md", "Frontier-Verdicts", figs)
        + "\n## Every claim in full\n\nThe decision rule was written before the sweep ran. A verdict covers this repo's data only, not the paper.\n"
    )
    for c in yaml.safe_load((ROOT / "research/claims.yml").read_text()):
        kind, ident = c["source"].split(":", 1)
        url = ("https://arxiv.org/abs/" if kind == "arxiv" else "https://doi.org/") + ident
        pg = chap[int(c["chapter"]) - 1][3]
        t += f"\n### Ch. {int(c['chapter'])} · {flat(c['claim'])}\n\n**Verdict:** {V[c['verdict']]} · [paper]({url}) · [chapter guide]({W}/{pg})"
        if c.get("experiment"):
            t += f" · [`{c['experiment']}`]({blob('notebooks/' + c['experiment'] + '.ipynb')})"
        t += f"\n\n> {flat(c['quote'])}\n\n* **Decision rule:** {flat(c['test'])}\n"
        if c.get("finding"):
            t += f"* **Finding:** {flat(c['finding'])}\n"
    write(
        out,
        "Frontier-Verdicts",
        t,
        ["wiki/afml/src/06-frontier-and-ecosystem.md", "research/claims.yml"],
    )

    # ---- docs, exercises, skills
    write(out, "Curriculum", doc("docs/curriculum.md"), ["docs/curriculum.md"])
    write(out, "Datasets-Map", doc("docs/datasets.md"), ["docs/datasets.md"])
    write(
        out,
        "Learning-with-an-Agent",
        doc("docs/tutor-setup.md")
        + f"""
## The skills in full

* [Socratic tutor]({W}/Skill-Socratic-Tutor): be taught and quizzed, one question at a time
* [Check my work]({W}/Skill-Check-My-Work): hints on your own attempt, never the answer
* [Leakage audit]({W}/Skill-Leakage-Audit): a 10-point checklist you can also use by hand
* [Frontier lesson]({W}/Skill-Frontier-Lesson): turn a recent paper into a tested claim
""",
        ["docs/tutor-setup.md"],
    )
    write(
        out,
        "Audit-Report-December-2026",
        f"> **Spoiler:** this report explains both bugs in the [bug hunts]({W}/Bug-Hunts). Try those first.\n\n"
        + doc("docs/audit-2026-12.md"),
        ["docs/audit-2026-12.md"],
    )
    hunt = "\n## The code\n\nEach file is the version that shipped, with the bug still in it.\n"
    for f in ("pbo_bug.py", "embargo_bug.py", "test_bug_hunts.py"):
        hunt += f"\n<details><summary><code>{f}</code></summary>\n\n```python\n{(ROOT / 'exercises/bug_hunts' / f).read_text().strip()}\n```\n\n</details>\n"
    hunt += f"\nFinished both? The [audit report]({W}/Audit-Report-December-2026) explains each bug and what it changed.\n"
    write(out, "Bug-Hunts", doc("exercises/bug_hunts/README.md") + hunt, ["exercises/bug_hunts"])
    for path, page in PAGE.items():
        if not page.startswith("Skill-"):
            continue
        name = path.split("/")[2]
        lead = f"[← Learning with an agent]({W}/Learning-with-an-Agent)\n\nThis is the `{name}` skill as the agent reads it.\n\n"
        src = [path]
        if name == "socratic-tutor":
            lic = path.replace("SKILL.md", "LICENSE")
            lead += f"Written by Jane Street ([`agent_skills`](https://github.com/janestreet/agent_skills)), copyright 2026 Jane Street Group, LLC, used under the [MIT License]({blob(lic)}).\n\n"
        write(out, page, lead + doc(path), src)

    # ---- figures
    g = (
        "Every chart in the guides, drawn from the frozen 31-symbol-month sweeps. The two flow diagrams are on the "
        + f"[datasets map]({W}/Datasets-Map) and [learning with an agent]({W}/Learning-with-an-Agent).\n"
    )
    for f in sorted(figs.values(), key=lambda f: f["title"]):
        own = " · ".join(f"[{o.replace('-', ' ')}]({W}/{o})" for o in f["owners"])
        g += f"\n## {f['title']}\n\n![{f['alt']}]({RAW}/{f['slug']}.png)\n\nUsed in: {own}\n"
    (out / "Figures.md").write_text(g)

    # ---- home, sidebar, footer
    home = f"""Learn López de Prado's *Advances in Financial Machine Learning* by building it, on real tick data. This wiki holds the reading; the [repository]({GH}) holds the notebooks you run.

## Start here

1. Read the [course map]({W}/Course-Map) to see how the chapters fit together.
2. Pick a chapter below and open its notebook. Make your prediction before you run the result.
3. Write the *Your turn* function yourself, then run its check.
4. Stuck, or want to be tested? See [learning with an agent]({W}/Learning-with-an-Agent).

## Chapter guides
"""
    for k, (pg, label, _) in PARTS.items():
        home += (
            f"\n### [{label}]({W}/{pg})\n\n"
            + "\n".join(f"* [Ch. {n} · {t}]({W}/{p})" for n, t, _, p in chap if part(n) == k)
            + "\n"
        )
    home += f"""
## Practice and evidence

| Page | What it is for |
|---|---|
| [Curriculum]({W}/Curriculum) | Every notebook, what you implement in it, and whether it is built |
| [Bug hunts]({W}/Bug-Hunts) | Two real bugs from this repo, with failing tests and hints |
| [Frontier verdicts]({W}/Frontier-Verdicts) | Claims from recent papers, tested on 31 symbol-months |
| [Figures]({W}/Figures) | Every chart in one place |
| [Datasets map]({W}/Datasets-Map) | Which public data serves which chapter |
| [Audit report, December 2026]({W}/Audit-Report-December-2026) | What was checked and fixed (contains bug-hunt answers) |
"""
    (out / "Home.md").write_text(f"{intro(out / 'Home.md')}\n\n{MARKER}\n\n{home}")
    side = f"**[Home]({W})**\n\n* [Course map]({W}/Course-Map)\n* [Curriculum]({W}/Curriculum)\n"
    for k, (pg, label, _) in PARTS.items():
        side += (
            f"\n**[{label}]({W}/{pg})**\n\n"
            + "\n".join(f"* [{n} · {t}]({W}/{p})" for n, t, _, p in chap if part(n) == k)
            + "\n"
        )
    side += (
        f"\n**Practice**\n\n* [Bug hunts]({W}/Bug-Hunts)\n* [Learning with an agent]({W}/Learning-with-an-Agent)\n"
        + "".join(
            f"  * [{label}]({W}/Skill-{p})\n"
            for label, p in [
                ("Socratic tutor", "Socratic-Tutor"),
                ("Check my work", "Check-My-Work"),
                ("Leakage audit", "Leakage-Audit"),
                ("Frontier lesson", "Frontier-Lesson"),
            ]
        )
    )
    side += f"\n**Evidence**\n\n* [Frontier verdicts]({W}/Frontier-Verdicts)\n* [Figures]({W}/Figures)\n* [Datasets map]({W}/Datasets-Map)\n* [Audit report]({W}/Audit-Report-December-2026)\n"
    (out / "_Sidebar.md").write_text(side)
    (out / "_Footer.md").write_text(
        f"[Repository]({GH}) · [Slide decks]({PAGES}/) · Built from commit [`{sha[:7]}`]({GH}/commit/{sha})\n"
    )
    return figs


def render(figs: dict, images: Path) -> None:
    """Draw charts that are not in the wiki yet; drop the ones no page uses."""
    images.mkdir(exist_ok=True)
    wanted = {f["slug"] + ".png": f["svg"] for f in figs.values()}
    for old in images.glob("*.png"):
        if old.name not in wanted:
            old.unlink()
    missing = {name: svg for name, svg in wanted.items() if not (images / name).exists()}
    if not missing:
        return
    names = (MAC_CHROME, "google-chrome", "chromium", "chromium-browser")
    chrome = os.environ.get("CHROME") or next(filter(None, map(shutil.which, names)), None)
    if chrome is None:
        raise SystemExit("Charts need Chrome or Chromium. Install one, or set CHROME to its path.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for name, svg in missing.items():
            w, h = (round(float(v)) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups())
            page = Path(tmp) / "figure.html"
            # the decks start chart titles at x=240, which cuts off the longest ones
            page.write_text(
                "<!doctype html><meta charset=utf-8><style>body{margin:0;background:#fff}"
                f"svg{{display:block;width:{w}px;height:{h}px;font-family:Helvetica,Arial,sans-serif}}</style>"
                + svg[svg.index("<svg"):].replace('<text x="240" y="22"', '<text x="20" y="22"', 1)
            )
            subprocess.run(
                [
                    chrome,
                    "--headless",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    f"--user-data-dir={tmp}/profile",
                    "--force-device-scale-factor=2",
                    f"--window-size={w},{h}",
                    f"--screenshot={images / name}",
                    page.as_uri(),
                ],
                check=True,
                capture_output=True,
                timeout=30,
            )
            assert (images / name).exists(), f"Chrome did not draw {name}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--push", action="store_true", help="commit and push the wiki (it is public)")
    push = ap.parse_args().push
    if push:
        git("fetch", "-q", "origin", "main")
        if git("status", "--porcelain") or git("diff", "--name-only", "HEAD", "origin/main"):
            raise SystemExit(
                "Not pushed: this checkout differs from origin/main, which pages link to."
            )
    if (CLONE / ".git").exists():
        # CLONE is a cache: start from what is live, dropping any earlier unpushed build
        git("fetch", "-q", "origin", cwd=CLONE)
        git("reset", "-q", "--hard", "origin/master", cwd=CLONE)
        git("clean", "-fdq", cwd=CLONE)
    else:
        CLONE.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "-q", REMOTE, str(CLONE))
    render(build(CLONE, git("rev-parse", "HEAD").strip()), CLONE / "images")
    git("add", "-A", cwd=CLONE)
    changes = git("diff", "--cached", "--stat", cwd=CLONE)
    print(changes or "The wiki is already up to date.")
    if changes and push:
        git(
            "commit",
            "-qm",
            f"Rebuild from {git('rev-parse', '--short', 'HEAD').strip()}",
            cwd=CLONE,
        )
        git("push", "-q", "origin", "HEAD:master", cwd=CLONE)
        print(f"Published: {W}")
    elif changes:
        print(f"Not pushed. Read the pages in {CLONE}, then run again with --push.")


if __name__ == "__main__":
    main()
