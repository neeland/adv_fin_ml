"""Text handling for the lectures: cues, subtitles and pronunciation. Needs no video packages."""

from __future__ import annotations

import re

CAPTION_MAX = 84  # two lines of 42 characters
_CUE = re.compile(r"\{(\w+)\}\s*")
_SAID = re.compile(r"\[\[([^|\]]+)\|([^\]]+)\]\]")  # [[shown|spoken]]

# What the voice reads differently from what the subtitle shows. "eh" is the letter A.
_SPOKEN = [
    # acronyms and names the voice would otherwise spell or blur; spoken forms keep narration natural
    (r"\bMinTRL\b", "min T R L"),
    (r"\bMinBTL\b", "min B T L"),
    (r"\bPR-AUC\b", "P R eh you see"),
    (r"\bPSR\b", "P S R"),
    (r"\bDSR\b", "D S R"),
    (r"\bPBO\b", "P B O"),
    (r"\bVCP\b", "V C P"),
    (r"\bMCP\b", "M C P"),
    (r"\bLLM\b", "L L M"),
    (r"\bMRR\b", "M R R"),
    (r"\bverify_claim\b", "verify claim"),
    (r"vcp-0\.1", "V C P zero point one"),
    (r"\b2024/25\b", "twenty twenty four to twenty five"),
    (r"\bR(?=\d)", "rand "),
    (r"\s*→\s*", " to "),
    (r"\s*·\s*", ", "),
    (r"\s*—\s*|\s*–\s*", ", "),
    (r"\bk-th\b|\bk th\b", "kayth"),
    (r"\bt-th\b", "teeth"),
    (r"\bJarque[- ]Bera\b", "Zhark Berra"),
    (r"\bDOGE/USDT\b", "doge tether"),
    (r"\bUSDT\b", "tether"),
    (r"\bAUC\b", "eh you see"),
    (r"\bEWM\b", "ee double-you em"),
    (r"\bETF\b", "ee tee eff"),
    (r"\bPCA\b", "pee see eh"),
    (r"\bas-of\b", "as of"),
    (r"\bF1\b", "F one"),
    (r"(\d)\s*[–−]\s*(\d)", r"\1 to \2"),
    (r"\$([\d.,]*\d)( (?:thousand|million|billion))?", r"\1\2 dollars"),
    (r"\s*%", " percent"), (r"\s*≈\s*", " about "), (r"\s*×\s*", " times "), (r"−\s*", "minus "),
    (r"±\s*", "plus or minus "), (r"\s*σ\s*", " sigma "), (r"\s*τ\s*", " tau "),
    # the letter "a" as a symbol: at the end of a clause, or before a word no article can precede
    (r"\ba(?=\s*[,.;:?!)]|\s*$)", "eh"),
    (r"\ba(?= (?:is|equals?|equal to|times|plus|minus|over|and b|sigmas?|squared)\b)", "eh"),
]


def shown(text: str) -> str:
    """The subtitle version: ``[[shown|spoken]]`` keeps its first half."""
    return _SAID.sub(r"\1", text)


def say_as(text: str) -> str:
    """The version the voice reads: symbols spelled out, and letters and names respelled."""
    parts = _SAID.split(text)  # plain, shown, spoken, plain, ...
    out = []
    for i in range(0, len(parts), 3):
        s = parts[i]
        for pattern, new in _SPOKEN:
            if i + 1 < len(parts) and pattern.endswith(r"\s*$)"):
                pattern = r"\ba(?=\s*[,.;:?!)])"  # more text follows, so this is not the end
            s = re.sub(pattern, new, s)
        out.append(s)
        if i + 2 < len(parts):
            out.append(parts[i + 2])
    return re.sub(r"[ \t]+", " ", "".join(out)).strip()


def split_cues(text: str) -> tuple[str, list[tuple[str, int]]]:
    """Take the ``{name}`` marks out of ``text``; return it with each mark's position."""
    plain, marks, last = "", [], 0
    for m in _CUE.finditer(text):
        plain += text[last:m.start()]
        marks.append((m.group(1), len(plain)))
        last = m.end()
    plain += text[last:]
    tidy = plain.rstrip()
    return tidy, [(n, min(at, len(tidy))) for n, at in marks]


def sentences(text: str) -> list[tuple[int, str]]:
    """The sentences of ``text``, each with the position where it starts."""
    cuts = [0] + [m.end() for m in re.finditer(r"(?<=[.?!])\s+(?=[A-Z0-9\[“'\"])", text)] + [len(text)]
    out = [(a, text[a:b].rstrip()) for a, b in zip(cuts, cuts[1:], strict=False)]
    return [(a, s) for a, s in out if s]


def captions(sentence: str, limit: int = CAPTION_MAX) -> list[tuple[int, str]]:
    """Cut a sentence into subtitles of at most ``limit`` characters, at commas where possible.

    Returns (position in the sentence, subtitle of one or two lines).
    """
    out, at = [], 0
    while at < len(sentence):
        rest = sentence[at:]
        if len(shown(rest)) <= limit:
            out.append((at, rest))
            break
        spaces = [m.end() for m in re.finditer(r"\s+", rest) if rest[:m.end()].count("[[") == rest[:m.end()].count("]]")]
        fits = [e for e in spaces if len(shown(rest[:e].rstrip())) <= limit] or spaces[:1] or [len(rest)]
        ideal = min(limit, len(shown(rest)) / 2 + 8)
        cut = max(fits, key=lambda e: (rest[:e].rstrip()[-1] in ",;:") * 40 - abs(len(shown(rest[:e])) - ideal))
        out.append((at, rest[:cut].rstrip()))
        at += cut
    return [(a, _two_lines(shown(s))) for a, s in out]


def _two_lines(s: str) -> str:
    if len(s) <= CAPTION_MAX // 2:
        return s
    spaces = [i for i, c in enumerate(s) if c == " "]
    if not spaces:
        return s
    cut = min(spaces, key=lambda i: abs(i - len(s) / 2))
    return s[:cut] + "\n" + s[cut + 1:]
