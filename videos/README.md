# Video lectures

Narrated Manim lectures for the book, rendered by `videos/render.py` (Kokoro voice, local) and
written to `data/cache/video/chNN.mp4` + `.srt` (large files stay out of git).

| Chapter | Scenes | Length | Notes |
|---|---|---|---|
| ch01 · Financial ML as a Distinct Subject | C01–C10 (incl. **C10Progress**) | ~7.7 min | Sisyphus vs assembly line, pitfalls, multiple testing, concave lifecycle, real DOGE audit (`videos/data/ch01.json`), quantamental, progress scene |
| ch02 · Financial Data Structures | C01–C18 + **C19Progress** | ~39 min | Follows `wiki/afml/chapters/ch02.md` and real panel data (`videos/data/ch02.json`) |
| ch03 · Labelling | C01–C14 + **C15Progress** | ~30 min | Real path between barriers, placebo, meta-labeling |

**Progress closing scene (Dec 2026).** All three lectures end with *What changed since this lecture was
recorded*: the trust layer (30-trial hash-chained ledger, experiment contract, 5 dataset chains,
8 pinned foundation models, 12-question retrieval bank), AFML Proof (best of 48 rules on DOGE
2022-10: PSR 0.965 → DSR 0.015, PBO 0.42, verdict fail), discovery (citation graph 3/8 vs keyword
radar 0/8 on the gold list; fraud graph 19x row PR-AUC 0.124 → row+graph 0.974, recall@5% 26.1% →
98.5%, placebo 0.135/25.0%), and the OpenVerify-inspired verification layer (VCP protocol,
code-grounded quote/number checks, LLM verifier with repeated criteria and bounded tournament,
fast verifier trained on the ledger, sample-and-verify harness, MCP `verify_claim`, live Lambda
endpoint). Every number spoken is in `docs/product.md`, `docs/citation-graph.md`,
`docs/fraud-graph.md`, `docs/OPENVERIFY.md` or `research/claims.yml`.

Voice: the lectures use Kokoro-82M's highest-graded voice ``af_heart`` (grade A in the Kokoro voice
table) at speed 0.95, with local synthesis and cached WAVs. ``videos/speech_text.py`` spells acronyms
and symbols the way a narrator says them (PSR → "P S R", MinTRL → "min T R L", → → "to", · → pause,
2024/25 → "twenty twenty four to twenty five", R27.8 → "rand 27.8", vcp-0.1 → "V C P zero point one")
so nothing is read as punctuation or an initialism. The progress scenes were re-voiced on
24 Dec 2026 and spliced into the finished MP4s and SRTs.

Re-render one chapter (needs the optional `video` group, plus the local Kokoro models and tts cache
under `data/cache`):

```bash
uv sync --group video
uv run python videos/render.py ch02 -s C19     # just the progress scene
uv run python videos/render.py ch02            # whole chapter (~15 min)
```

`tests/test_videos.py` checks scene order, that every scene is narrated, cue/animation agreement
and pronunciation rules without rendering. The progress scene was rendered on 24 Dec 2026 and
appended to both finished MP4s and SRTs in `data/cache/video/`; ch01 was rendered in full on
24 Dec 2026 (7.7 min, 1080p60, 10 scenes).
