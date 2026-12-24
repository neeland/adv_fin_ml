"""AFML Proof: audit a backtest against selection bias and Sharpe inference (ch. 11, 12, 14).

The product surface of the repo, in one offline command:

    python -m afml audit --returns r.csv --trials 100 --out report.md

It answers the question a reviewer asks: *after how many tries, is this track record still
impressive?* Given a return series and the number of trials (or the trial Sharpes, or the full
trial-returns matrix), it computes the Probabilistic Sharpe Ratio, the Deflated Sharpe Ratio, the
Minimum Track Record Length, the Minimum Backtest Length and, when a trial matrix is supplied, the
Probability of Backtest Overfitting. Every number carries the chapter and paper it rests on, and
the report states its own inputs so the result is reproducible. It does not place trades, does not
predict returns, and a pass is not an endorsement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import norm

from afml import __version__

VERSION = __version__
REFERENCES = {
    "psr": "AFML 14.7.2; Bailey & López de Prado (2012), SSRN 1821643",
    "min_trl": "Bailey & López de Prado (2012), SSRN 1821643",
    "dsr": "AFML 14.7.3; Bailey & López de Prado (2014), SSRN 2460551",
    "min_btl": "AFML 11.5; Bailey et al. (2014), SSRN 2308659",
    "pbo": "AFML 11.6, 12; Bailey et al. (2017), SSRN 2326253",
}


@dataclass
class Audit:
    """The audited numbers. ``verdict`` is pass, fail or undetermined."""

    n_obs: int
    sharpe: float
    psr: float
    dsr: float | None
    min_trl: float
    min_btl: float | None
    pbo: float | None
    excess_kurtosis: float
    skew: float
    autocorr: float
    trials: int | None
    trial_sharpe_std: float | None
    verdict: str
    reasons: list[str] = field(default_factory=list)
    references: dict = field(default_factory=lambda: dict(REFERENCES))


def deflated_sharpe(returns, n_trials: int | None = None, trial_sharpes=None,
                    sr_std: float | None = None, autocorr: bool = False) -> tuple[float, float]:
    """DSR against the expected best Sharpe from ``n_trials`` tries; returns (dsr, emax).

    Three ways to say how hard you searched, in decreasing fidelity:
    1. ``trial_sharpes``: the Sharpe of every try → exact expected maximum (AFML 14.7.3).
    2. ``n_trials`` with ``sr_std``: the number of tries and their dispersion.
    3. ``n_trials`` alone: dispersion falls back to the null standard error of a Sharpe
       estimate, ``1/sqrt(T-1)``, which is what one skill-less try has.
    """
    from afml import stats

    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if trial_sharpes is not None and len(trial_sharpes) >= 2:
        ts = np.asarray(trial_sharpes, dtype=float)
        n = int(n_trials or len(ts))
        emax = stats.expected_max_sharpe(ts, n_eff=n)
        std = float(ts.std(ddof=1))
    else:
        if not n_trials or n_trials < 2:
            return 0.0, 0.0
        std = float(sr_std) if sr_std else float(1.0 / np.sqrt(max(len(r) - 1, 1)))
        g = np.euler_gamma
        emax = std * ((1 - g) * norm.ppf(1 - 1 / n_trials)
                      + g * norm.ppf(1 - 1 / (n_trials * np.e)))
        n = int(n_trials)
    return float(stats.psr(r, benchmark=emax, autocorr=autocorr)), float(emax)


def audit_returns(returns, *, n_trials: int | None = None, trial_sharpes=None,
                  trials_matrix: pd.DataFrame | None = None, sr_std: float | None = None,
                  autocorr: bool = True, alpha: float = 0.05) -> Audit:
    """Run every test on one return series (per-observation, net of costs, as traded)."""
    from afml import stats

    r = pd.Series(returns, dtype=float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    if len(r) < 10:
        raise ValueError("need at least 10 returns to audit anything")
    if (n_trials is not None or trial_sharpes is not None) and (n_trials or 0) < 2 \
            and len(trial_sharpes or []) < 2:
        raise ValueError("n_trials must be at least 2: no search means nothing to deflate")
    sr = stats.sharpe(r)
    psr = stats.psr(r, autocorr=autocorr)
    mtrl = stats.min_trl(r, autocorr=autocorr)
    dsr_value, emax = (deflated_sharpe(r, n_trials, trial_sharpes, sr_std, autocorr)
                       if (n_trials or trial_sharpes is not None) else (None, None))
    n = int(n_trials or (len(trial_sharpes) if trial_sharpes is not None else 0)) or None
    std = None
    mbtl = None
    if n and n >= 2:
        if trial_sharpes is not None and len(trial_sharpes) >= 2:
            std = float(np.std(trial_sharpes, ddof=1))
        else:
            std = float(sr_std) if sr_std else float(1.0 / np.sqrt(len(r) - 1))
        mbtl = stats.min_btl(n, sr, std)
    pbo = stats.pbo(trials_matrix) if trials_matrix is not None else None

    reasons = []
    if dsr_value is None:
        verdict = "undetermined"
        reasons.append("no trial count supplied: the search adjustment cannot be computed")
    elif dsr_value >= 1 - alpha:
        verdict = "pass"
        reasons.append(f"DSR {dsr_value:.3f} ≥ {1 - alpha:.2f}: survives the search adjustment")
    else:
        verdict = "fail"
        reasons.append(f"DSR {dsr_value:.3f} < {1 - alpha:.2f}: not distinguishable from the best "
                       f"of {n} skill-less tries (expected max Sharpe {emax:.3f} per observation)")
    if pbo is not None:
        if pbo > 0.5:
            reasons.append(f"PBO {pbo:.2f} > 0.5: the in-sample winner lands below the median "
                           "out of sample more often than not")
            if verdict == "pass":
                verdict = "fail"
        else:
            reasons.append(f"PBO {pbo:.2f} ≤ 0.5: the in-sample winner stays above the median "
                           "out of sample more often than not")
    if np.isfinite(mtrl) and mtrl > len(r):
        reasons.append(f"MinTRL {mtrl:,.0f} observations > sample {len(r)}: the record is too "
                       "short for the test at this sample Sharpe")
    return Audit(
        n_obs=len(r), sharpe=float(sr), psr=float(psr), dsr=dsr_value,
        min_trl=float(mtrl), min_btl=None if mbtl is None else float(mbtl), pbo=pbo,
        excess_kurtosis=float(pd.Series(r).kurtosis()), skew=float(pd.Series(r).skew()),
        autocorr=float(stats.lag1_autocorr(r)), trials=n,
        trial_sharpe_std=std, verdict=verdict, reasons=reasons,
    )


def report_markdown(a: Audit, title: str = "Backtest audit", meta: dict | None = None) -> str:
    """A short, standalone report with every input, number and reference."""
    meta = meta or {}
    when = meta.get("date") or datetime.now(timezone.utc).date().isoformat()
    emoji = {"pass": "✅", "fail": "❌", "undetermined": "🟡"}[a.verdict]
    lines = [f"# {title}", "",
             f"**Verdict: {emoji} {a.verdict}** · AFML Proof {VERSION} · {when}", ""]
    for k, v in meta.items():
        if k not in {"date", "title"}:
            lines.append(f"- **{k}:** {v}")
    lines += [
        f"- **Returns:** {a.n_obs} observations, per-observation Sharpe {a.sharpe:.4f} "
        f"(≈ {a.sharpe * np.sqrt(252):.2f} annualised at 252 periods/year)",
        f"- **Trials declared:** {a.trials if a.trials else '—'}"
        + (f" · trial Sharpe dispersion {a.trial_sharpe_std:.4f} principal"
           if a.trial_sharpe_std is not None else ""),
        f"- **Autocorrelation (lag-1):** {a.autocorr:.3f} · "
        f"**skew** {a.skew:.3f} · **excess kurtosis** {a.excess_kurtosis:.2f}",
        "", "## Headline numbers", "",
        "| Test | Value | Meaning | Reference |", "|---|---|---|---|",
        f"| PSR | {a.psr:.3f} | P[true Sharpe > 0], adjusted for skew, kurtosis, AR(1) | "
        f"{REFERENCES['psr']} |",
        f"| DSR | {'—' if a.dsr is None else f'{a.dsr:.3f}'} | "
        "P[true Sharpe > best Sharpe luck would give after the search] | "
        f"{REFERENCES['dsr']} |",
        f"| MinTRL | {a.min_trl:,.0f} obs | observations needed to trust Sharpe > 0 at 95% | "
        f"{REFERENCES['min_trl']} |",
        f"| MinBTL | {'—' if a.min_btl is None else f'{a.min_btl:,.0f} obs'} | "
        "sample size below which the search alone can reach this Sharpe | "
        f"{REFERENCES['min_btl']} |",
        f"| PBO | {'—' if a.pbo is None else f'{a.pbo:.2f}'} | "
        "share of splits where the in-sample winner is below median out of sample | "
        f"{REFERENCES['pbo']} |",
        "", "## Why this verdict", ""]
    lines += [f"- {r}" for r in a.reasons]
    lines += ["", "## What this does not say", "",
              "A pass says the track record is unlikely given the number of trials declared. It is "
              "not a forecast, not investment advice, and it is only as honest as the trial count: "
              "an undeclared search deflates nothing. Count every parameter, rule, feature and "
              "dataset you tried openly (AFML 11.5, 14.7).", ""]
    return "\n".join(lines)


def report_html(md: str, title: str = "Backtest audit") -> str:
    """Minimal, self-contained HTML with a transparent background, for sharing or printing."""
    import html as _html
    import re

    body = []
    in_table = False
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set(cells[0]) <= {"-", ":", " "}:
                continue
            if not in_table:
                body.append("<table>")
                in_table = True
            tag = "th" if not body[-1].startswith("<tr") and "<tbody>" not in body[-1:] else "td"
            body.append("<tr>" + "".join(f"<{tag}>{_inline(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            body.append("</table>")
            in_table = False
        if line.startswith("## "):
            body.append(f"<h2>{_html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{_html.escape(line[2:])}</h1>")
        elif line.startswith("- "):
            body.append(f"<li>{_inline(line[2:])}</li>")
        elif line.strip():
            body.append(f"<p>{_inline(line)}</p>")
    if in_table:
        body.append("</table>")
    del re
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{_html.escape(title)}</title><style>"
            "body{background:transparent;color:#1b1f24;font:15px/1.5 system-ui,sans-serif;"
            "max-width:820px;margin:2rem auto;padding:0 1rem}"
            "table{border-collapse:collapse;width:100%}"
            "th,td{border-bottom:1px solid #d0d7de;padding:.4rem .5rem;text-align:left}"
            "code{background:rgba(127,127,127,.12);padding:.1em .3em;border-radius:4px}"
            "h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:1.6rem}"
            "</style></head><body>" + "\n".join(body) + "</body></html>")


def _inline(text: str) -> str:
    import html as _html
    import re

    esc = _html.escape(text)
    esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
    esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', esc)
    return esc
