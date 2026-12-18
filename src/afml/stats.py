"""Backtest statistics, selection bias, and Sharpe ratio inference (AFML ch. 11, 12, 14).

Includes López de Prado's ``quantresearch.org`` extensions through 2026:
- Probabilistic Sharpe Ratio (PSR) and Minimum Track Record Length (MinTRL, SSRN 1821643)
- Jointly non-Normal and AR(1) serially correlated Sharpe variance (López de Prado, Lipton &
  Zoonekynd, JPM 2026, SSRN 5520741)
- False Strategy Theorem, Minimum Backtest Length (MinBTL, SSRN 2308659), and DSR (SSRN 2460551)
- Statistical power and Bayesian False Discovery Rate (pFDR / oFDR, SSRN 3193697 & 5520741)
- Probability of Backtest Overfitting via CSCV (PBO, SSRN 2326253)

All Sharpe ratios here are *per observation*, not annualised: the tests need the
sample size and the Sharpe ratio in the same units.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


def sharpe(returns) -> float:
    """Mean over standard deviation, per observation. 0 for a constant series."""
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else 0.0


def lag1_autocorr(returns) -> float:
    """Sample lag-1 autocorrelation clipped to (-0.99, 0.99); 0 for constant/short series."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 3 or r[:-1].std() == 0 or r[1:].std() == 0:
        return 0.0
    rho = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    return float(np.clip(rho, -0.99, 0.99)) if np.isfinite(rho) else 0.0


def _sr_var_factor(sr: float, g3: float, g4: float, rho: float = 0.0) -> float:
    """Asymptotic variance multiplier v so Var(SR_hat) ≈ v / (T - 1) under AR(1) + non-Normality."""
    c1 = (1 + rho) / (1 - rho)
    c2 = (1 + rho + rho**2) / (1 - rho**2)
    c3 = (1 + rho**2) / (1 - rho**2)
    return float(max(c1 - c2 * g3 * sr + c3 * (g4 - 1) / 4 * sr**2, 1e-12))


def sharpe_var(returns, autocorr: bool = False, normal: bool = False) -> float:
    """Asymptotic variance factor v(SR) such that Var(SR_hat) ≈ v / (T - 1).

    * ``normal=True, autocorr=False``: classic i.i.d. Gaussian variance ``1 + 0.5 * SR²``.
    * ``normal=False, autocorr=False``: Mertens (2002) / Bailey & López de Prado (2012)
      ``1 - γ3·SR + (γ4 - 1)/4·SR²`` (``quantresearch.org/PSR.py.txt``).
    * ``autocorr=True``: AR(1) serial-correlation + higher-moment variance factor
      (López de Prado, Lipton & Zoonekynd, JPM 2026).
    """
    r = np.asarray(returns, dtype=float)
    sr = sharpe(r)
    g3 = 0.0 if normal else float(skew(r))
    g4 = 3.0 if normal else float(kurtosis(r, fisher=False))
    rho = lag1_autocorr(r) if autocorr else 0.0
    return _sr_var_factor(sr, g3, g4, rho)


def psr(returns, benchmark: float = 0.0, autocorr: bool = False, normal: bool = False) -> float:
    """Probabilistic Sharpe ratio (AFML 14.7.2; extended in JPM 2026): P[true SR > benchmark].

    Default ``autocorr=False, normal=False`` matches AFML 14.7.2 and ``PSR.py.txt``.
    Set ``autocorr=True`` to adjust for AR(1) serial correlation as well as skewness and kurtosis.
    """
    r = np.asarray(returns, dtype=float)
    sr = sharpe(r)
    var = sharpe_var(r, autocorr=autocorr, normal=normal)
    return float(norm.cdf((sr - benchmark) * np.sqrt(len(r) - 1) / np.sqrt(var)))


def min_trl(returns, benchmark: float = 0.0, alpha: float = 0.05,
            autocorr: bool = False, normal: bool = False) -> float:
    """Minimum Track Record Length (Bailey & López de Prado 2012, ``PSR.py.txt``; JPM 2026).

    Observations required for ``SR_hat > benchmark`` to reach confidence ``1 - alpha``:
    ``MinTRL = 1 + v · (Z_{1-alpha} / (SR_hat - benchmark))²``. Returns ``inf`` if
    ``SR_hat <= benchmark``.
    """
    r = np.asarray(returns, dtype=float)
    sr = sharpe(r)
    if sr <= benchmark:
        return float(np.inf)
    var = sharpe_var(r, autocorr=autocorr, normal=normal)
    z = float(norm.ppf(1 - alpha))
    return float(1.0 + var * (z / (sr - benchmark)) ** 2)


def expected_max_sharpe(trial_sharpes, n_eff: float | None = None) -> float:
    """False strategy theorem (AFML 14.7.3, ``DSR.py.txt``): best SR expected from N trials.

    E[max] ≈ sd(SR)·((1-γ)·Z⁻¹[1 - 1/N] + γ·Z⁻¹[1 - 1/(N·e)]), γ = Euler-Mascheroni.
    Pass ``n_eff`` to replace the raw trial count with an effective number of independent trials.
    """
    s = np.asarray(trial_sharpes, dtype=float)
    n = float(len(s)) if n_eff is None else float(n_eff)
    if len(s) < 2 or n <= 1.0:
        return 0.0
    g = np.euler_gamma
    return float(s.std(ddof=1) * ((1 - g) * norm.ppf(1 - 1 / n)
                                  + g * norm.ppf(1 - 1 / (n * np.e))))


def min_btl(n_trials: float, target_sharpe: float, sr_std: float = 1.0) -> float:
    """Minimum Backtest Length (Bailey et al. 2014, SSRN 2308659; AFML 11.5).

    Minimum sample size needed so ``n_trials`` independent skill-less trials with cross-sectional
    dispersion ``sr_std`` are not expected to reach ``target_sharpe`` by luck alone.
    """
    if n_trials <= 1.0:
        return 0.0
    if target_sharpe <= 0.0:
        return float(np.inf)
    g = np.euler_gamma
    emax = sr_std * ((1 - g) * norm.ppf(1 - 1 / n_trials)
                     + g * norm.ppf(1 - 1 / (n_trials * np.e)))
    return float((emax / target_sharpe) ** 2)


def effective_trials(trials: pd.DataFrame) -> float:
    """Effective number of independent trials from the trial return correlation matrix.

    Uses the sign-invariant participation ratio ``N_eff = N² / Σ_{i,j} ρ_{ij}²`` (= (tr C)²/tr(C²)):
    identical or opposite-sign strategies count as 1 trial; uncorrelated strategies count as N.
    """
    n = trials.shape[1]
    if n <= 1:
        return float(n)
    corr = np.nan_to_num(trials.corr().to_numpy(dtype=float), nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return float(n * n / np.sum(corr**2))


def dsr(returns, trial_sharpes, autocorr: bool = False, n_eff: float | None = None) -> float:
    """Deflated Sharpe ratio: PSR against the best Sharpe luck alone would have produced."""
    return psr(returns, expected_max_sharpe(trial_sharpes, n_eff=n_eff), autocorr=autocorr)


def sharpe_power(returns, sr_alt: float, benchmark: float = 0.0, alpha: float = 0.05,
                 autocorr: bool = False) -> float:
    """Statistical power (1 - β) of a level-``alpha`` Sharpe test at alternative ``sr_alt``.

    Implements López de Prado (JPM 2022, SSRN 3193697) and López de Prado, Lipton & Zoonekynd
    (JPM 2026, SSRN 5520741) using the return series' sample skewness, kurtosis, and (optionally)
    AR(1) lag-1 autocorrelation.
    """
    r = np.asarray(returns, dtype=float)
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))
    rho = lag1_autocorr(r) if autocorr else 0.0
    se0 = np.sqrt(_sr_var_factor(benchmark, g3, g4, rho) / (len(r) - 1))
    se1 = np.sqrt(_sr_var_factor(sr_alt, g3, g4, rho) / (len(r) - 1))
    z_crit = float(norm.ppf(1 - alpha))
    return float(norm.cdf(((sr_alt - benchmark) - z_crit * se0) / se1))


def bayesian_fdr(alpha: float, power: float, prior_true: float = 0.05) -> float:
    """Bayesian False Discovery Rate P[H0 | reject] (pFDR / oFDR, SSRN 3193697 & 5520741).

    Pass a fixed significance threshold ``alpha`` for pFDR, or an observed p-value ``1 - PSR``
    for the observed FDR (oFDR) of a single strategy.
    """
    false_pos = alpha * (1.0 - prior_true)
    true_pos = power * prior_true
    denom = false_pos + true_pos
    return float(false_pos / denom) if denom > 0 else 0.0


def search_adjusted_fdr(alpha: float, power: float, prior_true: float = 0.05,
                        n_trials: float = 1.0) -> float:
    """Search-adjusted False Discovery Rate under ``n_trials`` independent trials.

    Implements López de Prado (2026, ``github.com/lopezdeprado/FDR-in-Finance``,
    *The False Discovery Rate in Finance: Identification Failure and Search-Adjusted Estimation*):
      - ``alpha_K = 1 - (1 - alpha) ** K`` (familywise Type I error)
      - ``beta_K = ([pi0*(1-alpha) + (1-pi0)*beta]**K - [pi0*(1-alpha)]**K) / (1 - pi0**K)``
      - ``pi0_K = pi0 ** K`` (probability that all K trials are null)
      - ``FDR_search = (alpha_K * pi0_K) / (alpha_K * pi0_K + (1 - beta_K) * (1 - pi0_K))``

    Reduces identically to ``bayesian_fdr(alpha, power, prior_true)`` when ``n_trials == 1``.
    """
    k = float(max(n_trials, 1.0))
    pi0 = 1.0 - float(prior_true)
    beta = 1.0 - float(power)
    alpha_k = 1.0 - (1.0 - alpha) ** k
    pi0_k = pi0 ** k
    if 1.0 - pi0_k <= 0.0:
        return 1.0
    beta_k = ((pi0 * (1.0 - alpha) + (1.0 - pi0) * beta) ** k - (pi0 * (1.0 - alpha)) ** k) / (
        1.0 - pi0_k
    )
    false_pos = alpha_k * pi0_k
    true_pos = (1.0 - beta_k) * (1.0 - pi0_k)
    denom = false_pos + true_pos
    return float(false_pos / denom) if denom > 0 else 0.0


def pbo(trials: pd.DataFrame, n_blocks: int = 10) -> float:
    """Probability of backtest overfitting by CSCV (AFML 11.6, 12; ``CSCV_1.py.txt``).

    ``trials``: one column of returns per strategy tried. Cut time into ``n_blocks``; for every
    way to call half of them in-sample, pick the best in-sample strategy and find its relative
    rank out of sample, ``ω = rank / (N + 1)`` (rank 1 = worst of N, ties averaged), as in
    Bailey, Borwein, López de Prado and Zhu (2017). PBO is the share of splits with
    ``λ = log(ω / (1 - ω)) ≤ 0``, i.e. ``ω ≤ ½``: the in-sample winner is no better than median.

    Dividing by ``N + 1`` (not ``N``) is what makes PBO = ½ for skill-less strategies: with
    ``N`` strategies, ``#worse / N ≤ ½`` also counts a winner that beat more than half the field.
    """
    from scipy.stats import rankdata

    blocks = np.array_split(trials.to_numpy(dtype=float), n_blocks)
    n = np.array([len(b) for b in blocks])[:, None]
    s1 = np.array([b.sum(axis=0) for b in blocks])
    s2 = np.array([(b**2).sum(axis=0) for b in blocks])
    n_strategies = trials.shape[1]

    def block_sharpe(idx):
        m = n[idx].sum()
        mean = s1[idx].sum(axis=0) / m
        sd = np.sqrt(np.maximum(s2[idx].sum(axis=0) / m - mean**2, 1e-300))
        return mean / sd

    bad, splits = 0, list(combinations(range(n_blocks), n_blocks // 2))
    for ins in splits:
        outs = [i for i in range(n_blocks) if i not in ins]
        best = np.argmax(block_sharpe(list(ins)))
        omega = rankdata(block_sharpe(outs))[best] / (n_strategies + 1)
        bad += omega <= 0.5
    return bad / len(splits)


def cluster_ci(values: pd.Series, clusters, level: float = 0.95, n_boot: int = 4000,
               seed: int = 0) -> tuple[float, float, float]:
    """Mean and bootstrap interval, resampling whole clusters (e.g. calendar months).

    Coins move together, so two coins in one month are not two independent observations.
    """
    df = pd.DataFrame({"v": np.asarray(values, dtype=float), "c": np.asarray(clusters)}).dropna()
    g = df.groupby("c")["v"].agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(df["v"].mean()), float(lo), float(hi)
