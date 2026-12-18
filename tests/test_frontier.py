"""The experiments' reference code, checked where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from afml import entropy, experiments, roughness, stats


def test_psr_is_half_at_its_own_sharpe_and_rises_with_sample():
    r = np.random.default_rng(0).normal(0.05, 1, 500)
    assert stats.psr(r, stats.sharpe(r)) == pytest.approx(0.5)
    assert stats.psr(np.tile(r, 4)) > stats.psr(r) > 0.5


def test_min_trl_matches_psr_threshold_and_min_btl_grows_with_trials():
    r = np.random.default_rng(1).normal(0.1, 1, 400)
    # At T = min_trl, PSR(benchmark) equals 1 - alpha exactly
    n_req = stats.min_trl(r, benchmark=0.0, alpha=0.05)
    sr = stats.sharpe(r)
    var = stats.sharpe_var(r)
    assert stats.norm.cdf(sr * np.sqrt(n_req - 1) / np.sqrt(var)) == pytest.approx(0.95)
    assert np.isinf(stats.min_trl(r, benchmark=sr + 0.01))
    assert stats.min_btl(100, 1.0) > stats.min_btl(10, 1.0) > 0


def test_ar1_psr_restores_calibration_on_autocorrelated_non_normal_noise():
    from scipy.signal import lfilter

    rng = np.random.default_rng(10)
    rho = 0.5
    eps = (rng.chisquare(4, size=(400, 700)) - 4) / np.sqrt(8)
    z = lfilter([np.sqrt(1 - rho**2)], [1.0, -rho], eps, axis=1)[:, 100:]
    naive_fa = np.mean([stats.psr(x, normal=True) > 0.95 for x in z])
    ar1_fa = np.mean([stats.psr(x, autocorr=True) > 0.95 for x in z])
    assert naive_fa > 0.15  # i.i.d. Normal badly over-rejects
    assert 0.02 < ar1_fa < 0.09  # AR(1) + non-Normal restores ~5% calibration


def test_power_fdr_and_effective_trials():
    r = np.random.default_rng(11).normal(0.0, 1.0, 500)
    # At the null (sr_alt == benchmark), power equals alpha
    p0 = stats.sharpe_power(r, sr_alt=0.0, benchmark=0.0, alpha=0.05)
    assert p0 == pytest.approx(0.05, abs=0.01)
    assert stats.sharpe_power(r, sr_alt=0.2, benchmark=0.0, alpha=0.05) > 0.95
    # With 5% prior and 50% power, a 5% p-value still leaves ~66% posterior FDR
    fdr = stats.bayesian_fdr(0.05, power=0.5, prior_true=0.05)
    assert fdr == pytest.approx(0.05 * 0.95 / (0.05 * 0.95 + 0.5 * 0.05))
    # Search-adjusted FDR (lopezdeprado/FDR-in-Finance) equals bayesian_fdr at K=1
    assert stats.search_adjusted_fdr(0.05, power=0.5, prior_true=0.05, n_trials=1) == pytest.approx(
        fdr
    )
    # Searching K=10 null-heavy trials raises familywise alpha_K substantially
    fdr_k10 = stats.search_adjusted_fdr(0.05, power=0.5, prior_true=0.05, n_trials=10)
    assert 0.0 < fdr_k10 < 1.0 and fdr_k10 > 0.4
    # Identical or sign-flipped columns -> N_eff = 1; independent columns -> N_eff ≈ N
    dup = pd.DataFrame({f"c{i}": (r if i % 2 == 0 else -r) for i in range(10)})
    ind = pd.DataFrame(np.random.default_rng(12).normal(size=(2000, 10)))
    assert stats.effective_trials(dup) == pytest.approx(1.0)
    assert stats.effective_trials(ind) > 9.5


def test_expected_max_sharpe_matches_simulation():
    draws = np.random.default_rng(0).normal(0, 0.1, (4000, 50))
    assert stats.expected_max_sharpe(draws[0] / draws[0].std(ddof=1) * 0.1) == pytest.approx(
        draws.max(axis=1).mean(), rel=0.05)


def test_dsr_rejects_the_best_of_many_random_strategies():
    looks_good, survives = [], []
    for seed in range(40):
        noise = pd.DataFrame(np.random.default_rng(seed).normal(0, 1, (500, 100)))
        sr = noise.apply(stats.sharpe)
        best = noise[sr.idxmax()]
        looks_good.append(stats.psr(best) > 0.95)  # if you forget the other 99
        survives.append(stats.dsr(best, sr) > 0.95)
    assert np.mean(looks_good) > 0.9
    assert np.mean(survives) <= 0.1


def test_pbo_is_near_half_for_noise_and_zero_for_real_skill():
    rng = np.random.default_rng(2)
    pbos = [stats.pbo(pd.DataFrame(rng.normal(0, 1, (1000, 30))), 8) for _ in range(20)]
    assert np.mean(pbos) == pytest.approx(0.5, abs=0.12)
    # The rank is out of N + 1: with two skill-less strategies PBO is a coin flip, not certain.
    # (Dividing by N gave 1.0 for N = 2 and 0.6 for N = 10.)
    for n in (2, 10):
        few = [stats.pbo(pd.DataFrame(rng.normal(0, 1, (240, n))), 6) for _ in range(300)]
        assert np.mean(few) == pytest.approx(0.5, abs=0.05)
    skilled = pd.DataFrame(rng.normal(0, 1, (1000, 30)))
    skilled[0] += 0.5
    assert stats.pbo(skilled, 8) == 0


def test_cluster_ci_is_wider_when_clusters_move_together():
    rng = np.random.default_rng(3)
    month = np.repeat(np.arange(12), 10)
    v = rng.normal(0, 1, 12)[month] + rng.normal(0, 0.1, 120)
    _, lo, hi = stats.cluster_ci(v, month)
    _, lo_iid, hi_iid = stats.cluster_ci(v, np.arange(120))
    assert hi - lo > 2 * (hi_iid - lo_iid)


def test_hurst_of_random_walk_and_white_noise():
    e = np.random.default_rng(4).normal(size=100_000)
    assert roughness.hurst(e.cumsum()) == pytest.approx(0.5, abs=0.02)
    assert roughness.hurst(e) == pytest.approx(0.0, abs=0.01)


def test_mixed_hurst_finds_persistence_under_a_random_walk():
    """Given exactly a·Δ + b·Δ^1.5, the plain slope is biased to ½ and the mixture is not."""
    lags = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    m = 5 * lags + 0.5 * lags**1.5
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(roughness, "structure_function", lambda x, k: m)
        assert roughness.mixed_hurst(None, lags) == pytest.approx(0.75, abs=0.01)
        assert roughness.hurst(None, lags) < 0.65


def test_mixed_hurst_is_arbitrary_on_noise_but_the_plain_slope_is_not():
    """Why run_19x reports ``persistent``: the two-part fit cannot say 'no memory'."""
    walks = [np.random.default_rng(s).normal(size=20_000).cumsum() for s in range(10)]
    assert np.std([roughness.mixed_hurst(x, experiments.FLOW_LAGS) for x in walks]) > 0.05
    plain = [roughness.hurst(x, experiments.FLOW_LAGS) for x in walks]
    assert np.mean(plain) == pytest.approx(0.5, abs=0.02) and np.std(plain) < 0.03


def test_smooth_volatility_looks_rough_once_estimated():
    spot, rv = roughness.simulate_log_vol_ou(8000, 30, 0.005, 1.0, np.random.default_rng(5))
    assert roughness.hurst(spot) == pytest.approx(0.5, abs=0.05)
    assert roughness.hurst(rv) < 0.25


def test_entropy_known_answers():
    coin = np.random.default_rng(6).integers(0, 2, 40_000)
    assert entropy.block_entropy(coin) == pytest.approx(1, abs=0.001)
    assert entropy.block_entropy(np.tile([0, 1], 1000)) == 0
    assert entropy.predictability(coin) == pytest.approx(0, abs=0.001)
    assert entropy.predictability(np.tile([0, 1], 1000)) == pytest.approx(1, abs=0.01)
    assert entropy.encode_signs([1, 2, 2, 1, 3]).tolist() == [1, 0, 1]


def test_overlap_inflates_t_but_not_when_disjoint():
    t = experiments.overlap_table(np.random.default_rng(7).normal(size=3000), n_shuffles=200)
    assert t.loc[48, "false alarms overlapping"] > 0.4
    assert t.loc[48, "false alarms disjoint"] < 0.12
    assert t.loc[48, "false alarms corrected"] < 0.05
    assert t.loc[1, "t overlapping"] == t.loc[1, "t disjoint"]


def test_only_the_undelayed_rule_sees_the_future(close):
    """Without the delay, a rule earns the very move that produced its signal."""
    honest = experiments.rule_returns(close, 1, 1, 1, delay=1, fee=0)
    leaky = experiments.rule_returns(close, 1, 1, 1, delay=0, fee=0)
    assert (leaky >= 0).all()
    assert stats.sharpe(leaky) > 1
    assert abs(stats.sharpe(honest)) < 0.1


def test_every_experiment_runs_on_synthetic_trades(trades):
    """Keys stay stable and numbers finite: the frozen CSVs and the notebooks depend on both."""
    for exp in ("04x", "11x", "14x", "18x"):
        out = experiments.RUNS[exp](trades)
        assert all(np.isfinite(float(v)) for v in out.values()), exp
