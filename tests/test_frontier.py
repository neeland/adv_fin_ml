"""The experiments' reference code, checked where the right answer is known."""

import numpy as np
import pandas as pd
import pytest

from afml import entropy, experiments, roughness, stats


def test_psr_is_half_at_its_own_sharpe_and_rises_with_sample():
    r = np.random.default_rng(0).normal(0.05, 1, 500)
    assert stats.psr(r, stats.sharpe(r)) == pytest.approx(0.5)
    assert stats.psr(np.tile(r, 4)) > stats.psr(r) > 0.5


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
    for exp in ("04x", "11x", "18x"):
        out = experiments.RUNS[exp](trades)
        assert all(np.isfinite(float(v)) for v in out.values()), exp
