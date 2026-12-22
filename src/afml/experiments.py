"""Frontier experiments: one function per experiment notebook, run on one symbol-month.

Each ``run_*`` takes the tick table and returns a flat dict of numbers. The notebook runs it on
the default month and explains it; ``scripts/sweep.py`` runs it on many symbol-months (here or on
remote machines through gpu-swarm) and freezes ``research/results/<id>.csv``.

    python -m afml.experiments --symbol DOGEUSDT --month 2023-09 --out some_dir
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from afml import bars, cv, data, entropy, features, filters, labeling, roughness, stats

RESULTS = data.ROOT / "research" / "results"
TAKER_FEE = 0.0005  # per side: Binance USDT-margined taker fee at the base tier


# ---------------------------------------------------------------- 03x · bars and labels (ch. 2-3)

def labelling_arms(trades: pd.DataFrame, n_bars: int = 3000) -> dict[str, pd.DataFrame]:
    """The same month under four sampling/labelling schemes, from textbook to AFML.

    Every arm returns the same columns: features plus ``t1``, ``ret`` (entry to exit) and ``label``.

    A return over more than an hour without a trade is missing data, not a market move: it is left
    out of the features, volatility and CUSUM sums, and labels that live through it are dropped.
    Rows that end exactly at the entry price keep the label 0: see :func:`score_arm`. ``.attrs``
    counts the labels dropped for a gap (``gap_labels``) and those zeros (``zero_labels``).
    """
    span = (trades.index[-1] - trades.index[0]).total_seconds()
    tb = bars.time_bars(trades, f"{max(int(span / n_bars), 1)}s")
    db = bars.dollar_bars(trades, trades["dollar"].sum() / n_bars)

    def arm(b, events, horizon):
        close, skip = b["close"], bars.spans_silence(b)
        if horizon == 1:  # next-bar prediction
            t1 = labeling.vertical_barrier(events, close, n_bars=1).dropna()
            lab = pd.DataFrame({"t1": t1, "ret": close.reindex(t1.to_numpy()).to_numpy()
                                / close.reindex(t1.index).to_numpy() - 1}, index=t1.index)
            lab["label"] = np.sign(lab["ret"]).astype(int)
        else:
            vol = labeling.ewm_vol(close, skip=skip) * np.sqrt(horizon) / 2
            t1 = labeling.vertical_barrier(events, close, n_bars=horizon)
            lab = labeling.triple_barrier(close, events, vol, t1)[["t1", "ret", "label"]]
        out = features.bar_features(b, skip=skip).join(lab, how="inner").dropna()
        gap = labeling.crosses(out["t1"], skip)
        kept = out[~gap]
        kept.attrs = {"gap_labels": int(gap.sum()), "zero_labels": int((kept["label"] == 0).sum())}
        return kept

    gap = bars.spans_silence(db)
    cusum = filters.cusum_filter(db["close"], 2 * labeling.ewm_vol(db["close"], skip=gap), skip=gap)
    return {"time bars, next bar": arm(tb, tb.index, 1),
            "time bars, triple barrier": arm(tb, tb.index, 20),
            "dollar bars, triple barrier": arm(db, db.index, 20),
            "CUSUM events, triple barrier": arm(db, cusum, 20)}


def score_arm(d: pd.DataFrame, n_trees: int = 200, seed: int = 0) -> dict:
    """Purged 5-fold CV of a random forest: skill over the majority class, and money after fees.

    A return of exactly 0 has no direction, so such rows are not trained on and not counted in
    ``accuracy`` and ``edge``. But nobody knows beforehand which bets will end flat. They are
    placed and pay the fee like any other, so they do count in ``n`` and in the returns per bet.
    """
    from sklearn.ensemble import RandomForestClassifier

    X, y = d.drop(columns=["t1", "ret", "label"]), d["label"]
    hit, base, gross = [], [], []
    for train, test in cv.PurgedKFold(5, d["t1"], embargo_pct=0.01).split(X):
        rf = RandomForestClassifier(n_trees, min_samples_leaf=20, max_features=3,
                                    random_state=seed, n_jobs=-1)
        train = train[y.iloc[train].to_numpy() != 0]
        pred = rf.fit(X.iloc[train], y.iloc[train]).predict(X.iloc[test])
        truth = y.iloc[test].to_numpy()
        moved = truth != 0
        hit.append(pred[moved] == truth[moved])
        base.append(truth[moved] == y.iloc[train].mode()[0])
        gross.append(pred * d["ret"].iloc[test].to_numpy())
    hit, base, gross = map(np.concatenate, (hit, base, gross))
    return {"n": len(d), "accuracy": hit.mean(), "edge": hit.mean() - base.mean(),
            "gross_bps": 1e4 * gross.mean(), "net_bps": 1e4 * (gross.mean() - 2 * TAKER_FEE)}


def run_03x(trades: pd.DataFrame) -> dict:
    keys = ["time_next", "time_tb", "dollar_tb", "cusum_tb"]
    out = {}
    for key, d in zip(keys, labelling_arms(trades).values(), strict=True):
        out |= {f"{key}_{k}": v for k, v in score_arm(d).items()}
    return out


# ---------------------------------------------------------------- 04x · overlapping returns (ch. 4)

def momentum_tstat(r, lookback: int, step: int = 1) -> tuple[float, int]:
    """Naive t-stat of corr(past ``lookback`` return, next ``lookback`` return), and n.

    ``step=1`` uses every bar, so neighbouring rows share almost all their data.
    ``step=lookback`` uses disjoint targets.
    """
    c = np.concatenate([[0.0], np.cumsum(np.asarray(r, dtype=float))])
    t = np.arange(lookback, len(c) - lookback, step)
    past, future = c[t] - c[t - lookback], c[t + lookback] - c[t]
    rho, n = np.corrcoef(past, future)[0, 1], len(t)
    return float(rho * np.sqrt((n - 2) / (1 - rho**2))), n


LOOKBACKS = (1, 3, 6, 12, 24, 48)


def overlap_table(r: np.ndarray, n_shuffles: int = 200, seed: int = 0) -> pd.DataFrame:
    """Per look-back: t-stats on real returns, and how often each method 'finds' momentum in noise.

    The noise is the same returns in shuffled order: same fat tails, no memory, so a 5% test
    should fire 5% of the time. ``corrected`` shrinks the overlapping t by sqrt(average uniqueness),
    which is 1/lookback for targets that each span ``lookback`` bars.
    """
    rng = np.random.default_rng(seed)
    shuffled = [rng.permutation(r) for _ in range(n_shuffles)]
    rows = {}
    for k in LOOKBACKS:
        over = np.array([momentum_tstat(s, k)[0] for s in shuffled])
        disjoint = np.array([momentum_tstat(s, k, k)[0] for s in shuffled])
        t_over, t_dis = momentum_tstat(r, k)[0], momentum_tstat(r, k, k)[0]
        rows[k] = {"t overlapping": t_over, "t disjoint": t_dis,
                   "t corrected": t_over / np.sqrt(k),
                   "false alarms overlapping": np.mean(np.abs(over) > 1.96),
                   "false alarms disjoint": np.mean(np.abs(disjoint) > 1.96),
                   "false alarms corrected": np.mean(np.abs(over) / np.sqrt(k) > 1.96)}
    return pd.DataFrame(rows).T.rename_axis("look-back")


def bar_close(trades: pd.DataFrame, n_bars: int = 3000) -> pd.Series:
    """Dollar-bar closes without the step across missing data (:func:`afml.bars.spliced_close`)."""
    return bars.spliced_close(bars.dollar_bars(trades, trades["dollar"].sum() / n_bars))


def bar_returns(trades: pd.DataFrame, n_bars: int = 3000) -> np.ndarray:
    return np.log(bar_close(trades, n_bars)).diff().dropna().to_numpy()


def run_04x(trades: pd.DataFrame) -> dict:
    t = overlap_table(bar_returns(trades), n_shuffles=100)
    out = {}
    for name, short in (("overlapping", "over"), ("disjoint", "dis"), ("corrected", "corr")):
        out |= {f"abs_t_{short}_{k}": abs(t.loc[k, f"t {name}"]) for k in LOOKBACKS}
        out |= {f"fa_{short}_{k}": t.loc[k, f"false alarms {name}"] for k in LOOKBACKS}
    return out


# ---------------------------------------------------------------- 05x · rough volatility (ch. 5)

def log_realised_variance(trades: pd.DataFrame, window_s: int = 300, step_s: int = 10) -> pd.Series:
    """log of the sum of squared ``step_s``-second returns in each window; NaN if nothing traded."""
    price = trades["price"].groupby(trades.index.floor(f"{step_s}s")).last()
    grid = pd.date_range(price.index[0], price.index[-1], freq=f"{step_s}s")
    seen = price.reindex(grid)
    r2 = np.log(seen.ffill(limit=window_s // step_s)).diff() ** 2
    rv = r2.groupby(r2.index.floor(f"{window_s}s")).sum(min_count=window_s // step_s // 2)
    return np.log(rv.where(rv > 0))


def ou_twin(log_rv: pd.Series, returns_per_window: int, rng: np.random.Generator,
            near: int = 12, far: int = 72) -> dict:
    """Roughness measured in a simulated market with smooth (H = ½) volatility, matched to the data.

    Mean reversion comes from the autocorrelations at lags ``near`` and ``far`` and the size of
    the volatility swings from the lag-``near`` autocovariance. Estimation noise in realised
    variance is independent across windows, so it does not enter either number.
    """
    x = log_rv - log_rv.mean()
    cov = {k: float((x * x.shift(k)).mean()) for k in (near, far)}
    ratio = np.clip(cov[far] / cov[near], 0.02, 0.98) if cov[near] > 0 else 0.02
    kappa = -np.log(ratio) / (far - near)
    sd = np.sqrt(max(cov[near], 1e-4) * np.exp(kappa * near))
    sims = [roughness.simulate_log_vol_ou(len(x), returns_per_window, kappa, sd, rng)
            for _ in range(20)]
    return {"kappa": kappa, "sd": sd,
            "H_spot": float(np.mean([roughness.hurst(s) for s, _ in sims])),
            "H_realised": float(np.mean([roughness.hurst(rv) for _, rv in sims])),
            "H_realised_sd": float(np.std([roughness.hurst(rv) for _, rv in sims]))}


def run_05x(trades: pd.DataFrame) -> dict:
    rv = log_realised_variance(trades)
    twin = ou_twin(rv, 30, np.random.default_rng(0))
    return {"H_data": roughness.hurst(rv), **twin}


# ---------------------------------------------------------------- 11x · leaky oracle (ch. 11-14)

def rule_returns(close: pd.Series, lookback: int, direction: int, hold: int,
                 delay: int = 1, fee: float = TAKER_FEE) -> pd.Series:
    """Per-bar net return of trading the last ``lookback``-bar move, averaged over ``hold`` bars.

    ``delay=1`` is honest: the position set at bar t earns bar t+1. ``delay=0`` is the classic
    off-by-one bug: the position earns the very bar that produced the signal.
    """
    logp = np.log(close)
    pos = (direction * np.sign(logp.diff(lookback))).rolling(hold).mean()
    net = pos.shift(delay) * logp.diff() - fee * pos.shift(delay).diff().abs()
    return net.fillna(0.0)


def rule_search(close: pd.Series, fee: float = TAKER_FEE) -> pd.DataFrame:
    """48 honest trials: trend and reversal, 6 look-backs, 4 holding periods."""
    return pd.DataFrame({f"{name} {k}, hold {h}": rule_returns(close, k, d, h, fee=fee)
                         for name, d in (("trend", 1), ("reversal", -1))
                         for k in (1, 2, 5, 10, 20, 50) for h in (1, 5, 20, 50)})


def judge(trials: pd.DataFrame) -> dict:
    """Pick the best trial and put it through the overfitting tests."""
    sr = trials.apply(stats.sharpe)
    best = sr.idxmax()
    return {"best": best, "sharpe": sr.max(), "luck": stats.expected_max_sharpe(sr),
            "psr": stats.psr(trials[best]), "dsr": stats.dsr(trials[best], sr),
            "pbo": stats.pbo(trials)}


def run_11x(trades: pd.DataFrame) -> dict:
    close = bar_close(trades)
    honest = rule_search(close)
    leaky = honest.assign(oracle=rule_returns(close, 1, 1, 1, delay=0))
    a, b = judge(honest), judge(leaky)
    gross = judge(rule_search(close, fee=0.0))
    return {f"honest_{k}": a[k] for k in ("sharpe", "psr", "dsr", "pbo")} \
        | {f"gross_{k}": gross[k] for k in ("sharpe", "psr", "dsr", "pbo")} \
        | {f"leaky_{k}": b[k] for k in ("sharpe", "psr", "dsr", "pbo")} \
        | {"oracle_wins": float(b["best"] == "oracle"),
           "oracle_fixed_sharpe": stats.sharpe(rule_returns(close, 1, 1, 1, delay=1))}


# ---------------------------------------------------------------- 14x · Sharpe inference (ch. 14)

SHARPE_RHOS = (0.0, 0.25, 0.5, 0.75)


def sharpe_inference_placebo(r: np.ndarray, rhos=SHARPE_RHOS, n_sims: int = 200,
                             seed: int = 0) -> pd.DataFrame:
    """False-alarm rate (PSR(0) > 0.95) on zero-skill AR(1) series built from real bar returns.

    Permuting and demeaning ``r`` keeps the exact crypto skewness and kurtosis while removing all
    skill (true SR = 0). Filtering with AR(1) coefficient ``rho`` tests whether naive i.i.d.
    Normal PSR, AFML-2018 i.i.d. PSR, and 2026 AR(1)+non-Normal PSR hold their nominal 5% level.
    """
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    r0 = np.asarray(r, dtype=float)
    r0 = r0 - r0.mean()
    n = len(r0)
    burn = min(100, max(n // 10, 10))
    rows = {}
    for rho in rhos:
        naive, iid, ar1 = [], [], []
        scale = np.sqrt(max(1.0 - rho**2, 1e-12))
        for _ in range(n_sims):
            e = rng.choice(r0, size=n + burn, replace=True)
            x = lfilter([scale], [1.0, -rho], e)[burn:] if rho != 0 else e[burn:]
            naive.append(stats.psr(x, normal=True) > 0.95)
            iid.append(stats.psr(x) > 0.95)
            ar1.append(stats.psr(x, autocorr=True) > 0.95)
        rows[rho] = {"false alarms naive normal": float(np.mean(naive)),
                     "false alarms iid PSR": float(np.mean(iid)),
                     "false alarms AR(1) PSR": float(np.mean(ar1))}
    return pd.DataFrame(rows).T.rename_axis("lag-1 autocorr ρ")


def run_14x(trades: pd.DataFrame) -> dict:
    close = bar_close(trades)
    r = np.log(close).diff().dropna().to_numpy()
    tab = sharpe_inference_placebo(r, rhos=(0.0, 0.5), n_sims=200)
    trials = rule_search(close, fee=0.0)
    sr = trials.apply(stats.sharpe)
    best = trials[sr.idxmax()]
    n_eff = stats.effective_trials(trials)
    psr_naive = stats.psr(best, normal=True)
    psr_iid = stats.psr(best)
    psr_ar1 = stats.psr(best, autocorr=True)
    pwr = stats.sharpe_power(best, sr_alt=0.05, alpha=0.05, autocorr=True)
    return {
        "fa_naive_00": tab.loc[0.0, "false alarms naive normal"],
        "fa_iid_00": tab.loc[0.0, "false alarms iid PSR"],
        "fa_ar1_00": tab.loc[0.0, "false alarms AR(1) PSR"],
        "fa_naive_50": tab.loc[0.5, "false alarms naive normal"],
        "fa_iid_50": tab.loc[0.5, "false alarms iid PSR"],
        "fa_ar1_50": tab.loc[0.5, "false alarms AR(1) PSR"],
        "best_sharpe": float(sr.max()),
        "best_rho1": stats.lag1_autocorr(best),
        "best_skew": float(sps.skew(best)),
        "best_kurt": float(sps.kurtosis(best, fisher=False)),
        "psr_naive": psr_naive,
        "psr_iid": psr_iid,
        "psr_ar1": psr_ar1,
        "psr_abs_diff": abs(psr_naive - psr_ar1),
        "min_trl_naive": min(stats.min_trl(best, normal=True), 1e7),
        "min_trl_ar1": min(stats.min_trl(best, autocorr=True), 1e7),
        "n_eff": n_eff,
        "dsr_raw": stats.dsr(best, sr),
        "dsr_ar1_neff": stats.dsr(best, sr, autocorr=True, n_eff=n_eff),
        "power_005": pwr,
        "ofdr_005": stats.bayesian_fdr(1.0 - psr_ar1, pwr, prior_true=0.05),
    }


# ---------------------------------------------------------------- 18x · entropy (ch. 18)

LEVELS = (1, 4, 16, 64, 256)


def predictability_by_level(trades: pd.DataFrame, w: int = 4) -> pd.DataFrame:
    """Bits per symbol explained by order, when the price is sampled every ``k`` trades.

    Every level uses the same number of symbols (that of the coarsest), taken evenly across the
    month in contiguous chunks, so small-sample bias is the same at each level.
    """
    price = trades["price"].to_numpy()
    msgs = {k: entropy.encode_signs(price[::k]) for k in LEVELS}
    n = min(map(len, msgs.values()))
    chunk = max(n // 20 // w * w, w)
    rows = {}
    for k, m in msgs.items():
        starts = np.linspace(0, len(m) - chunk, 20).astype(int)
        m = np.concatenate([m[s:s + chunk] for s in starts])
        flips = np.mean(m[1:] != m[:-1])
        rows[k] = {"predictability": entropy.predictability(m, w), "reversal share": flips,
                   "symbols": len(m)}
    return pd.DataFrame(rows).T.rename_axis("trades per sample")


def run_18x(trades: pd.DataFrame) -> dict:
    t = predictability_by_level(trades)
    return {f"pred_{k}": t.loc[k, "predictability"] for k in LEVELS} \
        | {f"flip_{k}": t.loc[k, "reversal share"] for k in LEVELS} \
        | {"rank_corr": sps.spearmanr(LEVELS, t["predictability"]).statistic}


# ---------------------------------------------------------------- 19x · order flow (ch. 19)

FLOW_LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def minute_flow(trades: pd.DataFrame) -> pd.DataFrame:
    """Signed and total dollars per minute, on a complete minute grid (silent minutes are 0)."""
    minute = trades.index.floor("1min")
    g = pd.DataFrame({"signed": trades["side"] * trades["dollar"], "total": trades["dollar"],
                      "n_signed": trades["side"].astype(float)}).groupby(minute).sum()
    return g.reindex(pd.date_range(g.index[0], g.index[-1], freq="1min"), fill_value=0.0)


def run_19x(trades: pd.DataFrame) -> dict:
    f = minute_flow(trades)
    h0 = roughness.mixed_hurst(f["signed"].cumsum(), FLOW_LAGS)
    h0_count = roughness.mixed_hurst(f["n_signed"].cumsum(), FLOW_LAGS)
    rng = np.random.default_rng(0)
    shuffled = [np.cumsum(rng.permutation(f["signed"])) for _ in range(20)]
    plain = roughness.hurst(f["signed"].cumsum(), FLOW_LAGS)
    plain_null = [roughness.hurst(x, FLOW_LAGS) for x in shuffled]
    vol5 = f["total"].resample("5min").sum()
    return {"H0": h0, "H0_count": h0_count,
            "plain": plain, "plain_shuffled": float(np.mean(plain_null)),
            "persistent": float(plain > max(plain_null)),  # 1 if H0 means anything this month
            "H0_shuffled": float(np.mean([roughness.mixed_hurst(x, FLOW_LAGS) for x in shuffled])),
            "H_volume_predicted": h0 - 0.5,
            "H_volume": roughness.hurst(np.log(vol5.where(vol5 > 0))),
            "H_volatility_predicted": 2 * h0 - 1.5,
            "H_volatility": roughness.hurst(log_realised_variance(trades))}


RUNS = {"03x": run_03x, "04x": run_04x, "05x": run_05x, "11x": run_11x, "14x": run_14x,
        "18x": run_18x, "19x": run_19x}


# ---------------------------------------------------------------- the frozen panel

def panel(exp: str) -> pd.DataFrame:
    """The frozen sweep for one experiment: one row per symbol-month."""
    return pd.read_csv(RESULTS / f"{exp}.csv")


def summarise(p: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Mean and 95% interval of each column, resampling whole calendar months."""
    rows = {c: stats.cluster_ci(p[c], p["month"]) for c in columns}
    out = pd.DataFrame(rows, index=["mean", "low", "high"]).T
    out["share > 0"] = [(p[c] > 0).mean() for c in columns]
    return out


# ---------------------------------------------------------------- one work item of the sweep

def main() -> None:
    """Run experiments on one symbol-month and write one JSON file per experiment."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--month", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", nargs="+", choices=sorted(RUNS), default=sorted(RUNS))
    a = ap.parse_args()
    trades = data.load_trades(a.symbol, a.month)
    a.out.mkdir(parents=True, exist_ok=True)
    for exp in a.only:
        row = {"symbol": a.symbol, "month": a.month, "trades": len(trades)} | RUNS[exp](trades)
        (a.out / f"{exp}.json").write_text(json.dumps(row, default=float))


if __name__ == "__main__":
    main()
