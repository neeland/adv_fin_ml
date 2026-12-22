"""Unit tests for the reference implementations, on synthetic data with known answers."""

import numpy as np
import pandas as pd
import pytest

from afml import bars, cv, data, experiments, filters, fracdiff, labeling, multiproduct, weights


def test_clean_gives_the_same_ticks_for_every_published_schema():
    named = pd.DataFrame({"agg_trade_id": [2, 1], "price": [0.0008008, 0.2], "quantity": [3, 1],
                          "first_trade_id": [5, 4], "last_trade_id": [6, 4],
                          "transact_time": [1693526403948, 1693526403000],
                          "is_buyer_maker": [False, True]})
    early = named.rename(columns={"transact_time": "timestamp"})
    headerless = pd.DataFrame({"f0": ["2", "1"], "f1": ["8.008E-4", "0.2"], "f2": ["3.0", "1.0"],
                               "f3": ["5", "4"], "f4": ["6", "4"],
                               "f5": ["1693526403948", "1693526403000"], "f6": ["false", "true"]})
    embedded_header = pd.concat(
        [pd.DataFrame([dict(zip(headerless.columns, data.RAW_COLUMNS, strict=True))]), headerless],
        ignore_index=True,
    )
    expected = data.clean(named)
    assert expected["side"].tolist() == [-1, 1] and expected["n_fills"].tolist() == [1, 2]
    for variant in (early, headerless, embedded_header):
        pd.testing.assert_frame_equal(data.clean(variant), expected)


def test_dollar_bars_conserve_flow(trades):
    b = bars.dollar_bars(trades, 50_000)
    assert b["dollar"].sum() == pytest.approx(trades["dollar"].sum())
    assert b["n_ticks"].sum() == len(trades)
    assert (b["high"] >= b[["open", "close"]].max(axis=1)).all()
    assert b.index.is_monotonic_increasing


def test_tick_bars_are_exact(trades):
    b = bars.tick_bars(trades, 100)
    assert (b["n_ticks"].iloc[:-1] == 100).all()


def test_tick_rule_carries_sign():
    assert list(bars.tick_rule([1, 2, 2, 1, 1, 3])) == [1, 1, 1, -1, -1, 1]


@pytest.mark.parametrize("kind", ["imbalance", "run"])
@pytest.mark.parametrize("weight", ["tick", "dollar"])
def test_information_bars_partition_ticks(trades, kind, weight):
    b = bars.information_bars(trades, kind=kind, weight=weight, expected_ticks=200)
    assert b["n_ticks"].sum() == len(trades)
    assert 10 < len(b) < len(trades) / 10


def test_silence_finds_a_gap_inside_a_bar():
    t = pd.date_range("2024", periods=1000, freq="1s", name="time")
    t = t[:550].append(t[550:] + pd.Timedelta("1D"))
    price = 100 + np.arange(1000) * 0.01
    trades = pd.DataFrame({"price": price, "qty": 1.0, "dollar": price, "side": 1},
                          index=t)
    b = bars.tick_bars(trades, 100)
    assert np.flatnonzero(bars.spans_silence(b)).tolist() == [5]  # the bar holding trades 500-599
    assert not (b["start"] - b.index.to_series().shift() > pd.Timedelta("1h")).any()  # the old rule


def test_skipping_a_gap_return_protects_volatility_events_and_labels():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024", periods=600, freq="1min")
    r = rng.normal(0, 0.001, 600)
    r[300] = 0.4
    close = pd.Series(100 * np.exp(np.cumsum(r)), idx)
    skip = pd.Series(np.arange(600) == 300, idx)
    assert labeling.ewm_vol(close).iloc[310] > 0.01
    vol = labeling.ewm_vol(close, skip=skip)
    assert 0.0005 < vol.iloc[300:].min() and vol.iloc[300:].max() < 0.002
    assert idx[300] in filters.cusum_filter(close, 0.1)
    assert len(filters.cusum_filter(close, 0.1, skip=skip)) == 0
    t1 = labeling.vertical_barrier(idx[[290, 295, 300]], close, n_bars=6)
    assert labeling.crosses(t1, skip).tolist() == [False, True, False]


def test_features_forget_a_skipped_gap():
    from afml import features

    rng = np.random.default_rng(1)
    t = pd.date_range("2024", periods=3000, freq="1s", name="time")
    r = rng.normal(0, 1e-4, 3000)
    calm = 100 * np.exp(np.cumsum(r))
    jump = calm * np.where(np.arange(3000) >= 1555, 1.4, 1.0)

    def make(price):
        return bars.tick_bars(pd.DataFrame({"price": price, "qty": 1.0, "dollar": price,
                                            "side": 1}, index=t), 10)

    skip = pd.Series(np.arange(300) == 155, make(jump).index)
    cols = ["ret_1", "ret_5", "ret_20", "ret_50", "vol_20", "vol_50"]
    raw = features.bar_features(make(jump))[cols].iloc[156:200]
    cleaned = features.bar_features(make(jump), skip=skip)[cols].iloc[156:200]
    truth = features.bar_features(make(calm), skip=skip)[cols].iloc[156:200]
    assert raw["ret_50"].min() > 0.3
    np.testing.assert_allclose(cleaned, truth, atol=1e-12)


def test_cusum_never_fires_before_its_threshold_is_known():
    idx = pd.date_range("2024", periods=20, freq="1min")
    close = pd.Series(np.r_[[100.0] * 5, [120.0] * 15], idx)
    h = pd.Series(np.r_[[np.nan] * 10, [0.01] * 10], idx)
    assert len(filters.cusum_filter(close, h, return_side=True)) <= 1
    assert not (filters.cusum_filter(close, h) < idx[10]).any()


def test_cusum_fires_on_a_jump():
    idx = pd.date_range("2024", periods=100, freq="1min")
    close = pd.Series(100.0, index=idx)
    close.iloc[50:] = 110.0
    assert list(filters.cusum_filter(close, 0.05)) == [idx[50]]


def test_triple_barrier_hits_the_right_barrier():
    idx = pd.date_range("2024", periods=10, freq="1min")
    close = pd.Series([100, 101, 102, 103, 99, 98, 97, 96, 95, 94.0], index=idx)
    ev = idx[[0, 3]]
    t1 = labeling.vertical_barrier(ev, close, n_bars=5)
    tgt = pd.Series(0.025, index=idx)
    out = labeling.triple_barrier(close, ev, tgt, t1)
    assert out.loc[idx[0], "barrier"] == "pt" and out.loc[idx[0], "t1"] == idx[3]
    assert out.loc[idx[3], "barrier"] == "sl" and out.loc[idx[3], "label"] == -1
    meta = labeling.triple_barrier(close, ev, tgt, t1, side=pd.Series(-1, index=ev))
    assert list(meta["label"]) == [0, 1]


def test_drop_rare_labels_goes_one_class_at_a_time_and_keeps_two():
    counts = {1: 600, -1: 305, 0: 49, 2: 46}  # without class 2, class 0 is 49/954 = 5.1%
    df = pd.DataFrame({"label": np.repeat(list(counts), list(counts.values()))})
    assert set(labeling.drop_rare_labels(df, 0.05)["label"]) == {1, -1, 0}
    two = pd.DataFrame({"label": [1] * 97 + [0] * 3})
    assert len(labeling.drop_rare_labels(two, 0.05)) == 100


def test_vertical_barrier_drops_unknowable_events(close):
    t1 = labeling.vertical_barrier(close.index[-3:], close, n_bars=10)
    assert t1.isna().all()


def test_uniqueness_of_disjoint_and_identical_labels(close):
    idx = close.index
    disjoint = pd.Series([idx[9], idx[19]], index=[idx[0], idx[10]])
    assert weights.average_uniqueness(idx, disjoint).tolist() == [1.0, 1.0]
    same = pd.Series([idx[9], idx[9]], index=[idx[0], idx[0]])
    assert weights.average_uniqueness(idx, same).tolist() == [0.5, 0.5]


def test_sequential_bootstrap_beats_standard(close):
    rng = np.random.default_rng(0)
    idx = close.index
    starts = np.sort(rng.choice(len(idx) - 50, 60, replace=False))
    t1 = pd.Series(idx[starts + rng.integers(5, 50, 60)], index=idx[starts])
    ind = weights.indicator_matrix(idx, t1)
    seq = np.mean([weights.mean_uniqueness_of_sample(
        ind, weights.sequential_bootstrap(ind, rng=rng)) for _ in range(20)])
    std = np.mean([weights.mean_uniqueness_of_sample(ind, rng.integers(0, 60, 60))
                   for _ in range(20)])
    assert seq > std


def test_ffd_weights_match_binomial_series():
    w = fracdiff.ffd_weights(0.5, threshold=1e-3)[::-1]
    assert w[:3] == pytest.approx([1, -0.5, -0.125])
    assert fracdiff.ffd_weights(1.0, 1e-5)[::-1].tolist() == [1.0, -1.0]


def test_ffd_with_d1_is_first_difference(close):
    pd.testing.assert_series_equal(fracdiff.frac_diff_ffd(close, 1.0, 1e-5),
                                   close.diff().dropna(), check_freq=False)


def test_purged_kfold_never_trains_on_overlapping_labels(close):
    idx = close.index
    t1 = pd.Series(idx[np.arange(0, 2900, 10) + 30], index=idx[np.arange(0, 2900, 10)])
    for train, test in cv.PurgedKFold(5, t1, embargo_pct=0.01).split(t1):
        lo, hi = t1.index[test].min(), t1.iloc[test].max()
        tr = t1.iloc[train]
        assert not ((tr.index <= hi) & (tr.to_numpy() >= lo)).any()
        assert len(set(train) & set(test)) == 0


def test_bars_never_split_a_millisecond(trades):
    t = trades.index.to_numpy().copy()
    t[1::3] = t[0::3][: len(t[1::3])]  # every third pair shares a timestamp
    tied = trades.set_axis(pd.DatetimeIndex(t, name="time"))
    for b in (bars.tick_bars(tied, 7), bars.dollar_bars(tied, 30_000),
              bars.information_bars(tied, "run", expected_ticks=50)):
        assert b.index.is_unique
        assert b["n_ticks"].sum() == len(tied)


def test_check_reports_match_mismatch_and_skip(trades, capsys):
    from afml.lab import check

    def todo(*a):
        raise NotImplementedError

    def wrong(t, n):
        return bars.tick_bars(t, n + 1)

    check(bars.tick_bars, bars.tick_bars, trades, 100)
    check(wrong, bars.tick_bars, trades, 100)
    check(todo, bars.tick_bars, trades, 100)
    out = capsys.readouterr().out
    assert "✅" in out and "❌" in out and "⏭️" in out


def test_purged_kfold_embargo_starts_after_the_purge():
    # 20-bar labels: the purge already drops the 20 rows after each test fold, so a 3%
    # embargo (30 rows) must drop 30 *more* (AFML Snippet 7.3), not overlap the purge.
    idx = pd.date_range("2024-01-01", periods=1000, freq="1min")
    t1 = pd.Series(idx[np.minimum(np.arange(1000) + 20, 999)], index=idx)
    gap = {}
    for emb in (0.0, 0.03):
        train, test = list(cv.PurgedKFold(5, t1, embargo_pct=emb).split(t1))[1]
        gap[emb] = train[train > test[-1]].min() - test[-1]
    assert gap[0.03] - gap[0.0] == 30


def test_purged_kfold_rejects_misaligned_inputs(close):
    t1 = pd.Series(close.index[10:], index=close.index[:-10])
    with pytest.raises(ValueError, match="rows"):
        next(cv.PurgedKFold(5, t1).split(np.zeros(len(t1) - 1)))
    with pytest.raises(ValueError, match="sorted"):
        next(cv.PurgedKFold(5, t1.iloc[::-1]).split(t1))


def test_missing_data_says_what_to_do(tmp_path, monkeypatch):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise OSError("proxy said no")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    monkeypatch.setattr(data, "binance_download", offline)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="AFML_DATA"):
        data.raw_path("DOGEUSDT", "2022-10")


@pytest.mark.parametrize("header", [True, False])
def test_binance_download_verifies_and_matches_the_published_schema(tmp_path, header):
    import hashlib
    import io
    import zipfile

    rows = "1,0.0612,100.0,10,12,1664582400000,true\n2,0.0613,5.0,13,13,1664582400001,false\n"
    csv = ("agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,"
           "is_buyer_maker\n" if header else "") + rows
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("DOGEUSDT-aggTrades-2022-10.csv", csv)
    blob = buf.getvalue()
    files = {".zip": blob, ".CHECKSUM": f"{hashlib.sha256(blob).hexdigest()}  x.zip".encode()}

    def fetch(url):
        return files[".CHECKSUM" if url.endswith(".CHECKSUM") else ".zip"]

    out = data.binance_download("DOGEUSDT", "2022-10", tmp_path / "m.parquet", fetch)
    ticks = data.clean(pd.read_parquet(out))
    assert ticks["side"].tolist() == [-1, 1] and ticks["n_fills"].tolist() == [3, 1]
    files[".CHECKSUM"] = b"0" * 64
    with pytest.raises(ValueError, match="checksum"):
        data.binance_download("DOGEUSDT", "2022-10", tmp_path / "n.parquet", fetch)


def test_band_crossings_count_each_visit_once():
    idx = pd.date_range("2024", periods=60, freq="1min")
    wiggle = np.where(np.arange(60) % 2, 100.1, 99.9)
    wiggle[40:43] = [105.0, 112.0, 125.0]  # one visit outside the band that lasts three bars
    close = pd.Series(wiggle, idx)
    assert filters.outside_band(close, 20, 2).sum() == 3
    assert filters.band_crossings(close, 20, 2).tolist() == [idx[40]]
    # a bar outside as soon as its band exists has no earlier band to compare with
    first = pd.Series(np.r_[np.where(np.arange(19) % 2, 100.1, 99.9), 120.0, 100.0], idx[:21])
    assert filters.outside_band(first, 20, 2).tolist()[19] and len(
        filters.band_crossings(first, 20, 2)) == 0


def test_event_rate_measures():
    idx = pd.date_range("2024", periods=100, freq="1min")
    assert filters.share_following(idx[[0, 1, 5, 6, 7, 20]], idx) == pytest.approx(3 / 6)
    assert filters.share_following(idx[::5], idx) == 0
    assert filters.block_cv(idx[::5], idx, 20) == pytest.approx(0, abs=1e-12)
    lumpy = idx[:50]  # rate 1 in half the blocks, 0 in the others
    assert filters.block_cv(lumpy, idx, 20) == pytest.approx(np.std([1, 0] * 10, ddof=1) / 0.5)


def test_triple_barrier_without_expiry_and_zero_at_expiry():
    idx = pd.date_range("2024", periods=8, freq="1min")
    close = pd.Series([100, 100.5, 101, 101.5, 104, 104, 104.5, 104.2], index=idx)
    ev, tgt = idx[[0, 4]], pd.Series(0.03, index=idx)
    t1 = labeling.vertical_barrier(ev, close, n_bars=3)
    assert labeling.triple_barrier(close, ev, tgt, t1)["label"].tolist() == [1, 1]
    zero = labeling.triple_barrier(close, ev, tgt, t1, zero_at_expiry=True)
    assert zero["barrier"].tolist() == ["t1", "t1"] and zero["label"].tolist() == [0, 0]
    wait = labeling.triple_barrier(close, ev, tgt, None)
    assert wait["barrier"].tolist() == ["pt", "open"]
    assert wait["t1"].iloc[0] == idx[4] and wait[["t1", "ret", "label"]].iloc[1].isna().all()


def test_barrier_settings_covers_all_eight(close):
    ev = close.index[200:2900:50]
    tgt = labeling.ewm_vol(close) * np.sqrt(20)
    t1 = labeling.vertical_barrier(ev, close, n_bars=20)
    out = labeling.barrier_settings(close, ev, tgt, t1)
    assert out.index.tolist() == ["[1,1,1]", "[1,1,0]", "[1,0,1]", "[1,0,0]",
                                  "[0,1,1]", "[0,1,0]", "[0,0,1]", "[0,0,0]"]
    assert np.allclose(out[["pt", "sl", "t1", "open"]].sum(axis=1), 1)
    assert out.loc["[0,0,0]", "open"] == 1 and out.loc["[0,0,1]", "t1"] == 1
    assert out.loc["[0,0,1]", "median bars held"] == 20
    assert (out.loc[["[1,0,0]", "[1,0,1]"], "sl"] == 0).all()
    fixed = labeling.triple_barrier(close, ev, tgt, t1, pt_sl=(0, 0))
    after = close.reindex(t1.to_numpy()).to_numpy() / close.reindex(ev).to_numpy() - 1
    assert (fixed["label"].to_numpy() == np.sign(after)).all()


def test_pca_weights_put_the_risk_where_asked():
    a = np.random.default_rng(0).normal(size=(4, 4))
    cov, risk = a @ a.T, [0.4, 0.3, 0.2, 0.1]
    w = multiproduct.pca_weights(cov, risk, target=0.2)
    assert w @ cov @ w == pytest.approx(0.04)
    assert multiproduct.risk_split(w, cov) == pytest.approx(0.04 * np.array(risk))
    # by default: the least volatile direction, here the second asset alone
    assert np.abs(multiproduct.pca_weights(np.diag([4.0, 1.0]))) == pytest.approx([0, 1])
    with pytest.raises(ValueError, match="summing to 1"):
        multiproduct.pca_weights(cov, [1, 1, 0, 0])


def test_roll_adjust_removes_only_the_jump_between_contracts():
    idx = pd.date_range("2024", periods=4)
    open_ = pd.Series([10.0, 10.0, 20.0, 22.0], idx)
    close = pd.Series([10.0, 11.0, 22.0, 11.0], idx)
    out = multiproduct.roll_adjust(close, open_, pd.Series(["a", "a", "b", "b"], idx))
    assert out["adjusted"].tolist() == [10.0, 11.0, 13.0, 2.0]  # the 11 → 20 step is not a profit
    assert out["one_dollar"].tolist() == pytest.approx([1, 1.1, 1.1 * (1 + 2 / 11),
                                                        1.1 * (1 + 2 / 11) * 0.5])


def test_labelling_arms_drop_labels_that_cross_missing_data(trades):
    cut = len(trades) * 3 // 4  # late enough for the slow features to exist before the gap
    t = trades.index[:cut].append(trades.index[cut:] + pd.Timedelta("1D"))
    price = trades["price"] * np.where(np.arange(len(trades)) < cut, 1, 1.5)
    broken = trades.assign(price=price, dollar=price * trades["qty"]).set_axis(t)
    whole, holed = (experiments.labelling_arms(x, n_bars=4000) for x in (trades, broken))
    for name, d in holed.items():
        assert d["ret"].abs().max() < 0.1, name  # the 50% jump is in no label
        assert whole[name].attrs["gap_labels"] == 0
    assert holed["time bars, next bar"].attrs["gap_labels"] == 1
    assert holed["dollar bars, triple barrier"].attrs["gap_labels"] > 1


def test_spliced_close_changes_only_the_return_across_the_gap():
    idx = pd.date_range("2024", periods=5, freq="1min")
    b = pd.DataFrame({"close": [100.0, 110.0, 220.0, 198.0, 198.0],
                      "silence": pd.to_timedelta(["0s", "5s", "1D", "3s", "2s"])}, index=idx)
    out = bars.spliced_close(b)
    assert out.tolist() == pytest.approx([100, 110, 110, 99, 99])  # no doubling, -10% stays
    whole = b.assign(silence=pd.Timedelta(0))
    assert bars.spliced_close(whole).tolist() == pytest.approx(b["close"].tolist())


def test_score_arm_charges_flat_bets_but_does_not_grade_them():
    idx = pd.date_range("2024", periods=600, freq="1h")
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    d = pd.DataFrame({"x": x, "y": rng.normal(size=600), "z": rng.normal(size=600),
                      "t1": idx, "ret": 0.01 * np.sign(x), "label": np.sign(x).astype(int)}, idx)
    flat = d.copy()
    flat.loc[idx[::3], ["ret", "label"]] = 0
    full, some = experiments.score_arm(d, n_trees=20), experiments.score_arm(flat, n_trees=20)
    assert full["n"] == some["n"] == 600
    assert full["accuracy"] > 0.95 and some["accuracy"] > 0.95  # flat rows are not mistakes
    assert some["gross_bps"] == pytest.approx(100 * 2 / 3, rel=0.05)  # but they dilute the return
    assert some["net_bps"] == pytest.approx(some["gross_bps"] - 10)
