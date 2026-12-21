"""Each test asks a question whose answer is known. Both fail until you fix the bug."""

import numpy as np
import pandas as pd
import pytest
from embargo_bug import split
from pbo_bug import pbo


@pytest.mark.parametrize("n_strategies", [2, 10])
def test_pbo_is_one_half_on_noise(n_strategies):
    rng = np.random.default_rng(0)
    runs = [pbo(pd.DataFrame(rng.normal(size=(240, n_strategies))), n_blocks=6)
            for _ in range(300)]
    assert np.mean(runs) == pytest.approx(0.5, abs=0.05), "noise has no skill to overfit"


@pytest.mark.parametrize("embargo_pct, gap", [(0.0, 20), (0.01, 30), (0.03, 50)])
def test_embargo_starts_where_the_purge_ends(embargo_pct, gap):
    n, horizon = 1_000, 20
    t1 = pd.Series(np.minimum(np.arange(n) + horizon, n - 1), index=np.arange(n))
    train, test = next(s for i, s in enumerate(split(t1, 5, embargo_pct)) if i == 1)
    first_after = train[train > test[-1]][0]
    # bars between the last test bar and the first training label after it
    assert first_after - test[-1] - 1 == gap
