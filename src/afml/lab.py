"""Notebook helpers: check your implementation against the reference one."""

from __future__ import annotations

import numpy as np
import pandas as pd


def setup() -> None:
    """Plot defaults and pandas display settings shared by every notebook."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.figsize": (10, 3.5), "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    pd.set_option("display.width", 140)
    pd.set_option("display.precision", 4)


def check(yours, reference, *args, rtol: float = 1e-6, **kwargs) -> None:
    """Run both functions on the same inputs and compare the results.

    Prints ✅ if they match, ❌ with the first difference if not, and ⏭️ if your
    function still raises ``NotImplementedError`` (so notebooks run end to end
    before you have done the exercise).
    """
    try:
        mine = yours(*args, **kwargs)
    except NotImplementedError:
        print(f"⏭️  {yours.__name__}: not implemented yet")
        return
    ref = reference(*args, **kwargs)
    try:
        _assert_close(mine, ref, rtol)
    except AssertionError as e:
        print(f"❌ {yours.__name__} differs from {reference.__module__}.{reference.__name__}:\n{e}")
        return
    print(f"✅ {yours.__name__} matches {reference.__module__}.{reference.__name__}")


def _assert_close(a, b, rtol):
    if isinstance(b, pd.DataFrame):
        pd.testing.assert_frame_equal(pd.DataFrame(a), b, rtol=rtol, check_dtype=False,
                                      check_names=False, check_freq=False)
    elif isinstance(b, pd.Series):
        pd.testing.assert_series_equal(pd.Series(a), b, rtol=rtol, check_dtype=False,
                                       check_names=False, check_freq=False)
    elif isinstance(b, pd.Index):
        pd.testing.assert_index_equal(pd.Index(a), b, check_names=False, exact=False)
    else:
        np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                                   rtol=rtol)


def compare_prediction(guess, actual: float, unit: str = "") -> None:
    """Show your prediction next to the result. ``None`` means you have not made one yet."""
    if guess is None:
        print("⏭️  no prediction yet: set it above, before you look at the result")
        return
    print(f"you said {guess:g}{unit}, the data says {actual:.3g}{unit} "
          f"(off by {abs(guess - actual):.3g}{unit})")
