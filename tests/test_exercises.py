"""Keep the bug hunts honest: each hunt's test must fail on the buggy copy and pass on the
reference implementation in src/afml, so a learner can never 'fix' a hunt into a wrong answer."""

import sys
from pathlib import Path

import pytest

from afml import cv, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises" / "bug_hunts"))
import test_bug_hunts as hunts  # noqa: E402


def reference_split(t1, n_splits=5, embargo_pct=0.0):
    return cv.PurgedKFold(n_splits, t1, embargo_pct).split(t1.to_frame())


def test_pbo_hunt_fails_on_the_bug_and_passes_on_the_reference(monkeypatch):
    with pytest.raises(AssertionError):
        hunts.test_pbo_is_one_half_on_noise(2)
    monkeypatch.setattr(hunts, "pbo", stats.pbo)
    hunts.test_pbo_is_one_half_on_noise(2)


def test_embargo_hunt_fails_on_the_bug_and_passes_on_the_reference(monkeypatch):
    with pytest.raises(AssertionError):
        hunts.test_embargo_starts_where_the_purge_ends(0.03, 50)
    monkeypatch.setattr(hunts, "split", reference_split)
    for pct, gap in [(0.0, 20), (0.01, 30), (0.03, 50)]:
        hunts.test_embargo_starts_where_the_purge_ends(pct, gap)
