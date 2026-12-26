"""Unit tests for probability distribution samplers and Excel LOOKUP replication."""

import numpy as np
import pytest

from dhw_event_gen.data_loader import load_reference_data
from dhw_event_gen.distributions import (
    excel_lookup_values,
    sample_box_muller_lognormal,
    sample_box_muller_normal,
    sample_shifted_exponential,
)
from dhw_event_gen.models import WATER_END_USES


def test_excel_lookup_values_handles_duplicates_and_bounds() -> None:
    """Verify excel_lookup_values matches Excel LOOKUP on zero-probability plateau bins."""
    cum_probs = np.array([0.0, 0.5, 0.5, 0.8, 1.0], dtype=np.float64)
    values = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    queries = np.array([0.0, 0.25, 0.5, 0.79, 0.8, 0.999], dtype=np.float64)

    result = excel_lookup_values(queries, cum_probs, values)
    # At u=0.5, index 2 (val=30) is the last index with cum_probs <= 0.5
    np.testing.assert_array_equal(result, np.array([10, 10, 30, 30, 40, 40], dtype=np.int64))


def test_box_muller_normal_moments_and_clamping() -> None:
    """Verify Box-Muller normal sampler respects clamping bounds and target moments."""
    rng = np.random.default_rng(12345)
    samples = sample_box_muller_normal(rng, 100_000, mean=2.25, std=0.68, min_val=0.1, max_val=4.4)
    assert float(np.min(samples)) >= 0.1
    assert float(np.max(samples)) <= 4.4
    assert float(np.mean(samples)) == pytest.approx(2.25, rel=0.01)
    assert float(np.std(samples, ddof=1)) == pytest.approx(0.68, rel=0.02)


def test_box_muller_lognormal_moments() -> None:
    """Verify Box-Muller lognormal sampler matches target arithmetic mean and std dev."""
    rng = np.random.default_rng(67890)
    samples = sample_box_muller_lognormal(rng, 100_000, mean=7.81, std=3.52)
    assert float(np.min(samples)) > 0.0
    assert float(np.mean(samples)) == pytest.approx(7.81, rel=0.01)
    assert float(np.std(samples, ddof=1)) == pytest.approx(3.52, rel=0.02)


def test_shifted_exponential_sink_duration() -> None:
    """Verify shifted exponential sampler matches sink duration moments."""
    rng = np.random.default_rng(42)
    samples = sample_shifted_exponential(rng, 200_000, mean=0.619, shift=0.05)
    assert float(np.min(samples)) >= 0.0
    assert float(np.mean(samples)) == pytest.approx(0.619, rel=0.02)
    assert float(np.std(samples, ddof=1)) == pytest.approx(0.672234, rel=0.02)


def test_dartboard_cdf_monotonic_and_vacation_plateaus() -> None:
    """Verify 8,761-row dartboard CDFs are non-decreasing and flat during vacation days."""
    ref_data = load_reference_data()
    assert len(ref_data.dartboard_hours) == 8761
    for eu in WATER_END_USES:
        cdf = ref_data.dartboard_cdfs[eu]
        assert len(cdf) == 8761
        assert cdf[0] == 0.0
        assert cdf[-1] == pytest.approx(1.0, abs=1e-4)
        diffs = np.diff(cdf)
        assert float(np.min(diffs)) >= -1e-15
        # Row 3483 (index 3481) is inside the May 26-28 vacation window where F=0
        assert diffs[3480] == pytest.approx(0.0, abs=1e-15)
