"""Integration and unit tests for the DHW event schedule generator."""

import numpy as np
import pytest

from dhw_event_gen.data_loader import load_reference_data
from dhw_event_gen.generator import (
    compute_clusters_per_year,
    compute_desired_daily_volume,
    generate_event_schedule,
)
from dhw_event_gen.models import EndUse, GeneratorConfig


def test_3br_cluster_counts_and_volumes_match_spreadsheet() -> None:
    """Verify 3-bedroom target volumes and cluster counts match '* Start Times!K3, K5'."""
    ref_data = load_reference_data()

    expected = {
        EndUse.SHOWER: (28.01, 468),
        EndUse.SINK: (25.00001, 6885),
        EndUse.CW: (4.69, 402),
        EndUse.DW: (4.51, 176),
        EndUse.BATH: (7.0001, 101),
    }
    for eu, (exp_vol, exp_clusters) in expected.items():
        params = ref_data.end_uses[eu]
        assert compute_desired_daily_volume(params, 3) == pytest.approx(exp_vol, rel=1e-12)
        assert compute_clusters_per_year(params, 3) == exp_clusters


@pytest.mark.parametrize("bedrooms", [1, 3, 5])
def test_generate_event_schedule_passes_all_statistical_checks(bedrooms: int) -> None:
    """Verify generated schedules satisfy all 43 statistical checks across bedroom counts."""
    config = GeneratorConfig(
        bedrooms=bedrooms,
        climate_location="Denver Intl AP, CO",
        timestep_sec=6,
        relaxation_factor=1.0,
        seed=100 + bedrooms,
    )
    result = generate_event_schedule(config=config)

    assert result.check_report.passed is True
    assert result.check_report.error_count == 0
    assert len(result.check_report.metrics) == 43
    assert all(m.passed for m in result.check_report.metrics)

    df = result.events_df
    assert len(df) > 5000
    # Start times must be sorted ascending
    assert df["start_time_excel"].is_monotonic_increasing
    # Durations must be positive multiples of timestep_sec
    assert int((df["duration_sec"] % config.timestep_sec).sum()) == 0
    assert int(df["duration_sec"].min()) >= config.timestep_sec
    # Cold flow rate must equal Total - Hot
    np.testing.assert_allclose(
        df["flow_rate_total_gpm"] - df["flow_rate_hot_gpm"],
        df["flow_rate_cold_gpm"],
        atol=1e-6,
    )


def test_deterministic_reproducibility_with_seed() -> None:
    """Verify identical RNG seeds produce bit-for-bit identical schedules."""
    cfg = GeneratorConfig(bedrooms=3, seed=2026)
    res1 = generate_event_schedule(cfg)
    res2 = generate_event_schedule(cfg)

    assert res1.check_report.iterations == res2.check_report.iterations
    assert res1.avg_daily_draw_total_gal == res2.avg_daily_draw_total_gal
    assert res1.avg_daily_draw_hot_gal == res2.avg_daily_draw_hot_gal
    assert res1.events_df.equals(res2.events_df)


def test_config_validation_errors() -> None:
    """Verify invalid GeneratorConfig parameters raise ValueError."""
    with pytest.raises(ValueError, match="bedrooms must be between 1 and 6"):
        GeneratorConfig(bedrooms=0)
    with pytest.raises(ValueError, match="timestep_sec must be positive"):
        GeneratorConfig(timestep_sec=0)
    with pytest.raises(ValueError, match="relaxation_factor must be positive"):
        GeneratorConfig(relaxation_factor=-0.5)
    with pytest.raises(ValueError, match="tank_temp_f .* must exceed mixed_temp_f"):
        GeneratorConfig(tank_temp_f=105.0, mixed_temp_f=110.0)
