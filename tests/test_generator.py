"""Integration and unit tests for the DHW event schedule generator."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from dhw_event_gen.data_loader import DEFAULT_DATA_DIR, load_reference_data
from dhw_event_gen.generator import (
    _sample_fixtures,
    compute_clusters_per_year,
    compute_desired_daily_volume,
    generate_event_schedule,
    generate_fleet,
)
from dhw_event_gen.models import (
    EndUse,
    FixtureSpec,
    GeneratorConfig,
    extract_appliance_start_times,
    resample_schedule_to_timeseries,
)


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


def test_no_numpy2_string_truncation_in_end_use_and_fixtures() -> None:
    """Regression test: end_use and single-fixture names must never truncate to 1 char."""
    ref_data = load_reference_data()
    result = generate_event_schedule(GeneratorConfig(bedrooms=3, seed=42), ref_data=ref_data)
    df = result.events_df

    assert set(df["end_use"].unique()) == {"shower", "sink", "cw", "dw", "bath"}

    fixtures = set(df["fixture"].unique())
    expected_cw_fixture = ref_data.end_uses[EndUse.CW].fixtures[0].name
    expected_dw_fixture = ref_data.end_uses[EndUse.DW].fixtures[0].name
    assert expected_cw_fixture in fixtures
    assert expected_dw_fixture in fixtures
    assert "C" not in fixtures
    assert "D" not in fixtures
    assert "Kitchen Sink" in fixtures
    assert "Shower 1" in fixtures

    # Also verify _sample_fixtures directly with longer single-fixture names
    rng = np.random.default_rng(7)
    cw_long = replace(
        ref_data.end_uses[EndUse.CW],
        fixtures=(FixtureSpec(name="Clothes Washer", probability=1.0),),
    )
    dw_long = replace(
        ref_data.end_uses[EndUse.DW],
        fixtures=(FixtureSpec(name="Dishwasher", probability=1.0),),
    )
    assert set(_sample_fixtures(rng, cw_long, 10).tolist()) == {"Clothes Washer"}
    assert set(_sample_fixtures(rng, dw_long, 10).tolist()) == {"Dishwasher"}


def test_load_reference_data_supports_package_and_custom_dir() -> None:
    """Verify load_reference_data works both via package resources and explicit data_dir."""
    pkg_data = load_reference_data()
    dir_data = load_reference_data(data_dir=DEFAULT_DATA_DIR)
    assert len(pkg_data.weather_sites) == len(dir_data.weather_sites) == 1011
    assert set(pkg_data.end_uses.keys()) == set(dir_data.end_uses.keys())


def test_deterministic_reproducibility_with_seed() -> None:
    """Verify identical RNG seeds produce bit-for-bit identical schedules."""
    cfg = GeneratorConfig(bedrooms=3, seed=2026)
    res1 = generate_event_schedule(cfg)
    res2 = generate_event_schedule(cfg)

    assert res1.check_report.iterations == res2.check_report.iterations
    assert res1.avg_daily_draw_total_gal == res2.avg_daily_draw_total_gal
    assert res1.avg_daily_draw_hot_gal == res2.avg_daily_draw_hot_gal
    assert res1.events_df.equals(res2.events_df)


def test_derived_dryer_events_follow_each_unique_cw_load() -> None:
    """Verify 1 dryer event per unique CW load (not per rinse draw), with exact delay/duration."""
    cfg = GeneratorConfig(
        bedrooms=3,
        seed=123,
        include_dryer=True,
        dryer_delay_min=10.0,
        dryer_duration_min=45.0,
    )
    result = generate_event_schedule(cfg)
    df = result.events_df

    assert set(df["end_use"].unique()) == {"shower", "sink", "cw", "dw", "bath", "dryer"}

    cw_df = df[df["end_use"] == "cw"]
    dryer_df = df[df["end_use"] == "dryer"]

    unique_cw_loads = cw_df["load_id"].nunique()
    # Multi-draw CW cycles exist, so total CW draws > unique CW loads
    assert len(cw_df) > unique_cw_loads
    # Strictly 1 dryer event per unique CW load
    assert len(dryer_df) == unique_cw_loads

    # Dryer events have zero water flow and exact configured duration
    assert float(dryer_df["flow_rate_total_gpm"].max()) == 0.0
    assert float(dryer_df["flow_rate_hot_gpm"].max()) == 0.0
    assert float(dryer_df["flow_rate_cold_gpm"].max()) == 0.0
    assert set(dryer_df["duration_sec"].unique()) == {2700}
    assert set(dryer_df["fixture"].unique()) == {"Clothes Dryer"}

    # Every dryer start time equals (last draw end of its CW load) + 10 minutes
    cw_end_by_load = (
        pd.DataFrame(
            {
                "load_id": cw_df["load_id"],
                "end_time": cw_df["start_time"] + pd.to_timedelta(cw_df["duration_sec"], unit="s"),
            }
        )
        .groupby("load_id")["end_time"]
        .max()
    )
    for row in dryer_df.itertuples():
        cw_load_id = str(row.load_id).replace("dryer-", "cw-", 1)
        expected_start = cw_end_by_load[cw_load_id] + pd.Timedelta(minutes=10)
        assert row.start_time == expected_start

    # appliance_start_times collapses multi-draw CW & DW cycles into 1 row per load
    appliances = result.appliance_start_times()
    assert list(appliances.columns) == [
        "load_id",
        "device",
        "start_time",
        "end_time",
        "duration_sec",
        "hot_volume_gal",
    ]
    assert appliances.equals(extract_appliance_start_times(result))
    assert int((appliances["device"] == "cw").sum()) == unique_cw_loads
    assert int((appliances["device"] == "dryer").sum()) == unique_cw_loads
    assert float(appliances.loc[appliances["device"] == "dryer", "hot_volume_gal"].max()) == 0.0
    assert float(appliances.loc[appliances["device"] == "cw", "hot_volume_gal"].min()) > 0.0


def test_window_slicing_and_device_filtering() -> None:
    """Verify start_day/num_days slicing and include_end_uses filtering preserve validity."""
    cfg = GeneratorConfig(
        bedrooms=3,
        seed=99,
        start_day=180,
        num_days=7,
        include_end_uses=(EndUse.CW, EndUse.DW, EndUse.DRYER),
    )
    result = generate_event_schedule(cfg)

    assert result.check_report.passed is True
    assert len(result.check_report.metrics) == 43
    df = result.events_df
    assert set(df["end_use"].unique()).issubset({"cw", "dw", "dryer"})
    assert "dryer" in set(df["end_use"].unique())

    win_start = pd.Timestamp("2007-01-01") + pd.Timedelta(days=179)
    win_end = win_start + pd.Timedelta(days=7)
    assert df["start_time"].min() >= win_start
    assert df["start_time"].max() < win_end


def test_five_minute_resampling_conserves_volume() -> None:
    """Verify 5-minute resampled timeseries conserves hot and total water volume (<0.5% error)."""
    # Full annual check
    annual_res = generate_event_schedule(GeneratorConfig(bedrooms=3, seed=55, include_dryer=True))
    ts_annual = annual_res.to_timeseries(timestep_sec=300)
    assert ts_annual.equals(resample_schedule_to_timeseries(annual_res, timestep_sec=300))
    assert list(ts_annual.columns) == [
        "timestamp",
        "flow_rate_total_gpm",
        "flow_rate_hot_gpm",
        "flow_rate_cold_gpm",
        "hot_volume_gal",
        "total_volume_gal",
        "mains_temp_f",
    ]
    assert len(ts_annual) == 365 * 288

    raw_df = annual_res.events_df
    raw_hot_vol = float(((raw_df["duration_sec"] / 60.0) * raw_df["flow_rate_hot_gpm"]).sum())
    raw_tot_vol = float(((raw_df["duration_sec"] / 60.0) * raw_df["flow_rate_total_gpm"]).sum())
    ts_hot_vol = float(ts_annual["hot_volume_gal"].sum())
    ts_tot_vol = float(ts_annual["total_volume_gal"].sum())

    assert abs(ts_hot_vol - raw_hot_vol) / raw_hot_vol < 0.005
    assert abs(ts_tot_vol - raw_tot_vol) / raw_tot_vol < 0.005

    # 24-hour summer day slice check
    day_res = generate_event_schedule(
        GeneratorConfig(bedrooms=3, seed=55, start_day=180, num_days=1)
    )
    ts_day = day_res.to_timeseries(timestep_sec=300)
    assert len(ts_day) == 288
    assert float(ts_day["mains_temp_f"].iloc[0]) == pytest.approx(
        day_res.mains.daily_mains_f[179], rel=1e-12
    )
    day_raw_hot = float(
        ((day_res.events_df["duration_sec"] / 60.0) * day_res.events_df["flow_rate_hot_gpm"]).sum()
    )
    day_ts_hot = float(ts_day["hot_volume_gal"].sum())
    if day_raw_hot > 0.0:
        assert abs(day_ts_hot - day_raw_hot) / day_raw_hot < 0.005


def test_generate_fleet_produces_distinct_reproducible_houses() -> None:
    """Verify generate_fleet creates distinct deterministic schedules across a fleet."""
    base_cfg = GeneratorConfig(bedrooms=3, start_day=180, num_days=1, include_dryer=True)
    fleet1 = generate_fleet(n_houses=5, base_config=base_cfg, base_seed=500)
    fleet2 = generate_fleet(n_houses=5, base_config=base_cfg, base_seed=500)

    assert list(fleet1.keys()) == [
        "house_001",
        "house_002",
        "house_003",
        "house_004",
        "house_005",
    ]
    for hid in fleet1:
        assert fleet1[hid].events_df.equals(fleet2[hid].events_df)
    assert not fleet1["house_001"].events_df.equals(fleet1["house_002"].events_df)

    with pytest.raises(ValueError, match="n_houses must be at least 1"):
        generate_fleet(n_houses=0)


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
    with pytest.raises(ValueError, match="include_end_uses must be non-empty"):
        GeneratorConfig(include_end_uses=())
    with pytest.raises(ValueError, match="start_day must be between 1 and 365"):
        GeneratorConfig(start_day=0)
    with pytest.raises(ValueError, match="num_days must be positive"):
        GeneratorConfig(num_days=0)
    with pytest.raises(ValueError, match="exceeds 365"):
        GeneratorConfig(start_day=360, num_days=10)
    with pytest.raises(ValueError, match="dryer_delay_min must be non-negative"):
        GeneratorConfig(dryer_delay_min=-1.0)
    with pytest.raises(ValueError, match="dryer_duration_min must be positive"):
        GeneratorConfig(dryer_duration_min=0.0)
