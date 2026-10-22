"""Core simulation engine for the NREL / Building America DHW Event Schedule Generator."""

import logging
import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import numpy.typing as npt
import pandas as pd

from dhw_event_gen.data_loader import ReferenceData, load_reference_data
from dhw_event_gen.distributions import (
    excel_lookup_values,
    sample_box_muller_lognormal,
    sample_box_muller_normal,
    sample_shifted_exponential,
)
from dhw_event_gen.models import (
    CheckMetric,
    CheckReport,
    EndUse,
    EndUseParams,
    EventScheduleResult,
    GeneratorConfig,
)
from dhw_event_gen.weather import calculate_mains_temperature_schedule

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _EndUseSample:
    """Internal container for a single end-use category's generated raw events and check metrics.

    Attributes:
        end_use: EndUse enum identifier.
        target_daily_vol_gal: Expected daily volume (K3 in '* Start Times').
        start_times_serial: 1D array of sorted event start times (Excel serial days).
        durations_min: 1D array of raw event durations in minutes.
        flow_hot_gpm: 1D array of raw hot-water flow rates in gpm.
        flow_hc_gpm: 1D array of raw total (H+C) flow rates in gpm.
        fixtures: 1D array of assigned fixture names.
        realized_daily_vol_gal: Realized average daily H+C volume (gal/day).
        metrics: Tuple of 7 CheckMetric objects evaluated for this end use.
        failed_count: Number of failed checks for this end use.
    """

    end_use: EndUse
    target_daily_vol_gal: float
    start_times_serial: npt.NDArray[np.float64]
    durations_min: npt.NDArray[np.float64]
    flow_hot_gpm: npt.NDArray[np.float64]
    flow_hc_gpm: npt.NDArray[np.float64]
    fixtures: npt.NDArray[np.str_]
    realized_daily_vol_gal: float
    metrics: tuple[CheckMetric, ...]
    failed_count: int


def _excel_round_int(val: float) -> int:
    """Round a positive floating-point number to the nearest integer using Excel ROUND(..., 0).

    Args:
        val: Floating-point value to round.

    Returns:
        Rounded integer using half-away-from-zero (ROUND_HALF_UP).
    """
    return int(Decimal(str(val)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def compute_desired_daily_volume(params: EndUseParams, bedrooms: int) -> float:
    """Compute target daily volume (gal/day) as a function of bedroom count ('* Start Times!K3').

    Args:
        params: EndUseParams for the end use.
        bedrooms: Number of bedrooms (1 to 6).

    Returns:
        Desired daily volume in gal/day.
    """
    return params.daily_volume_intercept + params.daily_volume_slope_per_br * float(bedrooms)


def compute_clusters_per_year(params: EndUseParams, bedrooms: int) -> int:
    """Compute the active number of clusters per year ('* Start Times!K5').

    Args:
        params: EndUseParams for the end use.
        bedrooms: Number of bedrooms (1 to 6).

    Returns:
        Integer number of clusters generated per year.
    """
    desired_vol = compute_desired_daily_volume(params, bedrooms)
    raw_clusters = params.base_clusters_per_year * desired_vol / params.reference_daily_volume_gal
    rounded = _excel_round_int(raw_clusters)
    scaled = float(rounded) * params.cluster_count_scale
    return int(math.floor(scaled))


def _generate_cluster_event_start_times(
    rng: np.random.Generator,
    params: EndUseParams,
    n_clusters: int,
    dartboard_hours: npt.NDArray[np.int64],
    dartboard_cdf: npt.NDArray[np.float64],
    base_serial: int,
) -> npt.NDArray[np.float64]:
    """Generate and sort all event start times for a single end use.

    Replicates the '* Start Times' and '* Event Characteristics' col G sorting logic.

    Args:
        rng: NumPy random Generator instance.
        params: EndUseParams for the end use.
        n_clusters: Number of clusters per year.
        dartboard_hours: 8,761-element array of hour indices (1..8761).
        dartboard_cdf: 8,761-element lower-bound cumulative probability vector.
        base_serial: Base Excel date serial (39083).

    Returns:
        Sorted 1D float64 array of event start times in Excel serial days.
    """
    u_hour = rng.random(n_clusters)
    hours_of_occ = excel_lookup_values(u_hour, dartboard_cdf, dartboard_hours).astype(np.float64)
    u_min_sec = rng.random(n_clusters)
    cluster_starts = (hours_of_occ - 1.0 + u_min_sec) / 24.0 + float(base_serial)

    cs_vals = np.array(params.cluster_size_values, dtype=np.int64)
    cs_cums = np.array(params.cluster_size_cum_probs, dtype=np.float64)

    if params.end_use == EndUse.CW:
        n_loads = excel_lookup_values(rng.random(n_clusters), cs_cums, cs_vals).astype(np.int64)
        epl_vals = np.array(params.events_per_load_values, dtype=np.int64)
        epl_cums = np.array(params.events_per_load_cum_probs, dtype=np.float64)
        n_events_per_load = excel_lookup_values(rng.random(n_clusters), epl_cums, epl_vals).astype(
            np.int64
        )

        dt_load_days = params.avg_time_between_loads_hrs / 24.0
        dt_event_days = params.avg_time_between_events_hrs / 24.0

        cw_times: list[npt.NDArray[np.float64]] = []
        max_loads = int(np.max(n_loads))
        max_epl = int(np.max(n_events_per_load))
        for load_idx in range(max_loads):
            for ev_idx in range(max_epl):
                mask = (n_loads > load_idx) & (n_events_per_load > ev_idx)
                if np.any(mask):
                    offset = load_idx * dt_load_days + ev_idx * dt_event_days
                    cw_times.append(cluster_starts[mask] + offset)
        all_times = np.concatenate(cw_times)
        all_times.sort()
        return all_times

    if params.end_use == EndUse.BATH:
        cluster_starts.sort()
        return cluster_starts

    n_events_cluster = excel_lookup_values(rng.random(n_clusters), cs_cums, cs_vals).astype(
        np.int64
    )
    dt_event_days = params.avg_time_between_events_hrs / 24.0
    max_ev = int(np.max(n_events_cluster))
    ev_times: list[npt.NDArray[np.float64]] = []
    for ev_idx in range(max_ev):
        mask = n_events_cluster > ev_idx
        if np.any(mask):
            ev_times.append(cluster_starts[mask] + ev_idx * dt_event_days)
    all_times = np.concatenate(ev_times)
    all_times.sort()
    return all_times


def _sample_fixtures(
    rng: np.random.Generator,
    params: EndUseParams,
    n_events: int,
) -> npt.NDArray[np.str_]:
    """Assign each event to a fixture according to the end-use fixture probability table.

    Args:
        rng: NumPy random Generator instance.
        params: EndUseParams specification.
        n_events: Number of events to assign.

    Returns:
        1D string array of fixture names.
    """
    if len(params.fixtures) == 1:
        return np.full(n_events, params.fixtures[0].name, dtype=np.str_)

    names = np.array([f.name for f in params.fixtures], dtype=np.str_)
    probs = np.array([f.probability for f in params.fixtures], dtype=np.float64)
    cum_probs = np.concatenate(([0.0], np.cumsum(probs)[:-1]))
    u = rng.random(n_events)
    indices = np.searchsorted(cum_probs, u, side="right") - 1
    indices = np.clip(indices, 0, len(names) - 1)
    return names[indices]


def _generate_end_use_sample(
    rng: np.random.Generator,
    end_use: EndUse,
    config: GeneratorConfig,
    ref_data: ReferenceData,
    daily_mains_arr: npt.NDArray[np.float64],
) -> _EndUseSample:
    """Generate events and evaluate statistical checks for a single end-use category.

    Args:
        rng: NumPy random Generator instance.
        end_use: EndUse category to simulate.
        config: User GeneratorConfig.
        ref_data: Loaded ReferenceData tables.
        daily_mains_arr: 365-element array of daily mains temperatures (degF).

    Returns:
        Populated _EndUseSample with events and evaluated CheckMetric tuple.
    """
    params = ref_data.end_uses[end_use]
    target_daily_vol = compute_desired_daily_volume(params, config.bedrooms)
    n_clusters = compute_clusters_per_year(params, config.bedrooms)

    start_times = _generate_cluster_event_start_times(
        rng=rng,
        params=params,
        n_clusters=n_clusters,
        dartboard_hours=ref_data.dartboard_hours,
        dartboard_cdf=ref_data.dartboard_cdfs[end_use],
        base_serial=ref_data.excel_base_date_serial,
    )
    n_events = len(start_times)

    # Sample durations (minutes)
    dur_spec = params.duration_dist
    if dur_spec.dist_type == "lognormal":
        durations_min = sample_box_muller_lognormal(
            rng, n_events, dur_spec.mean_min, dur_spec.std_min
        )
    elif dur_spec.dist_type == "shifted_exponential":
        durations_min = sample_shifted_exponential(
            rng, n_events, dur_spec.mean_min, dur_spec.shift_min
        )
    elif dur_spec.dist_type == "discrete_empirical":
        multipliers = excel_lookup_values(
            rng.random(n_events),
            ref_data.cw_duration_cum_probs,
            ref_data.cw_duration_multipliers,
        ).astype(np.float64)
        durations_min = dur_spec.mean_min * multipliers
    elif dur_spec.dist_type == "normal_nonnegative":
        durations_min = sample_box_muller_normal(
            rng, n_events, dur_spec.mean_min, dur_spec.std_min, min_val=0.0, max_val=None
        )
    else:
        raise ValueError(f"Unsupported duration distribution type: {dur_spec.dist_type}")

    # Sample flow rates (gpm)
    flow_spec = params.flow_dist
    flow_sampled = sample_box_muller_normal(
        rng,
        n_events,
        flow_spec.mean_gpm,
        flow_spec.std_gpm,
        min_val=flow_spec.min_gpm,
        max_val=flow_spec.max_gpm,
    )

    if params.is_mixed_water:
        flow_hc_gpm = flow_sampled
        day_indices = np.floor(start_times).astype(np.int64) - ref_data.excel_base_date_serial
        day_indices = np.clip(day_indices, 0, len(daily_mains_arr) - 1)
        t_mains = daily_mains_arr[day_indices]
        hot_fraction = np.maximum(
            (config.mixed_temp_f - t_mains) / (config.tank_temp_f - t_mains), 0.0
        )
        flow_hot_gpm = hot_fraction * flow_hc_gpm
    else:
        flow_hot_gpm = flow_sampled
        flow_hc_gpm = flow_sampled.copy()

    fixtures = _sample_fixtures(rng, params, n_events)

    # Evaluate statistical checks ('All Events' rows 8..51)
    checks = params.checks
    rel = config.relaxation_factor

    avg_flow_out = float(np.mean(flow_hc_gpm))
    avg_flow_diff = abs((avg_flow_out - flow_spec.mean_gpm) / flow_spec.mean_gpm)
    avg_flow_tol = checks.avg_flow_tol * rel

    std_flow_out = float(np.std(flow_hc_gpm, ddof=1))
    std_flow_diff = abs((std_flow_out - flow_spec.check_std_gpm) / flow_spec.check_std_gpm)
    std_flow_tol = checks.std_flow_tol * rel

    avg_dur_out = float(np.mean(durations_min))
    avg_dur_diff = abs((avg_dur_out - dur_spec.mean_min) / dur_spec.mean_min)
    avg_dur_tol = checks.avg_duration_tol * rel

    std_dur_out = float(np.std(durations_min, ddof=1))
    std_dur_diff = abs((std_dur_out - dur_spec.std_min) / dur_spec.std_min)
    std_dur_tol = checks.std_duration_tol * rel

    # Weekend / Weekday check
    # Base date 39083 is Monday (offset % 7 == 0); Saturday is 5, Sunday is 6.
    day_of_week = (np.floor(start_times).astype(np.int64) - ref_data.excel_base_date_serial) % 7
    is_weekend = (day_of_week == 5) | (day_of_week == 6)
    limit = checks.weekend_check_row_limit
    inspected_weekend = is_weekend[:limit]
    if end_use == EndUse.DW:
        # In 'DW Event Characteristics!P2': COUNTIF(O2:O484,"weekend")/483
        wk_frac = float(np.sum(inspected_weekend)) / float(limit)
    else:
        wk_frac = float(np.mean(inspected_weekend))
    expected_wk_frac = float(ref_data.weekend_days_per_year) / float(ref_data.year_days)
    wk_ratio_out = wk_frac / expected_wk_frac
    wk_ratio_target = checks.weekend_weekday_ratio_target
    wk_ratio_diff = abs((wk_ratio_out - wk_ratio_target) / wk_ratio_target)
    wk_ratio_tol = checks.weekend_weekday_tol * rel

    # Daily volume check
    realized_daily_vol = float(np.sum(durations_min * flow_hc_gpm)) / float(ref_data.year_days)
    vol_diff = abs((realized_daily_vol - target_daily_vol) / target_daily_vol)
    vol_tol = checks.daily_volume_tol * checks.daily_volume_rel_multiplier * rel

    # Max duration check
    max_dur_events = float(np.sum(durations_min > checks.max_duration_limit_min))

    cat = end_use.value
    metrics = (
        CheckMetric(
            category=cat,
            name="avg_flow",
            input_target=flow_spec.mean_gpm,
            output_value=avg_flow_out,
            relative_diff=avg_flow_diff,
            tolerance=avg_flow_tol,
            passed=avg_flow_diff <= avg_flow_tol,
        ),
        CheckMetric(
            category=cat,
            name="std_dev_flow",
            input_target=flow_spec.check_std_gpm,
            output_value=std_flow_out,
            relative_diff=std_flow_diff,
            tolerance=std_flow_tol,
            passed=std_flow_diff <= std_flow_tol,
        ),
        CheckMetric(
            category=cat,
            name="avg_duration",
            input_target=dur_spec.mean_min,
            output_value=avg_dur_out,
            relative_diff=avg_dur_diff,
            tolerance=avg_dur_tol,
            passed=avg_dur_diff <= avg_dur_tol,
        ),
        CheckMetric(
            category=cat,
            name="std_dev_duration",
            input_target=dur_spec.std_min,
            output_value=std_dur_out,
            relative_diff=std_dur_diff,
            tolerance=std_dur_tol,
            passed=std_dur_diff <= std_dur_tol,
        ),
        CheckMetric(
            category=cat,
            name="weekend_weekday_ratio",
            input_target=wk_ratio_target,
            output_value=wk_ratio_out,
            relative_diff=wk_ratio_diff,
            tolerance=wk_ratio_tol,
            passed=wk_ratio_diff <= wk_ratio_tol,
        ),
        CheckMetric(
            category=cat,
            name="daily_volume",
            input_target=target_daily_vol,
            output_value=realized_daily_vol,
            relative_diff=vol_diff,
            tolerance=vol_tol,
            passed=vol_diff <= vol_tol,
        ),
        CheckMetric(
            category=cat,
            name="max_duration_exceeded_count",
            input_target=checks.max_duration_limit_min,
            output_value=max_dur_events,
            relative_diff=max_dur_events,
            tolerance=0.0,
            passed=max_dur_events <= 0.0,
        ),
    )
    failed_count = sum(1 for m in metrics if not m.passed)

    return _EndUseSample(
        end_use=end_use,
        target_daily_vol_gal=target_daily_vol,
        start_times_serial=start_times,
        durations_min=durations_min,
        flow_hot_gpm=flow_hot_gpm,
        flow_hc_gpm=flow_hc_gpm,
        fixtures=fixtures,
        realized_daily_vol_gal=realized_daily_vol,
        metrics=metrics,
        failed_count=failed_count,
    )


def _evaluate_global_checks(
    samples: dict[EndUse, _EndUseSample],
    config: GeneratorConfig,
    ref_data: ReferenceData,
    combined_starts: npt.NDArray[np.float64],
    combined_durations: npt.NDArray[np.float64],
    combined_flow_hot: npt.NDArray[np.float64],
    combined_flow_hc: npt.NDArray[np.float64],
) -> tuple[tuple[CheckMetric, ...], int]:
    """Evaluate global statistical checks across the combined event schedule ('All Events!BA60').

    Args:
        samples: Dictionary of _EndUseSample objects for the 5 end uses.
        config: User GeneratorConfig.
        ref_data: Loaded ReferenceData instance.
        combined_starts: Combined event start times (Excel serial days).
        combined_durations: Combined event durations (minutes).
        combined_flow_hot: Combined event hot flow rates (gpm).
        combined_flow_hc: Combined event H+C flow rates (gpm).

    Returns:
        Tuple of (global_metrics, global_failed_count).
    """
    gc = ref_data.global_checks
    rel = config.relaxation_factor

    # 1. Total daily volume (H+C) check ('All Events!AO43:BA43')
    target_total_vol = sum(s.target_daily_vol_gal for s in samples.values())
    realized_total_vol = sum(s.realized_daily_vol_gal for s in samples.values())
    total_vol_diff = abs((realized_total_vol - target_total_vol) / target_total_vol)
    total_vol_tol = gc.total_daily_volume_tol * gc.total_daily_volume_rel_multiplier * rel

    # 2. Dec 31 check ('All Events!AO45:BA45')
    dec31_mask = combined_starts > gc.dec31_serial_threshold
    dec31_flow_sum = float(np.sum(combined_flow_hot[dec31_mask]))
    dec31_passed = dec31_flow_sum >= gc.dec31_min_hot_flow_sum_gpm

    metrics: list[CheckMetric] = [
        CheckMetric(
            category="global",
            name="total_daily_volume",
            input_target=target_total_vol,
            output_value=realized_total_vol,
            relative_diff=total_vol_diff,
            tolerance=total_vol_tol,
            passed=total_vol_diff <= total_vol_tol,
        ),
        CheckMetric(
            category="global",
            name="dec31_hot_flow_sum",
            input_target=gc.dec31_min_hot_flow_sum_gpm,
            output_value=dec31_flow_sum,
            relative_diff=dec31_flow_sum,
            tolerance=gc.dec31_min_hot_flow_sum_gpm,
            passed=dec31_passed,
        ),
    ]

    # 3. 4-hour profile bins ('All Events!AO53:BA58')
    # Excel's HOUR(serial) + 1:
    frac_day = combined_starts - np.floor(combined_starts)
    hour_of_day = (np.floor(frac_day * 24.0 + 1e-12).astype(np.int64) % 24) + 1
    event_vols_hc = combined_durations * combined_flow_hc
    total_annual_vol_hc = realized_total_vol * float(ref_data.year_days)

    for bin_spec in gc.four_hour_bins:
        bin_mask = (hour_of_day >= bin_spec.min_hour) & (hour_of_day <= bin_spec.max_hour)
        bin_share = float(np.sum(event_vols_hc[bin_mask])) / total_annual_vol_hc
        bin_diff = abs((bin_share - bin_spec.target_share) / bin_spec.target_share)
        metrics.append(
            CheckMetric(
                category="global_hourly_profile",
                name=bin_spec.label,
                input_target=bin_spec.target_share,
                output_value=bin_share,
                relative_diff=bin_diff,
                tolerance=bin_spec.tol,
                passed=bin_diff <= bin_spec.tol,
            )
        )

    failed_count = sum(1 for m in metrics if not m.passed)
    return tuple(metrics), failed_count


def generate_event_schedule(
    config: GeneratorConfig | None = None,
    ref_data: ReferenceData | None = None,
) -> EventScheduleResult:
    """Generate a complete year-long residential DHW event schedule.

    Executes the exact per-end-use and global rejection sampling algorithm from
    `Module1.bas` (`generateallevents`) in `DHW_event_generator_2013.03.07.xlsm`.

    Args:
        config: Optional GeneratorConfig. Uses default 3-bedroom Denver config if omitted.
        ref_data: Optional preloaded ReferenceData instance.

    Returns:
        EventScheduleResult containing the post-processed schedule DataFrame,
        daily draw summaries, mains schedule, and statistical check report.

    Raises:
        RuntimeError: If statistical convergence is not achieved within `config.max_iterations`.
    """
    cfg = config if config is not None else GeneratorConfig()
    data = ref_data if ref_data is not None else load_reference_data()
    mains = calculate_mains_temperature_schedule(cfg.climate_location, ref_data=data)
    daily_mains_arr = np.array(mains.daily_mains_f, dtype=np.float64)

    rng = np.random.default_rng(cfg.seed)

    redo_flags: dict[EndUse, bool] = {eu: True for eu in EndUse}
    redo_all = True
    samples: dict[EndUse, _EndUseSample] = {}

    end_use_order = (EndUse.SHOWER, EndUse.SINK, EndUse.CW, EndUse.DW, EndUse.BATH)
    check_order = (EndUse.SINK, EndUse.SHOWER, EndUse.BATH, EndUse.CW, EndUse.DW)

    iteration = 0
    while iteration < cfg.max_iterations:
        iteration += 1
        for eu in end_use_order:
            if redo_all or redo_flags[eu]:
                samples[eu] = _generate_end_use_sample(
                    rng=rng,
                    end_use=eu,
                    config=cfg,
                    ref_data=data,
                    daily_mains_arr=daily_mains_arr,
                )

        # Combine all 5 end uses and sort ascending by raw start time ('All Events!AB2:AF...')
        combined_starts = np.concatenate([samples[eu].start_times_serial for eu in end_use_order])
        combined_durations = np.concatenate([samples[eu].durations_min for eu in end_use_order])
        combined_flow_hot = np.concatenate([samples[eu].flow_hot_gpm for eu in end_use_order])
        combined_flow_hc = np.concatenate([samples[eu].flow_hc_gpm for eu in end_use_order])
        combined_fixtures = np.concatenate([samples[eu].fixtures for eu in end_use_order])
        combined_end_uses = np.concatenate(
            [
                np.full(len(samples[eu].start_times_serial), eu.value, dtype=np.str_)
                for eu in end_use_order
            ]
        )

        sort_idx = np.argsort(combined_starts, kind="mergesort")
        combined_starts = combined_starts[sort_idx]
        combined_durations = combined_durations[sort_idx]
        combined_flow_hot = combined_flow_hot[sort_idx]
        combined_flow_hc = combined_flow_hc[sort_idx]
        combined_fixtures = combined_fixtures[sort_idx]
        combined_end_uses = combined_end_uses[sort_idx]

        global_metrics, global_failed = _evaluate_global_checks(
            samples=samples,
            config=cfg,
            ref_data=data,
            combined_starts=combined_starts,
            combined_durations=combined_durations,
            combined_flow_hot=combined_flow_hot,
            combined_flow_hc=combined_flow_hc,
        )

        total_errors = global_failed + sum(samples[eu].failed_count for eu in EndUse)
        if total_errors == 0:
            # Post-process ('All Events!AK2:AN..., DA2:DB...')
            dt = float(cfg.timestep_sec)
            disc_starts_serial = np.round(combined_starts * 86400.0 / dt) * dt / 86400.0
            disc_dur_raw = np.round(combined_durations * 60.0 / dt) * dt
            disc_dur_sec = np.where(disc_dur_raw == 0.0, dt, disc_dur_raw).astype(np.int64)

            disc_dur_min = disc_dur_sec.astype(np.float64) / 60.0
            flow_hot_out = (
                np.round(combined_flow_hot * combined_durations / disc_dur_min * 1000.0) / 1000.0
            )
            flow_total_out = (
                np.round(combined_flow_hc * combined_durations / disc_dur_min * 1000.0) / 1000.0
            )
            flow_cold_out = np.round((flow_total_out - flow_hot_out) * 1000.0) / 1000.0

            # Convert Excel serial days (1900 system, origin 1899-12-30) to ISO timestamps
            timestamps = pd.Timestamp("1899-12-30") + pd.to_timedelta(
                np.round(disc_starts_serial * 86400.0), unit="s"
            )

            events_df = pd.DataFrame(
                {
                    "start_time": timestamps,
                    "start_time_excel": disc_starts_serial,
                    "duration_sec": disc_dur_sec,
                    "fixture": combined_fixtures,
                    "flow_rate_total_gpm": flow_total_out,
                    "flow_rate_hot_gpm": flow_hot_out,
                    "flow_rate_cold_gpm": flow_cold_out,
                    "end_use": combined_end_uses,
                }
            )

            # Calculate 'User Inputs!K2:M2' summary averages: SUMPRODUCT(E, G)/60/365
            dur_hours_min = disc_dur_sec.astype(np.float64) / 60.0
            year_days_f = float(data.year_days)
            avg_daily_total = float(np.sum(dur_hours_min * flow_total_out)) / year_days_f
            avg_daily_hot = float(np.sum(dur_hours_min * flow_hot_out)) / year_days_f
            avg_daily_cold = float(np.sum(dur_hours_min * flow_cold_out)) / year_days_f

            all_metrics: list[CheckMetric] = []
            for eu in check_order:
                all_metrics.extend(samples[eu].metrics)
            all_metrics.extend(global_metrics)

            report = CheckReport(
                passed=True,
                error_count=0,
                iterations=iteration,
                metrics=tuple(all_metrics),
            )
            logger.info(
                "Generated %d DHW events in %d iterations (Total=%.2f gal/day, Hot=%.2f gal/day)",
                len(events_df),
                iteration,
                avg_daily_total,
                avg_daily_hot,
            )
            return EventScheduleResult(
                config=cfg,
                mains=mains,
                events_df=events_df,
                avg_daily_draw_total_gal=avg_daily_total,
                avg_daily_draw_hot_gal=avg_daily_hot,
                avg_daily_draw_cold_gal=avg_daily_cold,
                check_report=report,
            )

        # Match VBA selective regeneration logic ('Module1.bas' lines 413-421)
        if global_failed > 0:
            redo_all = True
            for eu in EndUse:
                redo_flags[eu] = False
        else:
            redo_all = False
            for eu in EndUse:
                redo_flags[eu] = samples[eu].failed_count > 0

    raise RuntimeError(
        f"Failed to satisfy statistical checks within {cfg.max_iterations} iterations "
        f"(relaxation_factor={cfg.relaxation_factor})."
    )
