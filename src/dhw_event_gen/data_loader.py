"""Context-managed loader and cache for bundled DHW reference datasets."""

import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files as resource_files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

from dhw_event_gen.models import (
    WATER_END_USES,
    DurationDistSpec,
    EndUse,
    EndUseCheckSpec,
    EndUseParams,
    FixtureSpec,
    FlowDistSpec,
    FourHourBinSpec,
    GlobalCheckSpec,
    WeatherSite,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class ReferenceData:
    """In-memory container for all static reference tables extracted from the .xlsm workbook.

    Attributes:
        excel_base_date_serial: Base Excel date serial for Day 1 (39083 = 2007-01-01).
        year_days: Days in reference year (365).
        weekend_days_per_year: Weekend days in reference year (104).
        weekday_days_per_year: Weekday days in reference year (261).
        weather_sites: Mapping from 'StateAndCity' string to WeatherSite record.
        hourly_profiles: Mapping from EndUse to 24-element daily probability array.
        dartboard_hours: 8,761-element integer array of hour-of-year indices (1..8761).
        dartboard_cdfs: Mapping from EndUse to 8,761-element cumulative probability array.
        cw_duration_multipliers: 68-element array of CW duration bin multipliers.
        cw_duration_cum_probs: 68-element array of CW duration lower-bound cumulative probabilities.
        end_uses: Mapping from EndUse to EndUseParams specification.
        global_checks: GlobalCheckSpec configuration.
    """

    excel_base_date_serial: int
    year_days: int
    weekend_days_per_year: int
    weekday_days_per_year: int
    weather_sites: dict[str, WeatherSite]
    hourly_profiles: dict[EndUse, npt.NDArray[np.float64]]
    dartboard_hours: npt.NDArray[np.int64]
    dartboard_cdfs: dict[EndUse, npt.NDArray[np.float64]]
    cw_duration_multipliers: npt.NDArray[np.float64]
    cw_duration_cum_probs: npt.NDArray[np.float64]
    end_uses: dict[EndUse, EndUseParams]
    global_checks: GlobalCheckSpec


def _parse_end_use_params(end_use: EndUse, raw: dict[str, object]) -> EndUseParams:
    """Parse a raw JSON dictionary into a strongly typed EndUseParams instance.

    Args:
        end_use: EndUse enum identifier.
        raw: Dictionary parsed from model_parameters.json.

    Returns:
        Typed EndUseParams object.
    """
    dur_raw = cast(dict[str, object], raw["duration_dist"])
    duration_dist = DurationDistSpec(
        dist_type=str(dur_raw["type"]),
        mean_min=float(cast(float | int, dur_raw["mean_min"])),
        std_min=float(cast(float | int, dur_raw["std_min"])),
        shift_min=float(cast(float | int, dur_raw.get("shift_min", 0.0))),
    )

    flow_raw = cast(dict[str, object], raw["flow_dist"])
    flow_dist = FlowDistSpec(
        dist_type=str(flow_raw["type"]),
        mean_gpm=float(cast(float | int, flow_raw["mean_gpm"])),
        std_gpm=float(cast(float | int, flow_raw["std_gpm"])),
        check_std_gpm=float(cast(float | int, flow_raw["check_std_gpm"])),
        min_gpm=float(cast(float | int, flow_raw["min_gpm"])),
        max_gpm=float(cast(float | int, flow_raw["max_gpm"])),
    )

    fixtures_raw = cast(list[dict[str, object]], raw["fixtures"])
    fixtures = tuple(
        FixtureSpec(
            name=str(item["name"]),
            probability=float(cast(float | int, item["probability"])),
        )
        for item in fixtures_raw
    )

    checks_raw = cast(dict[str, object], raw["checks"])
    checks = EndUseCheckSpec(
        avg_flow_tol=float(cast(float | int, checks_raw["avg_flow_tol"])),
        std_flow_tol=float(cast(float | int, checks_raw["std_flow_tol"])),
        avg_duration_tol=float(cast(float | int, checks_raw["avg_duration_tol"])),
        std_duration_tol=float(cast(float | int, checks_raw["std_duration_tol"])),
        weekend_weekday_ratio_target=float(
            cast(float | int, checks_raw["weekend_weekday_ratio_target"])
        ),
        weekend_weekday_tol=float(cast(float | int, checks_raw["weekend_weekday_tol"])),
        daily_volume_tol=float(cast(float | int, checks_raw["daily_volume_tol"])),
        daily_volume_rel_multiplier=float(
            cast(float | int, checks_raw["daily_volume_rel_multiplier"])
        ),
        max_duration_limit_min=float(cast(float | int, checks_raw["max_duration_limit_min"])),
        weekend_check_row_limit=int(cast(int, checks_raw["weekend_check_row_limit"])),
    )

    cs_vals = tuple(int(v) for v in cast(list[int], raw["cluster_size_values"]))
    cs_cums = tuple(float(v) for v in cast(list[float], raw["cluster_size_cum_probabilities"]))

    epl_vals_raw = cast(list[int], raw.get("events_per_load_values", [1]))
    epl_cums_raw = cast(list[float], raw.get("events_per_load_cum_probabilities", [0.0]))

    return EndUseParams(
        end_use=end_use,
        base_clusters_per_year=float(cast(float | int, raw["base_clusters_per_year"])),
        reference_daily_volume_gal=float(cast(float | int, raw["reference_daily_volume_gal"])),
        max_clusters_5br=int(cast(int, raw["max_clusters_5br"])),
        cluster_count_scale=float(cast(float | int, raw["cluster_count_scale"])),
        daily_volume_intercept=float(cast(float | int, raw["daily_volume_intercept"])),
        daily_volume_slope_per_br=float(cast(float | int, raw["daily_volume_slope_per_br"])),
        is_mixed_water=bool(raw["is_mixed_water"]),
        avg_time_between_events_hrs=float(cast(float | int, raw["avg_time_between_events_hrs"])),
        avg_time_between_loads_hrs=float(
            cast(float | int, raw.get("avg_time_between_loads_hrs", 0.0))
        ),
        cluster_size_values=cs_vals,
        cluster_size_cum_probs=cs_cums,
        events_per_load_values=tuple(int(v) for v in epl_vals_raw),
        events_per_load_cum_probs=tuple(float(v) for v in epl_cums_raw),
        duration_dist=duration_dist,
        flow_dist=flow_dist,
        fixtures=fixtures,
        checks=checks,
    )


@lru_cache(maxsize=4)
def load_reference_data(data_dir: Path | None = None) -> ReferenceData:
    """Load and cache all reference CSV and JSON datasets from data_dir or package data.

    Args:
        data_dir: Optional directory containing extracted reference files.
            Defaults to the bundled `dhw_event_gen.data` package resources.

    Returns:
        Populated ReferenceData instance.

    Raises:
        FileNotFoundError: If any required reference dataset file is missing.
    """
    base_dir: Path | Traversable = (
        data_dir if data_dir is not None else resource_files("dhw_event_gen.data")
    )
    weather_path = base_dir / "tmy3_weather.csv"
    hourly_path = base_dir / "hourly_profiles.csv"
    dartboard_path = base_dir / "dartboard_cdf.csv"
    cw_dur_path = base_dir / "cw_duration_distribution.csv"
    params_path = base_dir / "model_parameters.json"

    for required in (weather_path, hourly_path, dartboard_path, cw_dur_path, params_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required reference data file not found: {required}")

    weather_sites: dict[str, WeatherSite] = {}
    with weather_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            monthly = (
                float(row["jan_temp_f"]),
                float(row["feb_temp_f"]),
                float(row["mar_temp_f"]),
                float(row["apr_temp_f"]),
                float(row["may_temp_f"]),
                float(row["jun_temp_f"]),
                float(row["jul_temp_f"]),
                float(row["aug_temp_f"]),
                float(row["sep_temp_f"]),
                float(row["oct_temp_f"]),
                float(row["nov_temp_f"]),
                float(row["dec_temp_f"]),
            )
            site = WeatherSite(
                state_and_city=row["state_and_city"],
                city=row["city"],
                state=row["state"],
                elevation_ft=float(row["elevation_ft"]),
                hdd65f=float(row["hdd65f"]),
                cdd65f=float(row["cdd65f"]),
                monthly_temps_f=monthly,
                annual_temp_f=float(row["annual_temp_f"]),
            )
            weather_sites[site.state_and_city] = site

    hourly_lists: dict[EndUse, list[float]] = {eu: [] for eu in WATER_END_USES}
    with hourly_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for eu in WATER_END_USES:
                hourly_lists[eu].append(float(row[eu.value]))
    hourly_profiles = {eu: np.array(vals, dtype=np.float64) for eu, vals in hourly_lists.items()}

    db_hours: list[int] = []
    db_lists: dict[EndUse, list[float]] = {eu: [] for eu in WATER_END_USES}
    with dartboard_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            db_hours.append(int(row["hour_of_year"]))
            for eu in WATER_END_USES:
                db_lists[eu].append(float(row[eu.value]))
    dartboard_hours = np.array(db_hours, dtype=np.int64)
    dartboard_cdfs = {eu: np.array(vals, dtype=np.float64) for eu, vals in db_lists.items()}

    cw_mults: list[float] = []
    cw_cums: list[float] = []
    with cw_dur_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cw_mults.append(float(row["bin_multiplier"]))
            cw_cums.append(float(row["cum_prob"]))

    with params_path.open("r", encoding="utf-8") as f:
        raw_params = cast(dict[str, object], json.load(f))

    end_uses_raw = cast(dict[str, dict[str, object]], raw_params["end_uses"])
    end_uses = {eu: _parse_end_use_params(eu, end_uses_raw[eu.value]) for eu in WATER_END_USES}

    gc_raw = cast(dict[str, object], raw_params["global_checks"])
    bins_raw = cast(list[dict[str, object]], gc_raw["four_hour_bins"])
    four_hour_bins = tuple(
        FourHourBinSpec(
            label=str(b["label"]),
            min_hour=int(cast(int, b["min_hour"])),
            max_hour=int(cast(int, b["max_hour"])),
            target_share=float(cast(float | int, b["target_share"])),
            tol=float(cast(float | int, b["tol"])),
        )
        for b in bins_raw
    )
    global_checks = GlobalCheckSpec(
        total_daily_volume_tol=float(cast(float | int, gc_raw["total_daily_volume_tol"])),
        total_daily_volume_rel_multiplier=float(
            cast(float | int, gc_raw["total_daily_volume_rel_multiplier"])
        ),
        dec31_serial_threshold=float(cast(float | int, gc_raw["dec31_serial_threshold"])),
        dec31_min_hot_flow_sum_gpm=float(cast(float | int, gc_raw["dec31_min_hot_flow_sum_gpm"])),
        four_hour_bins=four_hour_bins,
    )

    return ReferenceData(
        excel_base_date_serial=int(cast(int, raw_params["excel_base_date_serial"])),
        year_days=int(cast(int, raw_params["year_days"])),
        weekend_days_per_year=int(cast(int, raw_params["weekend_days_per_year"])),
        weekday_days_per_year=int(cast(int, raw_params["weekday_days_per_year"])),
        weather_sites=weather_sites,
        hourly_profiles=hourly_profiles,
        dartboard_hours=dartboard_hours,
        dartboard_cdfs=dartboard_cdfs,
        cw_duration_multipliers=np.array(cw_mults, dtype=np.float64),
        cw_duration_cum_probs=np.array(cw_cums, dtype=np.float64),
        end_uses=end_uses,
        global_checks=global_checks,
    )
