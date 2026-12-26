"""Immutable domain models and configuration dataclasses for DHW event generation."""

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd


class EndUse(StrEnum):
    """Enumeration of residential DHW end-use and derived appliance categories."""

    SHOWER = "shower"
    SINK = "sink"
    CW = "cw"
    DW = "dw"
    BATH = "bath"
    DRYER = "dryer"


WATER_END_USES: tuple[EndUse, ...] = (
    EndUse.SHOWER,
    EndUse.SINK,
    EndUse.CW,
    EndUse.DW,
    EndUse.BATH,
)

EXCEL_BASE_DATE_SERIAL = 39083
YEAR_DAYS = 365


@dataclass(frozen=True)
class GeneratorConfig:
    """User configuration parameters matching the 'User Inputs' worksheet.

    Attributes:
        bedrooms: Number of bedrooms (1 to 6). Surrogate for daily hot water usage.
        tank_temp_f: DHW storage tank temperature in degrees Fahrenheit.
        mixed_temp_f: Delivery temperature of Shower, Sink, and Bath draws in degrees Fahrenheit.
        climate_location: TMY3 weather station identifier (e.g., 'Denver Intl AP, CO').
        timestep_sec: Simulation timestep in seconds for post-processing discretization.
        relaxation_factor: Multiplier on statistical tolerance criteria (1.0 recommended).
        seed: Optional integer seed for deterministic pseudo-random number generation.
        max_iterations: Safety cap on rejection sampling loop iterations.
        include_end_uses: Optional tuple of EndUse categories to retain in the output
            after running the full NREL annual statistical validation loop.
        start_day: 1-based start day of the reference year (1..365) for window slicing.
        num_days: Optional number of days to retain starting at `start_day`.
            None retains through day 365.
        include_dryer: If True, derive one clothes dryer start event after the last draw
            of each clothes washer load finishes (zero water flow).
        dryer_delay_min: Delay in minutes between clothes washer load completion and
            clothes dryer start.
        dryer_duration_min: Duration in minutes of each derived clothes dryer event.
    """

    bedrooms: int = 3
    tank_temp_f: float = 130.0
    mixed_temp_f: float = 110.0
    climate_location: str = "Denver Intl AP, CO"
    timestep_sec: int = 6
    relaxation_factor: float = 1.0
    seed: int | None = None
    max_iterations: int = 10000
    include_end_uses: tuple[EndUse, ...] | None = None
    start_day: int = 1
    num_days: int | None = None
    include_dryer: bool = False
    dryer_delay_min: float = 10.0
    dryer_duration_min: float = 45.0

    def __post_init__(self) -> None:
        """Validate configuration bounds."""
        if not 1 <= self.bedrooms <= 6:
            raise ValueError(f"bedrooms must be between 1 and 6, got {self.bedrooms}")
        if self.timestep_sec <= 0:
            raise ValueError(f"timestep_sec must be positive, got {self.timestep_sec}")
        if self.relaxation_factor <= 0.0:
            raise ValueError(f"relaxation_factor must be positive, got {self.relaxation_factor}")
        if self.tank_temp_f <= self.mixed_temp_f:
            raise ValueError(
                f"tank_temp_f ({self.tank_temp_f}) must exceed mixed_temp_f ({self.mixed_temp_f})"
            )
        if self.max_iterations <= 0:
            raise ValueError(f"max_iterations must be positive, got {self.max_iterations}")
        if self.include_end_uses is not None and len(self.include_end_uses) == 0:
            raise ValueError("include_end_uses must be non-empty when specified")
        if not 1 <= self.start_day <= YEAR_DAYS:
            raise ValueError(f"start_day must be between 1 and {YEAR_DAYS}, got {self.start_day}")
        if self.num_days is not None:
            if self.num_days <= 0:
                raise ValueError(f"num_days must be positive, got {self.num_days}")
            if self.start_day + self.num_days - 1 > YEAR_DAYS:
                raise ValueError(
                    f"start_day ({self.start_day}) + num_days ({self.num_days}) - 1 "
                    f"exceeds {YEAR_DAYS}"
                )
        if self.dryer_delay_min < 0.0:
            raise ValueError(f"dryer_delay_min must be non-negative, got {self.dryer_delay_min}")
        if self.dryer_duration_min <= 0.0:
            raise ValueError(
                f"dryer_duration_min must be positive, got {self.dryer_duration_min}"
            )


@dataclass(frozen=True)
class WeatherSite:
    """TMY3 climate station record from the 'Weather Data' worksheet.

    Attributes:
        state_and_city: Combined lookup key (e.g., 'Denver Intl AP, CO').
        city: Station city/location name.
        state: Two-letter state abbreviation.
        elevation_ft: Site elevation in feet.
        hdd65f: Heating degree days (base 65F).
        cdd65f: Cooling degree days (base 65F).
        monthly_temps_f: Tuple of 12 monthly average ambient temperatures (degF).
        annual_temp_f: Annual average ambient temperature (degF).
    """

    state_and_city: str
    city: str
    state: str
    elevation_ft: float
    hdd65f: float
    cdd65f: float
    monthly_temps_f: tuple[float, ...]
    annual_temp_f: float


@dataclass(frozen=True)
class MainsTemperatureSchedule:
    """Calculated Building America daily mains water temperature profile.

    Attributes:
        site: Source TMY3 WeatherSite record.
        annual_avg_ambient_f: Annual average ambient air temperature (degF).
        t_offset_f: Mains temperature offset constant (6.0 degF).
        ratio: Seasonal amplitude damping ratio.
        lag_days: Seasonal phase lag in days.
        delta_t_ambient_max_f: Half of max-min monthly ambient temperature difference (degF).
        annual_avg_mains_f: Degree-day weighted annual average mains temperature (degF).
        daily_mains_f: Tuple of 365 daily mains temperatures (degF) for days 1..365.
    """

    site: WeatherSite
    annual_avg_ambient_f: float
    t_offset_f: float
    ratio: float
    lag_days: float
    delta_t_ambient_max_f: float
    annual_avg_mains_f: float
    daily_mains_f: tuple[float, ...]


@dataclass(frozen=True)
class FixtureSpec:
    """Probability assignment for an individual fixture within an end-use category.

    Attributes:
        name: Fixture label (e.g., 'Kitchen Sink', 'Shower 1').
        probability: Selection probability in [0, 1].
    """

    name: str
    probability: float


@dataclass(frozen=True)
class DurationDistSpec:
    """Event duration probability distribution specification.

    Attributes:
        dist_type: Distribution family ('lognormal', 'shifted_exponential',
            'discrete_empirical', 'normal_nonnegative').
        mean_min: Target mean duration in minutes.
        std_min: Target standard deviation of duration in minutes.
        shift_min: Shift parameter in minutes for shifted exponential distribution.
    """

    dist_type: str
    mean_min: float
    std_min: float
    shift_min: float = 0.0


@dataclass(frozen=True)
class FlowDistSpec:
    """Event flow rate probability distribution specification.

    Attributes:
        dist_type: Distribution family ('normal').
        mean_gpm: Target mean flow rate in gpm.
        std_gpm: Generator standard deviation of flow rate in gpm.
        check_std_gpm: Statistical check target standard deviation in gpm.
        min_gpm: Lower clamp bound in gpm.
        max_gpm: Upper clamp bound in gpm.
    """

    dist_type: str
    mean_gpm: float
    std_gpm: float
    check_std_gpm: float
    min_gpm: float
    max_gpm: float


@dataclass(frozen=True)
class EndUseCheckSpec:
    """Statistical check tolerance specification for a single end use.

    Attributes:
        avg_flow_tol: Relative error tolerance for average flow rate.
        std_flow_tol: Relative error tolerance for flow rate standard deviation.
        avg_duration_tol: Relative error tolerance for average duration.
        std_duration_tol: Relative error tolerance for duration standard deviation.
        weekend_weekday_ratio_target: Target weekend/weekday event frequency multiplier.
        weekend_weekday_tol: Relative error tolerance for weekend/weekday ratio.
        daily_volume_tol: Base relative error tolerance for average daily volume.
        daily_volume_rel_multiplier: Additional multiplier on daily volume tolerance (2.0 in .xlsm).
        max_duration_limit_min: Upper threshold for single-event duration check in minutes.
        weekend_check_row_limit: Max event rows inspected by the weekend check formula.
    """

    avg_flow_tol: float
    std_flow_tol: float
    avg_duration_tol: float
    std_duration_tol: float
    weekend_weekday_ratio_target: float
    weekend_weekday_tol: float
    daily_volume_tol: float
    daily_volume_rel_multiplier: float
    max_duration_limit_min: float
    weekend_check_row_limit: int


@dataclass(frozen=True)
class EndUseParams:
    """Complete model parameters for a single end-use category.

    Attributes:
        end_use: EndUse enum identifier.
        base_clusters_per_year: Baseline clusters per year at 3 bedrooms.
        reference_daily_volume_gal: Reference daily volume at 3 bedrooms (gal/day).
        max_clusters_5br: Maximum clusters per year at 5 bedrooms.
        cluster_count_scale: Multiplier on rounded cluster count (0.95 for shower, 1.0 others).
        daily_volume_intercept: Intercept in BA daily volume equation.
        daily_volume_slope_per_br: Slope per bedroom in BA daily volume equation.
        is_mixed_water: True if flow rate is mixed (H+C), False if hot-only.
        avg_time_between_events_hrs: Constant time offset between events in a cluster (hrs).
        avg_time_between_loads_hrs: Constant time offset between CW loads in a cluster (hrs).
        cluster_size_values: Tuple of cluster sizes (1..15, or 1..4 loads for CW).
        cluster_size_cum_probs: Tuple of cumulative probabilities for cluster size lookup.
        events_per_load_values: Tuple of event counts per load (for CW).
        events_per_load_cum_probs: Tuple of lower-bound cumulative probabilities for CW events/load.
        duration_dist: Duration distribution parameters.
        flow_dist: Flow rate distribution parameters.
        fixtures: Tuple of fixture probability specifications.
        checks: Statistical validation tolerances for this end use.
    """

    end_use: EndUse
    base_clusters_per_year: float
    reference_daily_volume_gal: float
    max_clusters_5br: int
    cluster_count_scale: float
    daily_volume_intercept: float
    daily_volume_slope_per_br: float
    is_mixed_water: bool
    avg_time_between_events_hrs: float
    avg_time_between_loads_hrs: float
    cluster_size_values: tuple[int, ...]
    cluster_size_cum_probs: tuple[float, ...]
    events_per_load_values: tuple[int, ...]
    events_per_load_cum_probs: tuple[float, ...]
    duration_dist: DurationDistSpec
    flow_dist: FlowDistSpec
    fixtures: tuple[FixtureSpec, ...]
    checks: EndUseCheckSpec


@dataclass(frozen=True)
class FourHourBinSpec:
    """Target share and tolerance for a 4-hour daily volume profile bin.

    Attributes:
        label: Bin display label (e.g., '12am-4am').
        min_hour: Minimum 1-based hour of day (inclusive).
        max_hour: Maximum 1-based hour of day (inclusive).
        target_share: Expected fraction of total annual H+C volume.
        tol: Maximum allowed relative difference (unscaled by relaxation factor).
    """

    label: str
    min_hour: int
    max_hour: int
    target_share: float
    tol: float


@dataclass(frozen=True)
class GlobalCheckSpec:
    """Global statistical check specifications across all combined events.

    Attributes:
        total_daily_volume_tol: Base relative tolerance on total H+C daily volume (0.03).
        total_daily_volume_rel_multiplier: Multiplier on relaxation factor (2.0).
        dec31_serial_threshold: Excel serial date threshold for Dec 31 check (39447.0).
        dec31_min_hot_flow_sum_gpm: Minimum required sum of hot flow rates after threshold (0.01).
        four_hour_bins: Tuple of six 4-hour bin check specifications.
    """

    total_daily_volume_tol: float
    total_daily_volume_rel_multiplier: float
    dec31_serial_threshold: float
    dec31_min_hot_flow_sum_gpm: float
    four_hour_bins: tuple[FourHourBinSpec, ...]


@dataclass(frozen=True)
class CheckMetric:
    """Single evaluated statistical check metric from the 'All Events' worksheet.

    Attributes:
        category: Category or end-use name (e.g., 'sink', 'shower', 'global').
        name: Metric name (e.g., 'avg_flow', '4am-8am').
        input_target: Expected input parameter or threshold value.
        output_value: Realized sample statistic from generated schedule.
        relative_diff: Realized relative difference (or raw value for threshold checks).
        tolerance: Effective criterion limit after applying relaxation factor.
        passed: True if the metric satisfies the criterion.
    """

    category: str
    name: str
    input_target: float
    output_value: float
    relative_diff: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class CheckReport:
    """Summary of all statistical checks for a generated annual event schedule.

    Attributes:
        passed: True if all end-use and global checks passed.
        error_count: Total number of failed checks (matches 'All Events!BA59').
        iterations: Number of rejection loop iterations taken.
        metrics: Tuple of all evaluated CheckMetric objects.
    """

    passed: bool
    error_count: int
    iterations: int
    metrics: tuple[CheckMetric, ...]


@dataclass(frozen=True)
class EventScheduleResult:
    """Final output of the DHW Event Schedule Generator.

    Attributes:
        config: Input GeneratorConfig used for this run.
        mains: Calculated MainsTemperatureSchedule for the selected climate location.
        events_df: DataFrame of post-processed annual DHW events sorted by start time.
        avg_daily_draw_total_gal: Realized average daily total (H+C) draw in gal/day.
        avg_daily_draw_hot_gal: Realized average daily hot-only draw in gal/day.
        avg_daily_draw_cold_gal: Realized average daily cold-only draw in gal/day.
        check_report: Statistical check report from the final accepted iteration.
    """

    config: GeneratorConfig
    mains: MainsTemperatureSchedule
    events_df: pd.DataFrame
    avg_daily_draw_total_gal: float
    avg_daily_draw_hot_gal: float
    avg_daily_draw_cold_gal: float
    check_report: CheckReport

    def to_user_inputs_dataframe(self) -> pd.DataFrame:
        """Format schedule columns to match 'User Inputs' columns D through I.

        Returns:
            DataFrame with exact spreadsheet headers:
            ['Start Time', 'Duration (sec)', 'Fixture',
             'Flow Rate Hot & Cold (gpm)', 'Flow Rate Hot Only (gpm)',
             'Flow Rate Cold Only (gpm)'].
        """
        return pd.DataFrame(
            {
                "Start Time": self.events_df["start_time"],
                "Duration (sec)": self.events_df["duration_sec"],
                "Fixture": self.events_df["fixture"],
                "Flow Rate Hot & Cold (gpm)": self.events_df["flow_rate_total_gpm"],
                "Flow Rate Hot Only (gpm)": self.events_df["flow_rate_hot_gpm"],
                "Flow Rate Cold Only (gpm)": self.events_df["flow_rate_cold_gpm"],
            }
        )

    def to_csv(self, path: Path | str, excel_headers: bool = False) -> None:
        """Write the generated event schedule to a CSV file.

        Args:
            path: Output file path.
            excel_headers: If True, use the 'User Inputs' column names; otherwise write
                the full snake_case DataFrame including 'start_time_excel', 'end_use',
                and 'load_id'.
        """
        target = Path(path)
        df = self.to_user_inputs_dataframe() if excel_headers else self.events_df
        with target.open("w", newline="", encoding="utf-8") as f:
            df.to_csv(f, index=False)

    def to_timeseries(self, timestep_sec: int = 300) -> pd.DataFrame:
        """Aggregate overlapping events into a regular fixed-step time series.

        Uses exact interval-overlap integration so total hot, cold, and combined
        water volumes are conserved across the simulation window.

        Args:
            timestep_sec: Regular grid spacing in seconds (default 300s = 5 minutes).

        Returns:
            DataFrame with columns:
            ['timestamp', 'flow_rate_total_gpm', 'flow_rate_hot_gpm',
             'flow_rate_cold_gpm', 'hot_volume_gal', 'total_volume_gal',
             'mains_temp_f'].
        """
        return resample_schedule_to_timeseries(self, timestep_sec=timestep_sec)

    def appliance_start_times(
        self,
        devices: tuple[str, ...] = ("cw", "dw", "dryer"),
    ) -> pd.DataFrame:
        """Collapse multi-draw appliance cycles into one row per appliance load.

        Args:
            devices: Tuple of end-use / device identifiers to include
                (default: ('cw', 'dw', 'dryer')).

        Returns:
            DataFrame with columns:
            ['load_id', 'device', 'start_time', 'end_time',
             'duration_sec', 'hot_volume_gal'].
        """
        return extract_appliance_start_times(self, devices=devices)


def resample_schedule_to_timeseries(
    result: EventScheduleResult,
    timestep_sec: int = 300,
) -> pd.DataFrame:
    """Aggregate an EventScheduleResult onto a regular fixed-step time grid.

    Args:
        result: Generated EventScheduleResult instance.
        timestep_sec: Grid timestep in seconds (default 300s = 5 minutes).

    Returns:
        DataFrame with columns ['timestamp', 'flow_rate_total_gpm',
        'flow_rate_hot_gpm', 'flow_rate_cold_gpm', 'hot_volume_gal',
        'total_volume_gal', 'mains_temp_f'].

    Raises:
        ValueError: If timestep_sec is not positive.
    """
    if timestep_sec <= 0:
        raise ValueError(f"timestep_sec must be positive, got {timestep_sec}")

    start_day = result.config.start_day
    num_days = (
        (YEAR_DAYS - start_day + 1)
        if result.config.num_days is None
        else result.config.num_days
    )
    grid_start = pd.Timestamp("1899-12-30") + pd.Timedelta(
        days=EXCEL_BASE_DATE_SERIAL + start_day - 1
    )
    total_sec = num_days * 86400
    n_steps = math.ceil(total_sec / timestep_sec)
    grid_end_sec = float(n_steps * timestep_sec)
    dt = float(timestep_sec)
    dt_min = dt / 60.0

    timestamps = pd.date_range(
        start=grid_start,
        periods=n_steps,
        freq=pd.Timedelta(seconds=timestep_sec),
    )

    hot_vol = np.zeros(n_steps, dtype=np.float64)
    total_vol = np.zeros(n_steps, dtype=np.float64)
    cold_vol = np.zeros(n_steps, dtype=np.float64)

    df = result.events_df
    if not df.empty:
        t0 = (df["start_time"] - grid_start).dt.total_seconds().to_numpy(dtype=np.float64)
        dur = df["duration_sec"].to_numpy(dtype=np.float64)
        t1 = t0 + dur
        f_tot = df["flow_rate_total_gpm"].to_numpy(dtype=np.float64)
        f_hot = df["flow_rate_hot_gpm"].to_numpy(dtype=np.float64)
        f_cold = df["flow_rate_cold_gpm"].to_numpy(dtype=np.float64)

        # Clip event intervals to the grid window and keep events with positive overlap and flow
        c0 = np.maximum(t0, 0.0)
        c1 = np.minimum(t1, grid_end_sec)
        active = (c1 > c0) & ((f_tot > 0.0) | (f_hot > 0.0) | (f_cold > 0.0))

        if np.any(active):
            c0 = c0[active]
            c1 = c1[active]
            f_tot = f_tot[active]
            f_hot = f_hot[active]
            f_cold = f_cold[active]

            k_start = np.floor(c0 / dt).astype(np.int64)
            k_end = np.floor(np.maximum(c1 - 1e-9, c0) / dt).astype(np.int64)
            k_start = np.clip(k_start, 0, n_steps - 1)
            k_end = np.clip(k_end, 0, n_steps - 1)

            single = k_start == k_end
            if np.any(single):
                ks = k_start[single]
                ov_min = (c1[single] - c0[single]) / 60.0
                np.add.at(total_vol, ks, ov_min * f_tot[single])
                np.add.at(hot_vol, ks, ov_min * f_hot[single])
                np.add.at(cold_vol, ks, ov_min * f_cold[single])

            multi = ~single
            if np.any(multi):
                ks = k_start[multi]
                ke = k_end[multi]
                ft = f_tot[multi]
                fh = f_hot[multi]
                fc = f_cold[multi]

                ov_first_min = ((ks + 1).astype(np.float64) * dt - c0[multi]) / 60.0
                np.add.at(total_vol, ks, ov_first_min * ft)
                np.add.at(hot_vol, ks, ov_first_min * fh)
                np.add.at(cold_vol, ks, ov_first_min * fc)

                ov_last_min = (c1[multi] - ke.astype(np.float64) * dt) / 60.0
                np.add.at(total_vol, ke, ov_last_min * ft)
                np.add.at(hot_vol, ke, ov_last_min * fh)
                np.add.at(cold_vol, ke, ov_last_min * fc)

                has_mid = ke > (ks + 1)
                if np.any(has_mid):
                    mid_start = ks[has_mid] + 1
                    mid_end = ke[has_mid]
                    diff_tot = np.zeros(n_steps + 1, dtype=np.float64)
                    diff_hot = np.zeros(n_steps + 1, dtype=np.float64)
                    diff_cold = np.zeros(n_steps + 1, dtype=np.float64)

                    np.add.at(diff_tot, mid_start, dt_min * ft[has_mid])
                    np.add.at(diff_tot, mid_end, -dt_min * ft[has_mid])
                    np.add.at(diff_hot, mid_start, dt_min * fh[has_mid])
                    np.add.at(diff_hot, mid_end, -dt_min * fh[has_mid])
                    np.add.at(diff_cold, mid_start, dt_min * fc[has_mid])
                    np.add.at(diff_cold, mid_end, -dt_min * fc[has_mid])

                    total_vol += np.cumsum(diff_tot[:-1])
                    hot_vol += np.cumsum(diff_hot[:-1])
                    cold_vol += np.cumsum(diff_cold[:-1])

    daily_mains = np.asarray(result.mains.daily_mains_f, dtype=np.float64)
    day_offsets = (np.arange(n_steps, dtype=np.int64) * timestep_sec) // 86400
    day_indices = np.clip((start_day - 1) + day_offsets, 0, len(daily_mains) - 1)
    mains_temp_f = daily_mains[day_indices]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "flow_rate_total_gpm": total_vol / dt_min,
            "flow_rate_hot_gpm": hot_vol / dt_min,
            "flow_rate_cold_gpm": cold_vol / dt_min,
            "hot_volume_gal": hot_vol,
            "total_volume_gal": total_vol,
            "mains_temp_f": mains_temp_f,
        }
    )


def extract_appliance_start_times(
    result: EventScheduleResult,
    devices: tuple[str, ...] = ("cw", "dw", "dryer"),
) -> pd.DataFrame:
    """Collapse multi-draw appliance cycles into one row per appliance load.

    Args:
        result: Generated EventScheduleResult instance.
        devices: Tuple of device/end-use names to include (default: ('cw', 'dw', 'dryer')).

    Returns:
        DataFrame with columns ['load_id', 'device', 'start_time', 'end_time',
        'duration_sec', 'hot_volume_gal'], sorted by start_time ascending.
    """
    columns = ["load_id", "device", "start_time", "end_time", "duration_sec", "hot_volume_gal"]
    df = result.events_df
    if df.empty or not devices:
        return pd.DataFrame(columns=columns)

    device_set = {str(d) for d in devices}
    filtered = df[df["end_use"].isin(device_set)]
    if filtered.empty:
        return pd.DataFrame(columns=columns)

    work = pd.DataFrame(
        {
            "load_id": filtered["load_id"],
            "device": filtered["end_use"],
            "start_time": filtered["start_time"],
            "end_time": filtered["start_time"]
            + pd.to_timedelta(filtered["duration_sec"], unit="s"),
            "hot_volume_gal": (filtered["duration_sec"].astype(np.float64) / 60.0)
            * filtered["flow_rate_hot_gpm"].astype(np.float64),
        }
    )

    grouped = (
        work.groupby(["load_id", "device"], as_index=False, sort=False)
        .agg(
            start_time=("start_time", "min"),
            end_time=("end_time", "max"),
            hot_volume_gal=("hot_volume_gal", "sum"),
        )
        .sort_values("start_time", kind="mergesort")
        .reset_index(drop=True)
    )
    grouped["duration_sec"] = (
        (grouped["end_time"] - grouped["start_time"]).dt.total_seconds().round().astype(np.int64)
    )
    return grouped[columns]

