"""Immutable domain models and configuration dataclasses for DHW event generation."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pandas as pd


class EndUse(StrEnum):
    """Enumeration of the five residential domestic hot water end-use categories."""

    SHOWER = "shower"
    SINK = "sink"
    CW = "cw"
    DW = "dw"
    BATH = "bath"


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
    """

    bedrooms: int = 3
    tank_temp_f: float = 130.0
    mixed_temp_f: float = 110.0
    climate_location: str = "Denver Intl AP, CO"
    timestep_sec: int = 6
    relaxation_factor: float = 1.0
    seed: int | None = None
    max_iterations: int = 10000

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
                the full snake_case DataFrame including 'start_time_excel' and 'end_use'.
        """
        target = Path(path)
        df = self.to_user_inputs_dataframe() if excel_headers else self.events_df
        with target.open("w", newline="", encoding="utf-8") as f:
            df.to_csv(f, index=False)
