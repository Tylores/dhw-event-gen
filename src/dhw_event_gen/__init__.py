"""Domestic Hot Water (DHW) Event Schedule Generator package."""

from dhw_event_gen.data_loader import ReferenceData, load_reference_data
from dhw_event_gen.generator import (
    compute_clusters_per_year,
    compute_desired_daily_volume,
    generate_event_schedule,
    generate_fleet,
)
from dhw_event_gen.models import (
    WATER_END_USES,
    CheckMetric,
    CheckReport,
    EndUse,
    EventScheduleResult,
    GeneratorConfig,
    MainsTemperatureSchedule,
    WeatherSite,
    extract_appliance_start_times,
    resample_schedule_to_timeseries,
)
from dhw_event_gen.weather import calculate_mains_temperature_schedule, get_weather_site

__all__ = [
    "WATER_END_USES",
    "CheckMetric",
    "CheckReport",
    "EndUse",
    "EventScheduleResult",
    "GeneratorConfig",
    "MainsTemperatureSchedule",
    "ReferenceData",
    "WeatherSite",
    "calculate_mains_temperature_schedule",
    "compute_clusters_per_year",
    "compute_desired_daily_volume",
    "extract_appliance_start_times",
    "generate_event_schedule",
    "generate_fleet",
    "get_weather_site",
    "load_reference_data",
    "resample_schedule_to_timeseries",
]

__version__ = "0.1.0"
