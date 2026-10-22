"""Domestic Hot Water (DHW) Event Schedule Generator package."""

from dhw_event_gen.data_loader import ReferenceData, load_reference_data
from dhw_event_gen.generator import (
    compute_clusters_per_year,
    compute_desired_daily_volume,
    generate_event_schedule,
)
from dhw_event_gen.models import (
    CheckMetric,
    CheckReport,
    EndUse,
    EventScheduleResult,
    GeneratorConfig,
    MainsTemperatureSchedule,
    WeatherSite,
)
from dhw_event_gen.weather import calculate_mains_temperature_schedule, get_weather_site

__all__ = [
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
    "generate_event_schedule",
    "get_weather_site",
    "load_reference_data",
]

__version__ = "0.1.0"
