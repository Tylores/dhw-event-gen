"""TMY3 weather site lookup and Building America daily mains water temperature calculator."""

import math

from dhw_event_gen.data_loader import ReferenceData, load_reference_data
from dhw_event_gen.models import MainsTemperatureSchedule, WeatherSite

DAYS_IN_MONTH: tuple[int, ...] = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
T_OFFSET_F: float = 6.0
T_MAINS_MIN_F: float = 32.0


def get_weather_site(
    climate_location: str,
    ref_data: ReferenceData | None = None,
) -> WeatherSite:
    """Look up a TMY3 weather station by its 'StateAndCity' name.

    Args:
        climate_location: Station identifier (e.g., 'Denver Intl AP, CO').
        ref_data: Optional preloaded ReferenceData instance.

    Returns:
        Matching WeatherSite record.

    Raises:
        KeyError: If the requested climate_location does not exist in TMY3 data.
    """
    data = ref_data if ref_data is not None else load_reference_data()
    if climate_location not in data.weather_sites:
        raise KeyError(
            f"Unknown TMY3 climate location: {climate_location!r}. "
            f"Total available locations: {len(data.weather_sites)}."
        )
    return data.weather_sites[climate_location]


def calculate_mains_temperature_schedule(
    climate_location: str,
    ref_data: ReferenceData | None = None,
) -> MainsTemperatureSchedule:
    """Compute the 365-day Building America mains water temperature schedule.

    Replicates the exact equations in the 'Weather Inputs' and 'Daily Mains'
    worksheets of DHW_event_generator_2013.03.07.xlsm.

    Args:
        climate_location: TMY3 station name (e.g., 'Denver Intl AP, CO').
        ref_data: Optional preloaded ReferenceData instance.

    Returns:
        Populated MainsTemperatureSchedule with annual average and 365 daily temperatures.
    """
    site = get_weather_site(climate_location, ref_data=ref_data)
    t_amb_avg = site.annual_temp_f
    ratio = 0.4 + 0.01 * (t_amb_avg - 44.0)
    lag = 35.0 - 1.0 * (t_amb_avg - 44.0)
    delta_t_max = (max(site.monthly_temps_f) - min(site.monthly_temps_f)) / 2.0

    # Monthly T_mains and degree-day weighted annual average ('Weather Inputs!I14:M26')
    degree_days_total = 0.0
    for month_idx, days_in_m in enumerate(DAYS_IN_MONTH, start=1):
        angle_deg = (0.986 * (month_idx * 30 - 15) - 15.0 - lag) - 90.0
        t_month = max(
            t_amb_avg + T_OFFSET_F + ratio * delta_t_max * math.sin(math.radians(angle_deg)),
            T_MAINS_MIN_F,
        )
        degree_days_total += t_month * days_in_m
    annual_avg_mains_f = degree_days_total / 365.0

    # Daily T_mains for days 1..365 ('Daily Mains!B2:B366')
    daily_temps: list[float] = []
    for day_num in range(1, 366):
        angle_deg = 0.986 * (day_num - 15.0 - lag) - 90.0
        t_day = max(
            t_amb_avg + T_OFFSET_F + ratio * delta_t_max * math.sin(math.radians(angle_deg)),
            T_MAINS_MIN_F,
        )
        daily_temps.append(t_day)

    return MainsTemperatureSchedule(
        site=site,
        annual_avg_ambient_f=t_amb_avg,
        t_offset_f=T_OFFSET_F,
        ratio=ratio,
        lag_days=lag,
        delta_t_ambient_max_f=delta_t_max,
        annual_avg_mains_f=annual_avg_mains_f,
        daily_mains_f=tuple(daily_temps),
    )
