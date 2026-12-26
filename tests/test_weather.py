"""Unit tests for TMY3 weather lookup and Building America daily mains calculations."""

import pytest

from dhw_event_gen.data_loader import load_reference_data
from dhw_event_gen.weather import calculate_mains_temperature_schedule, get_weather_site


def test_tmy3_station_count_and_denver_lookup() -> None:
    """Verify all 1,011 TMY3 stations are loaded and Denver values match 'Weather Data'."""
    ref_data = load_reference_data()
    assert len(ref_data.weather_sites) == 1011

    denver = get_weather_site("Denver Intl AP, CO", ref_data=ref_data)
    assert denver.city == "Denver Intl AP"
    assert denver.state == "CO"
    assert denver.elevation_ft == pytest.approx(5412.0)
    assert denver.hdd65f == pytest.approx(5664.2)
    assert denver.cdd65f == pytest.approx(984.2)
    assert denver.annual_temp_f == pytest.approx(51.562794657259772, rel=1e-12)


def test_unknown_weather_site_raises_key_error() -> None:
    """Verify requesting a nonexistent TMY3 location raises KeyError."""
    with pytest.raises(KeyError, match="Unknown TMY3 climate location"):
        get_weather_site("Nonexistent City, ZZ")


def test_denver_mains_temperature_matches_spreadsheet() -> None:
    """Verify Denver mains schedule matches 'Weather Inputs' and 'Daily Mains' cells."""
    mains = calculate_mains_temperature_schedule("Denver Intl AP, CO")

    # 'Weather Inputs' cells B22..B26 and I26
    assert mains.annual_avg_ambient_f == pytest.approx(51.562794657259772, rel=1e-12)
    assert mains.t_offset_f == pytest.approx(6.0, rel=1e-12)
    assert mains.ratio == pytest.approx(0.47562794657259777, rel=1e-12)
    assert mains.lag_days == pytest.approx(27.437205342740228, rel=1e-12)
    assert mains.delta_t_ambient_max_f == pytest.approx(20.880000344663856, rel=1e-12)
    assert mains.annual_avg_mains_f == pytest.approx(57.721944384767049, rel=1e-12)

    # 'Daily Mains' cells B2..B5 (days 1..4)
    assert len(mains.daily_mains_f) == 365
    assert mains.daily_mains_f[0] == pytest.approx(50.051461202513785, rel=1e-12)
    assert mains.daily_mains_f[1] == pytest.approx(49.940777910323021, rel=1e-12)
    assert mains.daily_mains_f[2] == pytest.approx(49.832351806199853, rel=1e-12)
    assert mains.daily_mains_f[3] == pytest.approx(49.726214999508073, rel=1e-12)
