"""Unit tests for the dhw-event-gen command-line interface."""

import json
from pathlib import Path

import pandas as pd
import pytest

from dhw_event_gen.cli import main


def test_cli_list_locations_filtered_by_state(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify --list-locations --state CO prints Colorado TMY3 stations."""
    rc = main(["--list-locations", "--state", "CO"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Denver Intl AP, CO" in captured.out
    assert "Boulder, CO" not in captured.out  # Not a TMY3 station name


def test_cli_generates_csv_and_report_json(tmp_path: Path) -> None:
    """Verify CLI generates CSV with Excel headers and JSON statistical report."""
    csv_path = tmp_path / "schedule.csv"
    report_path = tmp_path / "report.json"

    rc = main(
        [
            "--bedrooms",
            "3",
            "--location",
            "Denver Intl AP, CO",
            "--timestep",
            "6",
            "--seed",
            "42",
            "--excel-headers",
            "--output",
            str(csv_path),
            "--report-json",
            str(report_path),
        ]
    )
    assert rc == 0
    assert csv_path.is_file()
    assert report_path.is_file()

    df = pd.read_csv(csv_path)
    assert list(df.columns) == [
        "Start Time",
        "Duration (sec)",
        "Fixture",
        "Flow Rate Hot & Cold (gpm)",
        "Flow Rate Hot Only (gpm)",
        "Flow Rate Cold Only (gpm)",
    ]
    assert len(df) > 10000

    with report_path.open("r", encoding="utf-8") as f:
        report_data = json.load(f)
    assert report_data["check_report"]["passed"] is True
    assert report_data["check_report"]["error_count"] == 0


def test_cli_returns_nonzero_on_invalid_input() -> None:
    """Verify CLI returns exit code 1 when given invalid parameters."""
    rc = main(["--bedrooms", "9"])
    assert rc == 1
    assert main(["--devices", "invalid_device"]) == 1


def test_cli_devices_dryer_window_and_resample_csv(tmp_path: Path) -> None:
    """Verify --devices, --include-dryer, --start-day, --num-days, and --resample-csv."""
    events_csv = tmp_path / "events.csv"
    resample_csv = tmp_path / "timeseries_5min.csv"
    report_path = tmp_path / "report.json"

    rc = main(
        [
            "--bedrooms",
            "3",
            "--seed",
            "42",
            "--devices",
            "cw,dw,dryer",
            "--include-dryer",
            "--start-day",
            "180",
            "--num-days",
            "7",
            "--output",
            str(events_csv),
            "--resample-csv",
            str(resample_csv),
            "--report-json",
            str(report_path),
        ]
    )
    assert rc == 0
    assert events_csv.is_file()
    assert resample_csv.is_file()
    assert report_path.is_file()

    ev_df = pd.read_csv(events_csv)
    assert "load_id" in ev_df.columns
    assert set(ev_df["end_use"].unique()).issubset({"cw", "dw", "dryer"})

    ts_df = pd.read_csv(resample_csv)
    assert len(ts_df) == 7 * 288
    assert list(ts_df.columns) == [
        "timestamp",
        "flow_rate_total_gpm",
        "flow_rate_hot_gpm",
        "flow_rate_cold_gpm",
        "hot_volume_gal",
        "total_volume_gal",
        "mains_temp_f",
    ]

    with report_path.open("r", encoding="utf-8") as f:
        report_data = json.load(f)
    assert report_data["config"]["include_dryer"] is True
    assert report_data["config"]["start_day"] == 180
    assert report_data["config"]["num_days"] == 7
    assert report_data["config"]["include_end_uses"] == ["cw", "dw", "dryer"]
