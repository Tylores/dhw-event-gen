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
