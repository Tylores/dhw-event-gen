"""Extract reference datasets from a user-supplied DHW_event_generator_2013.03.07.xlsm workbook.

The original Excel workbook is distributed by the U.S. Department of Energy
Building America Program at:
https://www.energy.gov/cmei/buildings/building-america-analysis-spreadsheets
"""

import argparse
import csv
import json
import logging
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

DEFAULT_DATA_DIR = (
    Path(__file__).resolve().parent.parent / "src" / "dhw_event_gen" / "data"
)


def _col_letters(cell_ref: str) -> str:
    """Return alphabetic column prefix from an Excel cell reference (e.g., 'AB12' -> 'AB').

    Args:
        cell_ref: Excel cell reference string.

    Returns:
        Uppercase column letters.
    """
    return "".join(ch for ch in cell_ref if ch.isalpha())


def _load_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    """Load shared strings table from an OpenXML workbook archive.

    Args:
        zf: Open ZipFile handle for the .xlsm workbook.

    Returns:
        List of shared strings indexed by string ID.
    """
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for si in root:
        parts = [t.text or "" for t in si.iter(f"{NS}t")]
        strings.append("".join(parts))
    return strings


def _load_sheet_targets(zf: zipfile.ZipFile) -> dict[str, str]:
    """Map worksheet display names to internal zip member paths.

    Args:
        zf: Open ZipFile handle for the .xlsm workbook.

    Returns:
        Dictionary mapping sheet name to zip path (e.g., 'xl/worksheets/sheet4.xml').
    """
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rel_map = {r.attrib["Id"]: f"xl/{r.attrib['Target']}" for r in rels}
    sheet_targets: dict[str, str] = {}
    for sheet in wb.iter(f"{NS}sheet"):
        rid = sheet.attrib[f"{REL_NS}id"]
        sheet_targets[sheet.attrib["name"]] = rel_map[rid]
    return sheet_targets


def _read_rows(
    zf: zipfile.ZipFile,
    sheet_path: str,
    shared_strings: list[str],
    max_row: int | None = None,
    keep_cols: set[str] | None = None,
) -> dict[int, dict[str, str]]:
    """Stream-parse rows from a worksheet XML file.

    Args:
        zf: Open ZipFile handle for the .xlsm workbook.
        sheet_path: Zip member path of the worksheet XML.
        shared_strings: Shared strings list.
        max_row: Optional maximum 1-based row number to parse.
        keep_cols: Optional set of column letters to retain.

    Returns:
        Mapping of 1-based row index to a dictionary of column letter -> string value.
    """
    rows: dict[int, dict[str, str]] = {}
    with zf.open(sheet_path) as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag == f"{NS}row":
                r_idx = int(elem.attrib.get("r", "0"))
                if max_row is not None and r_idx > max_row:
                    elem.clear()
                    break
                row_data: dict[str, str] = {}
                for cell in elem.findall(f"{NS}c"):
                    ref = cell.attrib.get("r", "")
                    col = _col_letters(ref)
                    if keep_cols is not None and col not in keep_cols:
                        continue
                    ctype = cell.attrib.get("t", "")
                    v_elem = cell.find(f"{NS}v")
                    val = v_elem.text if v_elem is not None and v_elem.text is not None else ""
                    if ctype == "s" and val.isdigit():
                        val = shared_strings[int(val)]
                    if val != "":
                        row_data[col] = val
                if row_data:
                    rows[r_idx] = row_data
                elem.clear()
    return rows


def extract_weather_data(
    zf: zipfile.ZipFile,
    sheet_targets: dict[str, str],
    shared_strings: list[str],
    output_path: Path,
) -> int:
    """Extract the 1,011 TMY3 climate stations from 'Weather Data' to CSV.

    Args:
        zf: Open ZipFile handle.
        sheet_targets: Sheet name to zip member mapping.
        shared_strings: Shared strings table.
        output_path: Destination CSV path.

    Returns:
        Number of weather station records written.
    """
    cols = [
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
        "H",
        "I",
        "J",
        "K",
        "L",
        "M",
        "N",
        "O",
        "P",
        "Q",
        "R",
        "S",
    ]
    rows = _read_rows(
        zf,
        sheet_targets["Weather Data"],
        shared_strings,
        max_row=1015,
        keep_cols=set(cols),
    )
    header = [
        "state_and_city",
        "city",
        "state",
        "elevation_ft",
        "hdd65f",
        "cdd65f",
        "jan_temp_f",
        "feb_temp_f",
        "mar_temp_f",
        "apr_temp_f",
        "may_temp_f",
        "jun_temp_f",
        "jul_temp_f",
        "aug_temp_f",
        "sep_temp_f",
        "oct_temp_f",
        "nov_temp_f",
        "dec_temp_f",
        "annual_temp_f",
    ]
    count = 0
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        for r_idx in range(3, 1014):
            if r_idx not in rows:
                continue
            r = rows[r_idx]
            if "A" not in r:
                continue
            writer.writerow([r.get(c, "") for c in cols])
            count += 1
    return count


def extract_profiles_and_dartboard(
    zf: zipfile.ZipFile,
    sheet_targets: dict[str, str],
    shared_strings: list[str],
    hourly_path: Path,
    dartboard_path: Path,
) -> dict[str, dict[str, object]]:
    """Extract 24-hour profiles, 8,761-row dartboard CDFs, and start-time parameters.

    Args:
        zf: Open ZipFile handle.
        sheet_targets: Sheet name to zip member mapping.
        shared_strings: Shared strings table.
        hourly_path: Destination path for 24-hour daily profile CSV.
        dartboard_path: Destination path for 8,761-row cumulative probability CSV.

    Returns:
        Dictionary of start-time parameters per end use.
    """
    end_use_sheets = {
        "shower": ("Shower Start Times", "AJ"),
        "sink": ("Sink Start Times", "AO"),
        "cw": ("CW Start Times", "BB"),
        "dw": ("DW Start Times", "AK"),
        "bath": ("Bath Start Times", "AA"),
    }
    hourly_profiles: dict[str, list[str]] = {}
    dartboard_cdfs: dict[str, dict[int, str]] = {}
    start_params: dict[str, dict[str, object]] = {}

    for end_use, (sheet_name, prof_col) in end_use_sheets.items():
        keep = {"D", "G", "J", "K", "L", prof_col}
        rows = _read_rows(
            zf,
            sheet_targets[sheet_name],
            shared_strings,
            max_row=8762,
            keep_cols=keep,
        )
        hourly_profiles[end_use] = [rows[r][prof_col] for r in range(2, 26)]
        dartboard_cdfs[end_use] = {int(float(rows[r]["D"])): rows[r]["G"] for r in range(2, 8763)}

        # Extract cluster size probability table (rows 23..37)
        cluster_sizes: list[int] = []
        cluster_probs: list[float] = []
        cluster_cum_probs: list[float] = []
        for r in range(23, 38):
            if r in rows and "J" in rows[r] and "K" in rows[r] and "L" in rows[r]:
                cluster_sizes.append(int(float(rows[r]["J"])))
                cluster_probs.append(float(rows[r]["K"]))
                cluster_cum_probs.append(float(rows[r]["L"]))

        eu_info: dict[str, object] = {
            "base_clusters_per_year": float(rows[6]["K"]),
            "reference_daily_volume_gal": float(rows[6]["L"]),
            "max_clusters_5br": int(float(rows[5]["L"])),
            "non_vacation_multiplier": float(rows[8]["K"]),
            "weekday_multiplier_raw": float(rows[11]["K"]),
            "weekend_multiplier_raw": float(rows[14]["K"]),
            "weekday_multiplier_adj": float(rows[17]["K"]),
            "weekend_multiplier_adj": float(rows[20]["K"]),
            "avg_time_between_events_hrs": float(rows[41]["K"]),
            "cluster_size_values": cluster_sizes,
            "cluster_size_probabilities": cluster_probs,
            "cluster_size_cum_probabilities": cluster_cum_probs,
        }
        if end_use == "cw":
            load_event_sizes: list[int] = []
            load_event_probs: list[float] = []
            load_event_cum_probs: list[float] = []
            for r in range(44, 59):
                if r in rows and "J" in rows[r] and "K" in rows[r] and "L" in rows[r]:
                    load_event_sizes.append(int(float(rows[r]["J"])))
                    load_event_probs.append(float(rows[r]["K"]))
                    load_event_cum_probs.append(float(rows[r]["L"]))
            eu_info["avg_time_between_loads_hrs"] = float(rows[41]["K"])
            eu_info["avg_time_between_events_hrs"] = float(rows[62]["K"])
            eu_info["events_per_load_values"] = load_event_sizes
            eu_info["events_per_load_probabilities"] = load_event_probs
            eu_info["events_per_load_cum_probabilities"] = load_event_cum_probs

        start_params[end_use] = eu_info

    with hourly_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["hour", "shower", "sink", "cw", "dw", "bath"])
        for h_idx in range(24):
            writer.writerow(
                [
                    h_idx + 1,
                    hourly_profiles["shower"][h_idx],
                    hourly_profiles["sink"][h_idx],
                    hourly_profiles["cw"][h_idx],
                    hourly_profiles["dw"][h_idx],
                    hourly_profiles["bath"][h_idx],
                ]
            )

    with dartboard_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["hour_of_year", "shower", "sink", "cw", "dw", "bath"])
        for h_yr in range(1, 8762):
            writer.writerow(
                [
                    h_yr,
                    dartboard_cdfs["shower"][h_yr],
                    dartboard_cdfs["sink"][h_yr],
                    dartboard_cdfs["cw"][h_yr],
                    dartboard_cdfs["dw"][h_yr],
                    dartboard_cdfs["bath"][h_yr],
                ]
            )

    return start_params


def extract_cw_duration_distribution(
    zf: zipfile.ZipFile,
    sheet_targets: dict[str, str],
    shared_strings: list[str],
    output_path: Path,
) -> None:
    """Extract the 68-bin empirical CW duration distribution from 'CW Event Characteristics'.

    Args:
        zf: Open ZipFile handle.
        sheet_targets: Sheet name to zip member mapping.
        shared_strings: Shared strings table.
        output_path: Destination CSV path.
    """
    rows = _read_rows(
        zf,
        sheet_targets["CW Event Characteristics"],
        shared_strings,
        max_row=70,
        keep_cols={"S", "T", "U", "V"},
    )
    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["bin_multiplier", "frequency", "probability", "cum_prob"])
        for r_idx in range(2, 70):
            r = rows[r_idx]
            writer.writerow([r["S"], r["T"], r["U"], r["V"]])


def build_model_parameters(
    start_params: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    """Write model_parameters.json with all end-use distributions and check criteria.

    Args:
        start_params: Extracted start-time parameters per end use.
        output_path: Destination JSON path.
    """
    # Enrich each end use with volume formula coefficients, duration/flow distributions,
    # fixture probabilities, and statistical check tolerances from All Events.
    end_uses: dict[str, dict[str, object]] = {
        "shower": {
            **start_params["shower"],
            "daily_volume_intercept": 14.0,
            "daily_volume_slope_per_br": 4.67,
            "cluster_count_scale": 0.95,
            "is_mixed_water": True,
            "duration_dist": {
                "type": "lognormal",
                "mean_min": 7.81,
                "std_min": 3.52,
            },
            "flow_dist": {
                "type": "normal",
                "mean_gpm": 2.25,
                "std_gpm": 0.68,
                "check_std_gpm": 0.68,
                "min_gpm": 0.1,
                "max_gpm": 4.4,
            },
            "fixtures": [
                {"name": "Shower 1", "probability": 0.75},
                {"name": "Shower 2", "probability": 0.25},
            ],
            "checks": {
                "avg_flow_tol": 0.05,
                "std_flow_tol": 0.15,
                "avg_duration_tol": 0.05,
                "std_duration_tol": 0.15,
                "weekend_weekday_ratio_target": start_params["shower"]["weekend_multiplier_adj"],
                "weekend_weekday_tol": 0.30,
                "daily_volume_tol": 0.05,
                "daily_volume_rel_multiplier": 2.0,
                "max_duration_limit_min": 45.0,
                "weekend_check_row_limit": 899,
            },
        },
        "sink": {
            **start_params["sink"],
            "daily_volume_intercept": 12.5,
            "daily_volume_slope_per_br": 4.16667,
            "cluster_count_scale": 1.0,
            "is_mixed_water": True,
            "duration_dist": {
                "type": "shifted_exponential",
                "mean_min": 0.619,
                "std_min": 0.672234,
                "shift_min": 0.05,
            },
            "flow_dist": {
                "type": "normal",
                "mean_gpm": 1.142,
                "std_gpm": 0.61,
                "check_std_gpm": 0.56977065909310398,
                "min_gpm": 0.05,
                "max_gpm": 2.23,
            },
            "fixtures": [
                {"name": "Kitchen Sink", "probability": 0.70},
                {"name": "Sink 2", "probability": 0.10},
                {"name": "Sink 3", "probability": 0.10},
                {"name": "Sink 4", "probability": 0.10},
            ],
            "checks": {
                "avg_flow_tol": 0.03,
                "std_flow_tol": 0.10,
                "avg_duration_tol": 0.03,
                "std_duration_tol": 0.10,
                "weekend_weekday_ratio_target": start_params["sink"]["weekend_multiplier_raw"],
                "weekend_weekday_tol": 0.30,
                "daily_volume_tol": 0.05,
                "daily_volume_rel_multiplier": 2.0,
                "max_duration_limit_min": 10.0,
                "weekend_check_row_limit": 149999,
            },
        },
        "cw": {
            **start_params["cw"],
            "daily_volume_intercept": 2.35,
            "daily_volume_slope_per_br": 0.78,
            "cluster_count_scale": 1.0,
            "is_mixed_water": False,
            "duration_dist": {
                "type": "discrete_empirical",
                "mean_min": 0.96,
                "std_min": 0.51,
            },
            "flow_dist": {
                "type": "normal",
                "mean_gpm": 2.20,
                "std_gpm": 0.62,
                "check_std_gpm": 0.62,
                "min_gpm": 0.1,
                "max_gpm": 4.3,
            },
            "fixtures": [
                {"name": "CW", "probability": 1.0},
            ],
            "checks": {
                "avg_flow_tol": 0.05,
                "std_flow_tol": 0.15,
                "avg_duration_tol": 0.05,
                "std_duration_tol": 0.15,
                "weekend_weekday_ratio_target": start_params["cw"]["weekend_multiplier_raw"],
                "weekend_weekday_tol": 0.30,
                "daily_volume_tol": 0.05,
                "daily_volume_rel_multiplier": 2.0,
                "max_duration_limit_min": 30.0,
                "weekend_check_row_limit": 899,
            },
        },
        "dw": {
            **start_params["dw"],
            "daily_volume_intercept": 2.26,
            "daily_volume_slope_per_br": 0.75,
            "cluster_count_scale": 1.0,
            "is_mixed_water": False,
            "duration_dist": {
                "type": "lognormal",
                "mean_min": 1.38,
                "std_min": 0.37,
            },
            "flow_dist": {
                "type": "normal",
                "mean_gpm": 1.39,
                "std_gpm": 0.20,
                "check_std_gpm": 0.20,
                "min_gpm": 0.1,
                "max_gpm": 2.68,
            },
            "fixtures": [
                {"name": "DW1", "probability": 1.0},
            ],
            "checks": {
                "avg_flow_tol": 0.05,
                "std_flow_tol": 0.15,
                "avg_duration_tol": 0.05,
                "std_duration_tol": 0.15,
                "weekend_weekday_ratio_target": start_params["dw"]["weekend_multiplier_raw"],
                "weekend_weekday_tol": 0.30,
                "daily_volume_tol": 0.05,
                "daily_volume_rel_multiplier": 2.0,
                "max_duration_limit_min": 10.0,
                "weekend_check_row_limit": 483,
            },
        },
        "bath": {
            **start_params["bath"],
            "daily_volume_intercept": 3.5,
            "daily_volume_slope_per_br": 1.1667,
            "cluster_count_scale": 1.0,
            "is_mixed_water": True,
            "duration_dist": {
                "type": "normal_nonnegative",
                "mean_min": 5.65,
                "std_min": 2.0905,
            },
            "flow_dist": {
                "type": "normal",
                "mean_gpm": 4.40,
                "std_gpm": 1.17,
                "check_std_gpm": 1.17,
                "min_gpm": 0.1,
                "max_gpm": 8.7,
            },
            "fixtures": [
                {"name": "Bath 1", "probability": 0.75},
                {"name": "Bath 2", "probability": 0.25},
            ],
            "checks": {
                "avg_flow_tol": 0.10,
                "std_flow_tol": 0.25,
                "avg_duration_tol": 0.10,
                "std_duration_tol": 0.25,
                "weekend_weekday_ratio_target": start_params["bath"]["weekend_multiplier_raw"],
                "weekend_weekday_tol": 0.50,
                "daily_volume_tol": 0.05,
                "daily_volume_rel_multiplier": 2.0,
                "max_duration_limit_min": 20.0,
                "weekend_check_row_limit": 899,
            },
        },
    }

    payload: dict[str, object] = {
        "excel_base_date_serial": 39083,
        "year_days": 365,
        "weekend_days_per_year": 104,
        "weekday_days_per_year": 261,
        "end_uses": end_uses,
        "global_checks": {
            "total_daily_volume_tol": 0.03,
            "total_daily_volume_rel_multiplier": 2.0,
            "dec31_serial_threshold": 39447.0,
            "dec31_min_hot_flow_sum_gpm": 0.01,
            "four_hour_bins": [
                {
                    "label": "12am-4am",
                    "min_hour": 1,
                    "max_hour": 4,
                    "target_share": 0.029898077873896693,
                    "tol": 0.10,
                },
                {
                    "label": "4am-8am",
                    "min_hour": 5,
                    "max_hour": 8,
                    "target_share": 0.18416862645987236,
                    "tol": 0.10,
                },
                {
                    "label": "8am-12pm",
                    "min_hour": 9,
                    "max_hour": 12,
                    "target_share": 0.25396056547091272,
                    "tol": 0.10,
                },
                {
                    "label": "12pm-4pm",
                    "min_hour": 13,
                    "max_hour": 16,
                    "target_share": 0.15043083992384265,
                    "tol": 0.10,
                },
                {
                    "label": "4pm-8pm",
                    "min_hour": 17,
                    "max_hour": 20,
                    "target_share": 0.2102222227160252,
                    "tol": 0.10,
                },
                {
                    "label": "8pm-12am",
                    "min_hour": 21,
                    "max_hour": 24,
                    "target_share": 0.17131966755545047,
                    "tol": 0.10,
                },
            ],
        },
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main(argv: list[str] | None = None) -> None:
    """Run the reference data extraction pipeline on a user-downloaded workbook."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description=(
            "Extract reference CSV/JSON datasets from a locally downloaded copy of "
            "DHW_event_generator_2013.03.07.xlsm (available from the DOE Building America "
            "Analysis Spreadsheets page)."
        )
    )
    parser.add_argument(
        "--xlsm",
        type=Path,
        required=True,
        help="Path to locally downloaded DHW_event_generator_2013.03.07.xlsm workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Destination directory for extracted datasets (default: {DEFAULT_DATA_DIR}).",
    )
    args = parser.parse_args(argv)

    xlsm_path: Path = args.xlsm
    output_dir: Path = args.output_dir
    if not xlsm_path.is_file():
        raise FileNotFoundError(
            f"Workbook not found: {xlsm_path}. Download DHW_event_generator_2013.03.07.xlsm "
            "from https://www.energy.gov/cmei/buildings/building-america-analysis-spreadsheets"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(xlsm_path, "r") as zf:
        shared_strings = _load_shared_strings(zf)
        sheet_targets = _load_sheet_targets(zf)

        weather_csv = output_dir / "tmy3_weather.csv"
        n_stations = extract_weather_data(zf, sheet_targets, shared_strings, weather_csv)
        logger.info("Extracted %d TMY3 weather stations to %s", n_stations, weather_csv)

        hourly_csv = output_dir / "hourly_profiles.csv"
        dartboard_csv = output_dir / "dartboard_cdf.csv"
        start_params = extract_profiles_and_dartboard(
            zf, sheet_targets, shared_strings, hourly_csv, dartboard_csv
        )
        logger.info("Extracted hourly profiles and 8,761-row dartboard CDFs to %s", dartboard_csv)

        cw_dur_csv = output_dir / "cw_duration_distribution.csv"
        extract_cw_duration_distribution(zf, sheet_targets, shared_strings, cw_dur_csv)
        logger.info("Extracted CW discrete duration distribution to %s", cw_dur_csv)

        params_json = output_dir / "model_parameters.json"
        build_model_parameters(start_params, params_json)
        logger.info("Wrote model parameters to %s", params_json)


if __name__ == "__main__":
    main()
