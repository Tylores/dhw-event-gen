"""Command-line interface for the NREL / Building America DHW Event Schedule Generator."""

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path

from dhw_event_gen.data_loader import load_reference_data
from dhw_event_gen.generator import generate_event_schedule
from dhw_event_gen.models import EndUse, GeneratorConfig

logger = logging.getLogger(__name__)


def _parse_devices_arg(devices_str: str | None) -> tuple[EndUse, ...] | None:
    """Parse comma-separated --devices flag into a tuple of EndUse values.

    Args:
        devices_str: Comma-separated device names (e.g., 'cw,dw,dryer'), or None.

    Returns:
        Tuple of EndUse enum members, or None if omitted.

    Raises:
        ValueError: If empty or contains an unrecognized device name.
    """
    if devices_str is None:
        return None
    raw_items = [item.strip().lower() for item in devices_str.split(",") if item.strip()]
    if not raw_items:
        raise ValueError("--devices must specify at least one end-use name")
    valid_names = ", ".join(eu.value for eu in EndUse)
    parsed: list[EndUse] = []
    for item in raw_items:
        try:
            eu = EndUse(item)
        except ValueError as err:
            raise ValueError(
                f"Unknown device '{item}' in --devices. Valid options: {valid_names}"
            ) from err
        if eu not in parsed:
            parsed.append(eu)
    return tuple(parsed)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="dhw-event-gen",
        description="Generate realistic residential Domestic Hot Water (DHW) event schedules.",
    )
    parser.add_argument(
        "-b",
        "--bedrooms",
        type=int,
        default=3,
        help="Number of bedrooms (1 to 6, default: 3).",
    )
    parser.add_argument(
        "-t",
        "--tank-temp",
        type=float,
        default=130.0,
        help="DHW tank supply temperature in degF (default: 130.0).",
    )
    parser.add_argument(
        "-m",
        "--mixed-temp",
        type=float,
        default=110.0,
        help="Shower, Sink, and Bath delivery temperature in degF (default: 110.0).",
    )
    parser.add_argument(
        "-l",
        "--location",
        type=str,
        default="Denver Intl AP, CO",
        help="TMY3 climate location name (default: 'Denver Intl AP, CO').",
    )
    parser.add_argument(
        "-dt",
        "--timestep",
        type=int,
        default=6,
        help="Simulation timestep in seconds (default: 6).",
    )
    parser.add_argument(
        "-r",
        "--relaxation-factor",
        type=float,
        default=1.0,
        help="Relaxation factor on statistical checks (default: 1.0).",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for deterministic schedule generation.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10000,
        help="Maximum rejection sampling iterations (default: 10000).",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default=None,
        help="Comma-separated end-use filter (e.g., 'cw,dw,dryer').",
    )
    parser.add_argument(
        "--include-dryer",
        action="store_true",
        help="Derive clothes dryer start events after each clothes washer load finishes.",
    )
    parser.add_argument(
        "--dryer-delay-min",
        type=float,
        default=10.0,
        help="Minutes between clothes washer load end and dryer start (default: 10.0).",
    )
    parser.add_argument(
        "--dryer-duration-min",
        type=float,
        default=45.0,
        help="Duration in minutes for each derived clothes dryer event (default: 45.0).",
    )
    parser.add_argument(
        "--start-day",
        type=int,
        default=1,
        help="1-based start day of year (1..365) for window slicing (default: 1).",
    )
    parser.add_argument(
        "--num-days",
        type=int,
        default=None,
        help="Optional number of days to retain starting at --start-day.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV path for the generated event schedule.",
    )
    parser.add_argument(
        "--resample-csv",
        type=Path,
        default=None,
        help="Optional CSV output path for regular fixed-step resampled time series.",
    )
    parser.add_argument(
        "--resample-timestep",
        type=int,
        default=300,
        help="Grid timestep in seconds for --resample-csv (default: 300 = 5 minutes).",
    )
    parser.add_argument(
        "--excel-headers",
        action="store_true",
        help="Use original Excel 'User Inputs' column headers in CSV output.",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional JSON output path for summary metrics and statistical check report.",
    )
    parser.add_argument(
        "--list-locations",
        action="store_true",
        help="List available TMY3 climate locations and exit.",
    )
    parser.add_argument(
        "--state",
        type=str,
        default=None,
        help="Filter TMY3 locations by 2-letter state code when using --list-locations.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `dhw-event-gen`.

    Args:
        argv: Optional list of command-line arguments.

    Returns:
        Exit status code (0 on success, non-zero on error).
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    ref_data = load_reference_data()

    if args.list_locations:
        state_filter = args.state.upper() if args.state is not None else None
        sites = [
            s
            for s in ref_data.weather_sites.values()
            if state_filter is None or s.state.upper() == state_filter
        ]
        for site in sorted(sites, key=lambda item: item.state_and_city):
            sys.stdout.write(
                f"{site.state_and_city} (Elev: {site.elevation_ft:.0f} ft, "
                f"Annual Avg Temp: {site.annual_temp_f:.1f} F)\n"
            )
        return 0

    try:
        include_end_uses = _parse_devices_arg(args.devices)
        config = GeneratorConfig(
            bedrooms=args.bedrooms,
            tank_temp_f=args.tank_temp,
            mixed_temp_f=args.mixed_temp,
            climate_location=args.location,
            timestep_sec=args.timestep,
            relaxation_factor=args.relaxation_factor,
            seed=args.seed,
            max_iterations=args.max_iterations,
            include_end_uses=include_end_uses,
            start_day=args.start_day,
            num_days=args.num_days,
            include_dryer=args.include_dryer,
            dryer_delay_min=args.dryer_delay_min,
            dryer_duration_min=args.dryer_duration_min,
        )
        t0 = time.perf_counter()
        result = generate_event_schedule(config=config, ref_data=ref_data)
        elapsed_sec = time.perf_counter() - t0
    except (ValueError, KeyError, RuntimeError) as err:
        logger.error("Failed to generate DHW schedule: %s", err)
        return 1

    logger.info(
        "Completed in %.3f s (%d iterations, %d events) | "
        "Avg Daily Draw (gal/day): Total=%.2f, Hot=%.2f, Cold=%.2f",
        elapsed_sec,
        result.check_report.iterations,
        len(result.events_df),
        result.avg_daily_draw_total_gal,
        result.avg_daily_draw_hot_gal,
        result.avg_daily_draw_cold_gal,
    )

    if args.output is not None:
        result.to_csv(args.output, excel_headers=args.excel_headers)
        logger.info("Wrote event schedule CSV to %s", args.output)

    if args.resample_csv is not None:
        try:
            ts_df = result.to_timeseries(timestep_sec=args.resample_timestep)
        except ValueError as err:
            logger.error("Failed to resample DHW schedule: %s", err)
            return 1
        with args.resample_csv.open("w", newline="", encoding="utf-8") as f:
            ts_df.to_csv(f, index=False)
        logger.info(
            "Wrote %ds resampled timeseries CSV to %s",
            args.resample_timestep,
            args.resample_csv,
        )

    if args.report_json is not None:
        report_payload = {
            "config": asdict(result.config),
            "climate": {
                "state_and_city": result.mains.site.state_and_city,
                "annual_avg_ambient_f": result.mains.annual_avg_ambient_f,
                "annual_avg_mains_f": result.mains.annual_avg_mains_f,
            },
            "summary": {
                "total_events": len(result.events_df),
                "avg_daily_draw_total_gal": result.avg_daily_draw_total_gal,
                "avg_daily_draw_hot_gal": result.avg_daily_draw_hot_gal,
                "avg_daily_draw_cold_gal": result.avg_daily_draw_cold_gal,
            },
            "check_report": asdict(result.check_report),
        }
        with args.report_json.open("w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2)
        logger.info("Wrote statistical check report JSON to %s", args.report_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
