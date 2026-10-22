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
from dhw_event_gen.models import GeneratorConfig

logger = logging.getLogger(__name__)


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
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output CSV path for the generated annual schedule.",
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
        config = GeneratorConfig(
            bedrooms=args.bedrooms,
            tank_temp_f=args.tank_temp,
            mixed_temp_f=args.mixed_temp,
            climate_location=args.location,
            timestep_sec=args.timestep,
            relaxation_factor=args.relaxation_factor,
            seed=args.seed,
            max_iterations=args.max_iterations,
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
