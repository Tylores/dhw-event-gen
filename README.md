# dhw-event-gen

Independent open-source Python implementation of the **NREL / Building America Domestic Hot Water (DHW) Event Schedule Generator**, reimplementing the [U.S. DOE Building America DHW Event Schedule Generator](https://www.energy.gov/cmei/buildings/building-america-analysis-spreadsheets) (`DHW_event_generator_2013.03.07.xlsm`) and the methodology published in [Hendron, Burch, and Barker (SimBuild 2010, NREL/CP-550-47685)](https://www.energy.gov/sites/prod/files/2014/01/f6/47685.pdf).

> **Note:** This repository is an independent Python reimplementation and is not affiliated with, sponsored by, or endorsed by the U.S. Department of Energy (DOE) or the National Renewable Energy Laboratory (NREL). Neither the original Excel workbook nor the conference paper PDF is redistributed here; both are available directly from DOE via the links below.

## Features
- **2013 Spreadsheet Fidelity**: Replicates the 8,760-hour dartboard CDFs (including weekday/weekend adjustments and 14 vacation days), hierarchical event clustering (including two-level clothes washer load/cycle clustering), Box-Muller normal/log-normal and shifted-exponential distributions, TMY3 daily mains water temperature adjustments (Burch & Christensen, 2007), and the selective per-end-use + global rejection sampling loop (`generateallevents`).
- **Fast Vectorized Execution**: Generates and validates a year-long schedule (~15,000 events across 5 water end-use categories and 10 household fixtures) in milliseconds using NumPy.
- **Deterministic Reproducibility & Fleet Generation**: Supports RNG seeding (`--seed`) and fast multi-house fleet generation (`generate_fleet`) reusing cached reference data.
- **Load Tracking & Derived Clothes Dryer Events**: Preserves chronological `load_id`s linking multi-draw clothes washer and dishwasher cycles, with optional zero-flow clothes dryer start events derived after each washer load finishes (`--include-dryer`).
- **Window Slicing, Device Filtering & 5-Minute Resampling**: Supports date-window slicing (`--start-day`, `--num-days`), end-use filtering (`--devices`), exact volume-conserving fixed-step resampling (`to_timeseries()` / `--resample-csv`), and per-load appliance summaries (`appliance_start_times()`).
- **Bundled Reference Parameters (`src/dhw_event_gen/data/`)**: Packages the extracted TMY3 weather station summaries, hourly profiles, 8,761-row dartboard CDFs, empirical clothes washer duration table, and model distribution parameters inside the Python wheel via `importlib.resources`.

## Installation & Development (`uv`)

```bash
uv sync
```

## CLI Usage

Generate an annual schedule for a 3-bedroom house in Denver with a 6-second timestep:

```bash
uv run dhw-event-gen \
  --bedrooms 3 \
  --location "Denver Intl AP, CO" \
  --tank-temp 130 \
  --mixed-temp 110 \
  --timestep 6 \
  --seed 42 \
  --excel-headers \
  --output schedule.csv \
  --report-json report.json
```

Generate a 7-day summer slice filtered to appliances with derived dryer events and a 5-minute resampled time series:

```bash
uv run dhw-event-gen \
  --bedrooms 3 \
  --seed 42 \
  --devices cw,dw,dryer \
  --include-dryer \
  --start-day 180 \
  --num-days 7 \
  --output events.csv \
  --resample-csv timeseries_5min.csv
```

List available TMY3 weather locations (optionally filtered by state):

```bash
uv run dhw-event-gen --list-locations --state CO
```

## Python API Usage

```python
from dhw_event_gen import (
    EndUse,
    GeneratorConfig,
    generate_event_schedule,
    generate_fleet,
)

config = GeneratorConfig(
    bedrooms=3,
    tank_temp_f=130.0,
    mixed_temp_f=110.0,
    climate_location="Denver Intl AP, CO",
    timestep_sec=6,
    relaxation_factor=1.0,
    seed=42,
    include_dryer=True,
    start_day=180,
    num_days=1,
)
result = generate_event_schedule(config)

# Raw discrete events (including load_id)
events_df = result.events_df

# Volume-conserving 5-minute time series (ready for ETP water heater models)
ts_5min = result.to_timeseries(timestep_sec=300)

# One row per appliance load (collapsing multi-draw CW/DW cycles)
appliances = result.appliance_start_times(devices=("cw", "dw", "dryer"))

# Generate a reproducible fleet of 25 houses
fleet = generate_fleet(n_houses=25, base_config=config, base_seed=1000)
```

## Reference Data & Re-extraction

The numerical parameter tables and TMY3 station summaries bundled under `src/dhw_event_gen/data/` were extracted from the publicly available U.S. DOE Building America DHW Event Schedule Generator workbook (`DHW_event_generator_2013.03.07.xlsm`). To regenerate these tables yourself from a locally downloaded copy of the workbook:

1. Download `DHW_event_generator_2013.03.07.xlsm` from the [U.S. DOE Building America Analysis Spreadsheets](https://www.energy.gov/cmei/buildings/building-america-analysis-spreadsheets) page.
2. Run the extraction script:

```bash
uv run python scripts/extract_reference_data.py --xlsm /path/to/DHW_event_generator_2013.03.07.xlsm
```

## Verification

```bash
uv run ruff check
uv run mypy src tests scripts
uv run pytest
```

## Citations & Attribution

If you use this package in research or published work, please cite the original **SimBuild 2010 paper** and the **U.S. DOE / NREL Building America DHW Event Schedule Generator** tool (machine-readable metadata is also provided in [CITATION.cff](CITATION.cff)):

### Methodology Paper
> Hendron, R., Burch, J., & Barker, G. (2010). *Tool for Generating Realistic Residential Hot Water Event Schedules*. Conference Paper NREL/CP-550-47685, Presented at SimBuild 2010 (Fourth National Conference of IBPSA-USA), New York, NY, August 15–19, 2010. National Renewable Energy Laboratory. Available at: https://www.energy.gov/sites/prod/files/2014/01/f6/47685.pdf

### Original Spreadsheet Tool
> U.S. Department of Energy Building America Program & National Renewable Energy Laboratory (2013). *Domestic Hot Water (DHW) Event Schedule Generator* (`DHW_event_generator_2013.03.07.xlsm`, updated March 7, 2013). Building America Analysis Spreadsheets. Available at: https://www.energy.gov/cmei/buildings/building-america-analysis-spreadsheets

### Mains Water Temperature Algorithm
> Burch, J., & Christensen, C. (2007). *Towards Development of an Algorithm for Mains Water Temperature*. Proceedings of the 2007 ASES Annual Conference, Cleveland, OH.

### BibTeX

```bibtex
@inproceedings{hendron2010dhw,
  author    = {Hendron, Robert and Burch, Jay and Barker, Greg},
  title     = {Tool for Generating Realistic Residential Hot Water Event Schedules},
  booktitle = {Proceedings of SimBuild 2010 (Fourth National Conference of IBPSA-USA)},
  year      = {2010},
  month     = aug,
  address   = {New York, NY},
  institution = {National Renewable Energy Laboratory},
  number    = {NREL/CP-550-47685},
  url       = {https://www.energy.gov/sites/prod/files/2014/01/f6/47685.pdf}
}

@misc{doe2013dhwgenerator,
  author       = {{U.S. Department of Energy, Building America Program} and {National Renewable Energy Laboratory}},
  title        = {Building America Domestic Hot Water ({DHW}) Event Schedule Generator},
  year         = {2013},
  month        = mar,
  version      = {2013.03.07},
  howpublished = {\url{https://www.energy.gov/cmei/buildings/building-america-analysis-spreadsheets}},
  note         = {Excel macro-enabled workbook (DHW\_event\_generator\_2013.03.07.xlsm)}
}
```

## License

This Python implementation is released under the [MIT License](LICENSE). The underlying methodology, benchmark profiles, and TMY3 weather datasets originate from the U.S. Department of Energy Building America Program and the National Renewable Energy Laboratory (NREL) as cited above.
