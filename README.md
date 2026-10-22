# dhw-event-gen

Python implementation of the **NREL / Building America Domestic Hot Water (DHW) Event Schedule Generator**, recreating [DHW_event_generator_2013.03.07.xlsm](docs/DHW_event_generator_2013.03.07.xlsm) and the methodology described in [Hendron, Burch, and Barker (SimBuild 2010)](docs/barkerDHW2010.pdf).

## Features
- **Exact 2013 Spreadsheet Fidelity**: Replicates the 8,760-hour dartboard CDFs (including weekday/weekend adjustments and 14 vacation days), hierarchical event clustering (including two-level clothes washer load/cycle clustering), Box-Muller normal/log-normal and shifted-exponential distributions, TMY3 daily mains water temperature adjustments, and the selective per-end-use + global rejection sampling loop (`generateallevents`).
- **Fast Vectorized Execution**: Generates and validates a year-long schedule (~15,000 events across 5 end-use categories and 10 household fixtures) in milliseconds using NumPy.
- **Deterministic Reproducibility**: Supports optional RNG seeding (`--seed`).
- **Bundled Reference Datasets (`data/`)**: Includes all 1,011 TMY3 climate stations, 8,761-row dartboard cumulative probability vectors, 68-bin empirical clothes washer duration table, and model parameters extracted from the workbook.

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

List available TMY3 weather locations (optionally filtered by state):

```bash
uv run dhw-event-gen --list-locations --state CO
```

## Python API Usage

```python
from dhw_event_gen import GeneratorConfig, generate_event_schedule

config = GeneratorConfig(
    bedrooms=3,
    tank_temp_f=130.0,
    mixed_temp_f=110.0,
    climate_location="Denver Intl AP, CO",
    timestep_sec=6,
    relaxation_factor=1.0,
    seed=42,
)
result = generate_event_schedule(config)
df = result.events_df
```

## Verification

```bash
uv run ruff check
uv run mypy src tests scripts
uv run pytest
```
