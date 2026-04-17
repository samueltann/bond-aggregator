# bond-aggregator

CLI app for event-driven bond aggregation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python cli.py --events events.xlsx --bonds bonds.xlsx
```

Optional output file:

```bash
python cli.py --events events.xlsx --bonds bonds.xlsx --output output.csv
```

Optional face value used by AI formula (default: 100):

```bash
python cli.py --events events.xlsx --bonds bonds.xlsx --face-value 1000
```

Show all computed columns:

```bash
python cli.py --events events.xlsx --bonds bonds.xlsx --show-all-columns
```

## Output columns

| Column | Description |
|---|---|
| EventID | Event identifier |
| BondID | Bond identifier |
| Position | Cumulative net quantity (Buy − Sell) |
| AccruedInterest | `(Coupon / Frequency) × accrued_fraction × face_value` |
| DirtyPrice | `CleanPrice + AccruedInterest` |
| PV | `Position × DirtyPrice` |
| DeltaPV | Change in PV from prior event for this bond (0 for first event) |

## Optional input column: AccruedFraction

If the events file contains an `AccruedFraction` column it is used directly as the
accrued fraction, overriding the value derived from `MonthsSinceCoupon / (12 / Frequency)`.

## Module layout

| File | Purpose |
|---|---|
| `ingestion.py` | File loading and schema validation |
| `metrics.py` | Financial computations (`compute_metrics`) |
| `cli.py` | CLI entry point |
| `tests/` | pytest test suite |

## Tests

```bash
pytest tests/
```
