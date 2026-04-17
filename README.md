# bond-aggregator

CLI app for event-driven bond aggregation.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas openpyxl
```

## Run

```bash
python ingestion.py --events events.xlsx --bonds bonds.xlsx
```

Optional output file:

```bash
python ingestion.py --events events.xlsx --bonds bonds.xlsx --output output.csv
```

Optional face value used by AI formula:

```bash
python ingestion.py --events events.xlsx --bonds bonds.xlsx --face-value 100
```

## Output columns

- EventID
- BondID
- Position
- AccruedInterest
- DirtyPrice
- PV
- DeltaPV
