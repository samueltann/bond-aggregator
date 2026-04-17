from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd


class SchemaError(ValueError):
    """Raised when an input file does not match the expected schema."""


EVENTS_REQUIRED_COLUMNS = {
    "EventID",
    "BondID",
    "BuySell",
    "Quantity",
    "CleanPrice",
}

BONDS_REQUIRED_COLUMNS = {
    "BondID",
    "Coupon",
    "Frequency",
    "MonthsSinceCoupon",
}

OUTPUT_COLUMNS = [
    "EventID",
    "BondID",
    "Position",
    "AccruedInterest",
    "DirtyPrice",
    "PV",
    "DeltaPV",
]


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise SchemaError(f"Unsupported file format: {path}. Use CSV or Excel files.")


def _assert_required_columns(path: str | Path, df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise SchemaError(f"{path} is missing required columns: {missing}")


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [str(col).strip() for col in normalized.columns]
    return normalized


def _repair_bonds_header_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """Repair bonds files where the true header is stored in row 1."""
    repaired = _normalize_columns(df)

    if BONDS_REQUIRED_COLUMNS.issubset(repaired.columns):
        return repaired

    if repaired.empty:
        return repaired

    first_row = repaired.iloc[0].astype("string").str.strip().tolist()
    if BONDS_REQUIRED_COLUMNS.issubset(set(first_row)):
        repaired = repaired.iloc[1:].copy()
        repaired.columns = first_row
        repaired = _normalize_columns(repaired)

    return repaired


def _load_file(path: str | Path, required_columns: Iterable[str], is_bonds: bool = False) -> pd.DataFrame:
    df = _read_table(path)
    df = _repair_bonds_header_if_needed(df) if is_bonds else _normalize_columns(df)
    _assert_required_columns(path, df, required_columns)
    return df


def load_events_file(path: str | Path) -> pd.DataFrame:
    """Read and validate events input file (CSV/XLSX)."""
    events = _load_file(path, EVENTS_REQUIRED_COLUMNS)

    events["EventID"] = pd.to_numeric(events["EventID"], errors="raise").astype("int64")
    events["Quantity"] = pd.to_numeric(events["Quantity"], errors="raise").astype("float64")
    events["CleanPrice"] = pd.to_numeric(events["CleanPrice"], errors="raise").astype("float64")
    events["BondID"] = events["BondID"].astype("string").str.strip()
    events["BuySell"] = events["BuySell"].astype("string").str.strip().str.title()

    valid_side = events["BuySell"].isin(["Buy", "Sell"])
    if not valid_side.all():
        bad_values = sorted(events.loc[~valid_side, "BuySell"].dropna().unique().tolist())
        raise SchemaError(f"Invalid BuySell values found in events file: {bad_values}")

    if events["EventID"].duplicated().any():
        raise SchemaError("EventID must be unique in events input file")

    return events


def load_bonds_file(path: str | Path) -> pd.DataFrame:
    """Read and validate bond metadata input file (CSV/XLSX)."""
    bonds = _load_file(path, BONDS_REQUIRED_COLUMNS, is_bonds=True)

    bonds["BondID"] = bonds["BondID"].astype("string").str.strip()
    bonds["Coupon"] = pd.to_numeric(bonds["Coupon"], errors="raise").astype("float64")
    bonds["Frequency"] = pd.to_numeric(bonds["Frequency"], errors="raise").astype("int64")
    bonds["MonthsSinceCoupon"] = pd.to_numeric(bonds["MonthsSinceCoupon"], errors="raise").astype("float64")

    if (bonds["Frequency"] <= 0).any():
        raise SchemaError("Frequency must be > 0 in bonds input file")

    if bonds["BondID"].duplicated().any():
        raise SchemaError("BondID must be unique in bonds input file")

    return bonds


def load_input_data(events_file: str | Path, bonds_file: str | Path) -> pd.DataFrame:
    """
    Ingest both CSV files, validate schemas, and return an enriched DataFrame.

    Output is merged on BondID and sorted by EventID.
    """
    events = load_events_file(events_file)
    bonds = load_bonds_file(bonds_file)

    enriched = events.merge(bonds, on="BondID", how="left", validate="many_to_one")

    if enriched[["Coupon", "Frequency", "MonthsSinceCoupon"]].isna().any(axis=1).any():
        missing_bond_ids = sorted(
            enriched.loc[
                enriched[["Coupon", "Frequency", "MonthsSinceCoupon"]].isna().any(axis=1),
                "BondID",
            ]
            .dropna()
            .unique()
            .tolist()
        )
        raise SchemaError(f"Missing bond metadata for BondID values: {missing_bond_ids}")

    return enriched.sort_values("EventID").reset_index(drop=True)


def compute_metrics(df: pd.DataFrame, face_value: float = 100.0) -> pd.DataFrame:
    """
    Compute event-driven metrics per BondID.

    Formulae:
    - Position = cumulative BUY qty - cumulative SELL qty
    - AI = Coupon / Frequency * accrued_fraction * face_value
    - DirtyPrice = CleanPrice + AI
    - PV = Position * DirtyPrice
    - DeltaPV = PV_t - PV_t-1 by BondID
    """
    output = df.sort_values("EventID").copy()

    output["SignedQty"] = output["Quantity"] * output["BuySell"].map({"Buy": 1.0, "Sell": -1.0})
    output["Position"] = output.groupby("BondID", sort=False)["SignedQty"].cumsum()

    # If explicit accrued fraction exists, use it; otherwise derive it from MonthsSinceCoupon.
    if "AccruedFraction" in output.columns:
        accrued_fraction = pd.to_numeric(output["AccruedFraction"], errors="raise").astype("float64")
    else:
        period_months = 12.0 / output["Frequency"]
        accrued_fraction = output["MonthsSinceCoupon"] / period_months

    output["AccruedInterest"] = (output["Coupon"] / output["Frequency"]) * accrued_fraction * float(face_value)
    output["DirtyPrice"] = output["CleanPrice"] + output["AccruedInterest"]
    output["PV"] = output["Position"] * output["DirtyPrice"]
    output["DeltaPV"] = output.groupby("BondID", sort=False)["PV"].diff().fillna(0.0)

    return output


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Event-driven bond aggregation CLI")
    parser.add_argument("--events", required=True, help="Path to events file (.csv/.xlsx)")
    parser.add_argument("--bonds", required=True, help="Path to bond metadata file (.csv/.xlsx)")
    parser.add_argument("--output", help="Optional path to output CSV")
    parser.add_argument(
        "--face-value",
        type=float,
        default=100.0,
        help="Face value used in AI formula; AI is expressed per this face value (default: 100)",
    )
    parser.add_argument(
        "--show-all-columns",
        action="store_true",
        help="Print all computed columns instead of the compact output schema",
    )
    args = parser.parse_args()

    enriched = load_input_data(args.events, args.bonds)
    result = compute_metrics(enriched, face_value=args.face_value)

    view = result if args.show_all_columns else result[OUTPUT_COLUMNS]

    if args.output:
        view.to_csv(args.output, index=False)
        print(f"Wrote output to {args.output}")
    else:
        print(view.to_string(index=False))


if __name__ == "__main__":
    run_cli()