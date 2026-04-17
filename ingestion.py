from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

__all__ = [
    "SchemaError",
    "load_events_file",
    "load_bonds_file",
    "load_input_data",
]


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


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise SchemaError(f"Unsupported file format: {path}. Use CSV or Excel files.")


def _assert_required_columns(path: Path, df: pd.DataFrame, required_columns: Iterable[str]) -> None:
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


def _load_file(path: Path, required_columns: Iterable[str], *, is_bonds: bool = False) -> pd.DataFrame:
    df = _read_table(path)
    df = _repair_bonds_header_if_needed(df) if is_bonds else _normalize_columns(df)
    _assert_required_columns(path, df, required_columns)
    return df


def _coerce_numeric(series: pd.Series, col: str, dtype: str, path: Path) -> pd.Series:
    try:
        result = pd.to_numeric(series, errors="raise").astype(dtype)
    except (ValueError, TypeError) as exc:
        raise SchemaError(f"Column '{col}' in {path} contains non-numeric values: {exc}") from exc
    if result.isna().any():
        raise SchemaError(f"Column '{col}' in {path} contains missing or non-numeric values")
    return result


def load_events_file(path: str | Path) -> pd.DataFrame:
    """Read and validate events input file (CSV/XLSX)."""
    path = Path(path)
    events = _load_file(path, EVENTS_REQUIRED_COLUMNS)

    events["EventID"] = _coerce_numeric(events["EventID"], "EventID", "int64", path)
    events["Quantity"] = _coerce_numeric(events["Quantity"], "Quantity", "float64", path)
    events["CleanPrice"] = _coerce_numeric(events["CleanPrice"], "CleanPrice", "float64", path)
    events["BondID"] = events["BondID"].astype("string").str.strip()
    events["BuySell"] = events["BuySell"].astype("string").str.strip().str.title()

    valid_side = events["BuySell"].isin(["Buy", "Sell"])
    if not valid_side.all():
        bad = sorted(events.loc[~valid_side, "BuySell"].dropna().unique().tolist())
        raise SchemaError(f"Invalid BuySell values in events file: {bad}")

    if (events["Quantity"] <= 0).any():
        raise SchemaError("Quantity must be > 0 in events input file")

    if events["EventID"].duplicated().any():
        raise SchemaError("EventID must be unique in events input file")

    return events


def load_bonds_file(path: str | Path) -> pd.DataFrame:
    """Read and validate bond metadata input file (CSV/XLSX)."""
    path = Path(path)
    bonds = _load_file(path, BONDS_REQUIRED_COLUMNS, is_bonds=True)

    bonds["BondID"] = bonds["BondID"].astype("string").str.strip()
    bonds["Coupon"] = _coerce_numeric(bonds["Coupon"], "Coupon", "float64", path)
    bonds["Frequency"] = _coerce_numeric(bonds["Frequency"], "Frequency", "int64", path)
    bonds["MonthsSinceCoupon"] = _coerce_numeric(bonds["MonthsSinceCoupon"], "MonthsSinceCoupon", "float64", path)

    if (bonds["Frequency"] <= 0).any():
        raise SchemaError("Frequency must be > 0 in bonds input file")

    if bonds["BondID"].duplicated().any():
        raise SchemaError("BondID must be unique in bonds input file")

    return bonds


def load_input_data(events_file: str | Path, bonds_file: str | Path) -> pd.DataFrame:
    """
    Ingest both input files, validate schemas, and return an enriched DataFrame.

    Output is merged on BondID and sorted by EventID.
    """
    events = load_events_file(events_file)
    bonds = load_bonds_file(bonds_file)

    enriched = events.merge(bonds, on="BondID", how="left", validate="many_to_one")

    bond_cols = ["Coupon", "Frequency", "MonthsSinceCoupon"]
    if enriched[bond_cols].isna().any(axis=1).any():
        missing_ids = sorted(
            enriched.loc[enriched[bond_cols].isna().any(axis=1), "BondID"]
            .dropna()
            .unique()
            .tolist()
        )
        raise SchemaError(f"Missing bond metadata for BondID values: {missing_ids}")

    return enriched.sort_values("EventID").reset_index(drop=True)
