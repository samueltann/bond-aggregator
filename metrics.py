from __future__ import annotations

import pandas as pd

__all__ = ["compute_metrics", "OUTPUT_COLUMNS", "DEFAULT_FACE_VALUE"]

DEFAULT_FACE_VALUE = 100.0

OUTPUT_COLUMNS = [
    "EventID",
    "BondID",
    "Position",
    "AccruedInterest",
    "DirtyPrice",
    "PV",
    "DeltaPV",
]


def compute_metrics(df: pd.DataFrame, face_value: float = DEFAULT_FACE_VALUE) -> pd.DataFrame:
    """
    Compute event-driven metrics per BondID.

    Formulae:
    - Position     = cumulative BUY qty - cumulative SELL qty
    - AI           = (Coupon / Frequency) * accrued_fraction * face_value
    - DirtyPrice   = CleanPrice + AI
    - PV           = Position * DirtyPrice
    - DeltaPV      = PV_t - PV_(t-1) per BondID; 0.0 for first event (no prior state)

    Optional input column: AccruedFraction — when present it is used directly as the
    accrued fraction instead of deriving it from MonthsSinceCoupon / (12 / Frequency).
    """
    output = df.sort_values("EventID").copy()

    output["SignedQty"] = output["Quantity"] * output["BuySell"].map({"Buy": 1.0, "Sell": -1.0})
    output["Position"] = output.groupby("BondID", sort=False)["SignedQty"].cumsum()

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
