from __future__ import annotations

import pandas as pd
import pytest

from metrics import DEFAULT_FACE_VALUE, OUTPUT_COLUMNS, compute_metrics


def _df(*rows):
    """Build a minimal enriched DataFrame for compute_metrics."""
    return pd.DataFrame(
        list(rows),
        columns=["EventID", "BondID", "BuySell", "Quantity", "CleanPrice", "Coupon", "Frequency", "MonthsSinceCoupon"],
    )


class TestComputeMetrics:
    def test_position_accumulates(self):
        df = _df(
            (1, "B1", "Buy", 100, 99.0, 5.0, 2, 3),
            (2, "B1", "Buy", 50, 99.0, 5.0, 2, 3),
            (3, "B1", "Sell", 30, 99.0, 5.0, 2, 3),
        )
        result = compute_metrics(df)
        assert list(result["Position"]) == [100.0, 150.0, 120.0]

    def test_accrued_interest_formula(self):
        # AI = (Coupon / Frequency) * (MonthsSinceCoupon / (12 / Frequency)) * face_value
        # = (6 / 2) * (3 / 6) * 100 = 3 * 0.5 * 100 = 150.0
        df = _df((1, "B1", "Buy", 100, 99.0, 6.0, 2, 3))
        result = compute_metrics(df, face_value=100.0)
        assert result["AccruedInterest"].iloc[0] == pytest.approx(150.0)

    def test_dirty_price(self):
        df = _df((1, "B1", "Buy", 100, 99.0, 6.0, 2, 3))
        result = compute_metrics(df, face_value=100.0)
        expected_ai = (6.0 / 2) * (3.0 / (12.0 / 2)) * 100.0
        assert result["DirtyPrice"].iloc[0] == pytest.approx(99.0 + expected_ai)

    def test_delta_pv_first_event_is_zero(self):
        df = _df((1, "B1", "Buy", 100, 99.0, 5.0, 2, 3))
        result = compute_metrics(df)
        assert result["DeltaPV"].iloc[0] == 0.0

    def test_delta_pv_subsequent_events(self):
        df = _df(
            (1, "B1", "Buy", 100, 99.0, 5.0, 2, 3),
            (2, "B1", "Buy", 50, 99.0, 5.0, 2, 3),
        )
        result = compute_metrics(df)
        pv0, pv1 = result["PV"].iloc[0], result["PV"].iloc[1]
        assert result["DeltaPV"].iloc[1] == pytest.approx(pv1 - pv0)

    def test_multiple_bonds_independent_positions(self):
        df = _df(
            (1, "B1", "Buy", 100, 99.0, 5.0, 2, 3),
            (2, "B2", "Buy", 200, 98.0, 4.0, 4, 2),
            (3, "B1", "Sell", 50, 99.0, 5.0, 2, 3),
        )
        result = compute_metrics(df)
        assert result[result["BondID"] == "B1"]["Position"].tolist() == [100.0, 50.0]
        assert result[result["BondID"] == "B2"]["Position"].tolist() == [200.0]

    def test_multiple_bonds_delta_pv_independent(self):
        df = _df(
            (1, "B1", "Buy", 100, 99.0, 5.0, 2, 3),
            (2, "B2", "Buy", 200, 98.0, 4.0, 4, 2),
        )
        result = compute_metrics(df)
        assert result["DeltaPV"].iloc[0] == 0.0
        assert result["DeltaPV"].iloc[1] == 0.0

    def test_accrued_fraction_override(self):
        df = _df((1, "B1", "Buy", 100, 99.0, 6.0, 2, 3))
        df["AccruedFraction"] = 0.25
        result = compute_metrics(df, face_value=100.0)
        # AI = (6/2) * 0.25 * 100 = 75.0
        assert result["AccruedInterest"].iloc[0] == pytest.approx(75.0)

    def test_face_value_scales_ai(self):
        df = _df((1, "B1", "Buy", 100, 99.0, 6.0, 2, 3))
        r1 = compute_metrics(df, face_value=100.0)
        r2 = compute_metrics(df, face_value=1000.0)
        assert r2["AccruedInterest"].iloc[0] == pytest.approx(r1["AccruedInterest"].iloc[0] * 10)

    def test_output_columns_present(self):
        df = _df((1, "B1", "Buy", 100, 99.0, 5.0, 2, 3))
        result = compute_metrics(df)
        for col in OUTPUT_COLUMNS:
            assert col in result.columns

    def test_default_face_value(self):
        assert DEFAULT_FACE_VALUE == 100.0

    def test_pv_equals_position_times_dirty_price(self):
        df = _df((1, "B1", "Buy", 100, 99.0, 5.0, 2, 3))
        result = compute_metrics(df)
        assert result["PV"].iloc[0] == pytest.approx(result["Position"].iloc[0] * result["DirtyPrice"].iloc[0])
