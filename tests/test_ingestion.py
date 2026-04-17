from __future__ import annotations

import pytest

from ingestion import SchemaError, load_bonds_file, load_events_file, load_input_data


def _csv(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content)
    return p


VALID_EVENTS = "EventID,BondID,BuySell,Quantity,CleanPrice\n1,B1,Buy,100,99.5\n2,B1,Sell,50,99.0\n"
VALID_BONDS = "BondID,Coupon,Frequency,MonthsSinceCoupon\nB1,5.0,2,3\n"


class TestLoadEventsFile:
    def test_valid(self, tmp_path):
        df = load_events_file(_csv(tmp_path, "e.csv", VALID_EVENTS))
        assert list(df["BuySell"]) == ["Buy", "Sell"]
        assert df["Quantity"].iloc[0] == 100.0

    def test_missing_column(self, tmp_path):
        content = "EventID,BondID,BuySell,Quantity\n1,B1,Buy,100\n"
        with pytest.raises(SchemaError, match="missing required columns"):
            load_events_file(_csv(tmp_path, "e.csv", content))

    def test_non_numeric_event_id(self, tmp_path):
        content = "EventID,BondID,BuySell,Quantity,CleanPrice\nXX,B1,Buy,100,99.5\n"
        with pytest.raises(SchemaError, match="EventID"):
            load_events_file(_csv(tmp_path, "e.csv", content))

    def test_non_numeric_quantity(self, tmp_path):
        content = "EventID,BondID,BuySell,Quantity,CleanPrice\n1,B1,Buy,N/A,99.5\n"
        with pytest.raises(SchemaError, match="Quantity"):
            load_events_file(_csv(tmp_path, "e.csv", content))

    def test_invalid_buy_sell(self, tmp_path):
        content = "EventID,BondID,BuySell,Quantity,CleanPrice\n1,B1,Hold,100,99.5\n"
        with pytest.raises(SchemaError, match="BuySell"):
            load_events_file(_csv(tmp_path, "e.csv", content))

    def test_duplicate_event_id(self, tmp_path):
        content = "EventID,BondID,BuySell,Quantity,CleanPrice\n1,B1,Buy,100,99.5\n1,B1,Sell,50,99.0\n"
        with pytest.raises(SchemaError, match="EventID must be unique"):
            load_events_file(_csv(tmp_path, "e.csv", content))

    def test_zero_quantity(self, tmp_path):
        content = "EventID,BondID,BuySell,Quantity,CleanPrice\n1,B1,Buy,0,99.5\n"
        with pytest.raises(SchemaError, match="Quantity must be > 0"):
            load_events_file(_csv(tmp_path, "e.csv", content))

    def test_negative_quantity(self, tmp_path):
        content = "EventID,BondID,BuySell,Quantity,CleanPrice\n1,B1,Buy,-10,99.5\n"
        with pytest.raises(SchemaError, match="Quantity must be > 0"):
            load_events_file(_csv(tmp_path, "e.csv", content))

    def test_unsupported_format(self, tmp_path):
        p = tmp_path / "e.json"
        p.write_text("{}")
        with pytest.raises(SchemaError, match="Unsupported file format"):
            load_events_file(p)

    def test_buy_sell_case_insensitive(self, tmp_path):
        content = "EventID,BondID,BuySell,Quantity,CleanPrice\n1,B1,buy,100,99.5\n"
        df = load_events_file(_csv(tmp_path, "e.csv", content))
        assert df["BuySell"].iloc[0] == "Buy"


class TestLoadBondsFile:
    def test_valid(self, tmp_path):
        df = load_bonds_file(_csv(tmp_path, "b.csv", VALID_BONDS))
        assert df["Frequency"].iloc[0] == 2

    def test_missing_column(self, tmp_path):
        content = "BondID,Coupon,Frequency\nB1,5.0,2\n"
        with pytest.raises(SchemaError, match="missing required columns"):
            load_bonds_file(_csv(tmp_path, "b.csv", content))

    def test_non_numeric_coupon(self, tmp_path):
        content = "BondID,Coupon,Frequency,MonthsSinceCoupon\nB1,N/A,2,3\n"
        with pytest.raises(SchemaError, match="Coupon"):
            load_bonds_file(_csv(tmp_path, "b.csv", content))

    def test_zero_frequency(self, tmp_path):
        content = "BondID,Coupon,Frequency,MonthsSinceCoupon\nB1,5.0,0,3\n"
        with pytest.raises(SchemaError, match="Frequency must be > 0"):
            load_bonds_file(_csv(tmp_path, "b.csv", content))

    def test_negative_frequency(self, tmp_path):
        content = "BondID,Coupon,Frequency,MonthsSinceCoupon\nB1,5.0,-1,3\n"
        with pytest.raises(SchemaError, match="Frequency must be > 0"):
            load_bonds_file(_csv(tmp_path, "b.csv", content))

    def test_duplicate_bond_id(self, tmp_path):
        content = "BondID,Coupon,Frequency,MonthsSinceCoupon\nB1,5.0,2,3\nB1,6.0,2,3\n"
        with pytest.raises(SchemaError, match="BondID must be unique"):
            load_bonds_file(_csv(tmp_path, "b.csv", content))


class TestLoadInputData:
    def test_missing_bond_raises(self, tmp_path):
        events_p = _csv(tmp_path, "e.csv", "EventID,BondID,BuySell,Quantity,CleanPrice\n1,B_UNKNOWN,Buy,100,99.5\n")
        bonds_p = _csv(tmp_path, "b.csv", VALID_BONDS)
        with pytest.raises(SchemaError, match="Missing bond metadata"):
            load_input_data(events_p, bonds_p)

    def test_output_sorted_by_event_id(self, tmp_path):
        events_p = _csv(tmp_path, "e.csv", "EventID,BondID,BuySell,Quantity,CleanPrice\n2,B1,Sell,50,99.0\n1,B1,Buy,100,99.5\n")
        bonds_p = _csv(tmp_path, "b.csv", VALID_BONDS)
        df = load_input_data(events_p, bonds_p)
        assert list(df["EventID"]) == [1, 2]

    def test_bond_columns_merged(self, tmp_path):
        events_p = _csv(tmp_path, "e.csv", VALID_EVENTS)
        bonds_p = _csv(tmp_path, "b.csv", VALID_BONDS)
        df = load_input_data(events_p, bonds_p)
        assert "Coupon" in df.columns
        assert df["Coupon"].iloc[0] == 5.0
