import pandas as pd
from src.features import build_features_for_cutoff

BASE = {
    "CustomerID": "1", "Invoice": "1", "StockCode": "A1", "Quantity": 1, "Price": 5.0,
    "LineRevenue": 5.0, "IsCancelled": False, "IsQ4": False, "Country": "United Kingdom",
}


def row(date, **changes):
    return {**BASE, "InvoiceDate": pd.Timestamp(date), **changes}


def test_late_cancellation_does_not_leak():
    """A cancellation dated after the cutoff must not change pre-cutoff features."""
    before = [row("2011-05-10")]
    late_cancel = row("2011-06-15", Invoice="C1", Quantity=-1, LineRevenue=-5.0, IsCancelled=True)

    f1 = build_features_for_cutoff(pd.DataFrame(before + [late_cancel]), "2011-06-01", include_target=False)
    f2 = build_features_for_cutoff(pd.DataFrame(before), "2011-06-01", include_target=False)

    pd.testing.assert_frame_equal(f1, f2)


def test_only_recent_buyers_are_active():
    """Only customers with a purchase in the 90 days before the cutoff are active."""
    tx = pd.DataFrame([
        row("2011-05-10"),
        row("2011-01-10", CustomerID="2", Invoice="2"),
    ])
    out = build_features_for_cutoff(tx, "2011-06-01", include_target=False)
    assert out["CustomerID"].tolist() == ["1"]