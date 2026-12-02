"""Settlement identities, order limits, timing of the information and price parsing on small synthetic inputs."""
import numpy as np
import pandas as pd
import pytest

from nowcast import model, prices, trading


def test_settlement_equals_cash_flows():
    A, F, q, da, idp, short, long, c = 90.0, 100.0, -6.0, 80.0, 120.0, 200.0, 150.0, 2.0
    revenue = 0.25 * (da * F + idp * q + short * (A - F - q) - c * abs(q))      # short: A - F - q = -4
    assert trading.settle(A, F, q, da, idp, short, long, c) == pytest.approx(0.25 * da * A - revenue)


def test_long_position_is_settled_at_the_long_price():
    assert trading.settle(110.0, 100.0, 0.0, 80.0, 0.0, 999.0, 30.0, 0.0) == pytest.approx(0.25 * 50 * 10)


def test_no_cost_without_forecast_error_and_trade():
    assert trading.settle(50.0, 50.0, 0.0, 80.0, 90.0, 200.0, 200.0, 2.0) == pytest.approx(0.0)


def test_order_respects_cap_dead_band_ratio_and_missing_values():
    q = trading.order([100.0, -100.0, 4.0, np.nan, 20.0], ratio=0.5, cap=30.0, deadband=5.0)
    assert q.tolist() == [30.0, -30.0, 0.0, 0.0, 10.0]


def test_cvar_is_the_mean_of_the_worst_tail():
    assert trading.cvar(np.arange(1, 101), 0.95) == pytest.approx(98.0)


def test_data_used_ends_gap_quarters_before_delivery():
    """ENTSO-E rows are labelled by their start, so row p ends where row p + 1 starts."""
    idx = pd.date_range("2025-01-01", periods=100, freq="15min", tz="UTC")
    df = pd.DataFrame({f"{p}_{k}": 0.0 for p in ("actual", "da", "id", "cur") for k in model.TARGETS}, index=idx)
    df["actual_wind_onshore"] = np.arange(100.0)                # value = row position
    df["dwd_wind"] = df["dwd_ghi"] = 0.0
    for gap in (1, 8):
        row = model.frame(df, "wind_onshore", gap).iloc[50]
        newest = int(row["actual_0"])
        assert idx.get_loc(row["target_time"]) - (newest + 1) == gap


def test_price_parsers():
    r = prices.parse_rebap("Datum;Zeitzone;von;bis;Datenkategorie;Datentyp;Einheit;reBAP unterdeckt;reBAP ueberdeckt\n"
                           "01.01.2025;UTC;00:00;00:15;reBAP;Q;EUR/MWh;1.180,50;-3,00\n")
    assert r.iloc[0].tolist() == [1180.5, -3.0]
    i = prices.parse_idaep("Datum von;(Uhrzeit) von;Zeitzone;(Uhrzeit) bis;Zeitzone;ID AEP in EUR/MWh\n"
                           "2025-01-01;00:00;UTC;00:15;UTC;141,30\n")
    assert i.iloc[0] == pytest.approx(141.3)
