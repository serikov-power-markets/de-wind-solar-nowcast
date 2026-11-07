"""Parsing, time alignment and the absence of look-ahead, on small synthetic inputs."""
import numpy as np
import pandas as pd
import pytest

from nowcast import data, model

XML = b"""<?xml version="1.0" encoding="utf-8"?>
<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
  <TimeSeries>
    <inBiddingZone_Domain.mRID codingScheme="A01">10Y1001A1001A82H</inBiddingZone_Domain.mRID>
    <curveType>A03</curveType>
    <MktPSRType><psrType>B19</psrType></MktPSRType>
    <Period>
      <timeInterval><start>2025-01-01T00:00Z</start><end>2025-01-01T01:00Z</end></timeInterval>
      <resolution>PT15M</resolution>
      <Point><position>1</position><quantity>100</quantity></Point>
      <Point><position>3</position><quantity>130</quantity></Point>
    </Period>
  </TimeSeries>
  <TimeSeries>
    <outBiddingZone_Domain.mRID codingScheme="A01">10Y1001A1001A82H</outBiddingZone_Domain.mRID>
    <MktPSRType><psrType>B16</psrType></MktPSRType>
    <Period>
      <timeInterval><start>2025-01-01T00:00Z</start><end>2025-01-01T00:15Z</end></timeInterval>
      <resolution>PT15M</resolution>
      <Point><position>1</position><quantity>5</quantity></Point>
    </Period>
  </TimeSeries>
</GL_MarketDocument>"""


def test_entsoe_curve_a03_repeats_last_value_and_skips_consumption():
    d = data.parse_entsoe(XML)
    assert d["type"].unique().tolist() == ["wind_onshore"]
    assert d["value"].tolist() == [100, 100, 130, 130]
    assert d["time"].iloc[0] == pd.Timestamp("2025-01-01T00:00Z")


def test_ten_minutes_to_quarter_hours_by_time_weights():
    idx = pd.date_range("2025-01-01 00:10", periods=6, freq="10min", tz="UTC")     # values for (00:00,00:10] ... (00:50,01:00]
    ten = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=idx)
    q = data.to_quarter_hour(ten)
    # (00:00,00:15]: 10 min of 1 and 5 min of 2 -> 4/3; (00:15,00:30]: 5 min of 2 and 10 min of 3 -> 8/3
    assert q.loc["2025-01-01 00:15"] == pytest.approx(4 / 3)
    assert q.loc["2025-01-01 00:30"] == pytest.approx(8 / 3)
    assert q.loc["2025-01-01 01:00"] == pytest.approx((5 * 5 + 10 * 6) / 15)


def test_features_use_only_the_past_and_the_target_is_ahead():
    idx = pd.date_range("2025-01-01", periods=200, freq="15min", tz="UTC")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"{p}_{k}": rng.normal(size=len(idx)) for p in ("actual", "da", "id", "cur") for k in model.TARGETS}, index=idx)
    df["dwd_wind"] = rng.normal(size=len(idx))
    df["dwd_ghi"] = rng.uniform(0, 500, size=len(idx))
    h = 4
    x = model.frame(df, "wind_onshore", h)
    i = 50
    err = df["actual_wind_onshore"] - df["da_wind_onshore"]
    assert x["err_0"].iloc[i] == pytest.approx(err.iloc[i - model.LAG])
    assert x["y"].iloc[i] == pytest.approx(err.iloc[i + h])
    assert x["dwd_wind"].iloc[i] == pytest.approx(df["dwd_wind"].iloc[i - model.LAG])
    assert x["target_time"].iloc[i] == idx[i + h]


def test_sun_is_up_at_noon_and_down_at_midnight_in_june():
    t = pd.DatetimeIndex(["2025-06-21 11:20", "2025-06-21 23:20"], tz="UTC")
    e = np.rad2deg(model.sun_elevation(t))
    assert 55 < e[0] < 65 and e[1] < 0
