# Intraday nowcasts of German wind and solar generation (v0.1)

How much can live generation data and DWD station observations improve the TSO day-ahead forecast of German wind and solar power in the hours before delivery? This project corrects the day-ahead forecast 15 minutes to 6 hours ahead and tests the correction out of sample on 2025.

Research study on public data. It is not an operational forecast and involves no trading.

**Main findings (test year 2025, mean absolute error)**
- **Most of the day-ahead error can be removed in the first hour.** Correcting the TSO day-ahead forecast with the latest generation, the latest day-ahead error and DWD observations cuts the error by 80% at 15 minutes (onshore wind 1,176 to 237 MW, solar 679 to 130 MW) and by 60% at 1 hour (476 MW and 270 MW).
- **The gain fades with the horizon.** At 4 hours it is 19% for onshore wind and 14% for solar, at 6 hours 10% and 7%. Offshore wind keeps 29% at 2 hours, and at 6 hours only the linear model still beats the day-ahead forecast (5%), while gradient boosting is 2% worse.
- **Most of the short-horizon skill comes from the persisted error.** Adding the last day-ahead error to the day-ahead forecast already gives 76% (onshore) and 75% (solar) at 15 minutes; the models add 4 to 7 points there and up to 27 points for solar at 2 hours, where the cloud signal in the DWD radiation and the sun's position matter. Persisting the error alone becomes worse than the day-ahead forecast at 4 hours for solar and offshore wind and at 6 hours for onshore wind.
- **Solar, daylight only:** the day-ahead error of 1,411 MW falls to 259 MW at 15 minutes and 843 MW at 2 hours (boosting).
- The TSO intraday and current forecasts published on the ENTSO-E platform have errors of 776 and 553 MW (onshore), 586 and 437 MW (solar). Their issue times are not published, so they are shown only as a reference: the 1-hour correction here is better than both for onshore wind and solar.

![Mean absolute error by horizon](figures/mae_by_horizon.png)

## Data
- **Generation and TSO forecasts:** ENTSO-E Transparency Platform, bidding zone DE-LU, 15-minute resolution, 2023 to 2025: actual generation per type (A75) for wind onshore, wind offshore and solar, and the TSO wind and solar forecasts day-ahead (A69/A01), intraday (A40) and current (A18). An API key is needed (`ENTSOE_API_KEY` or `~/.entsoe_token`).
- **Weather observations:** DWD Climate Data Center, 10-minute station data 2020 to 2025: mean wind speed FF_10 at about 270 stations and global radiation GS_10 at about 90 stations, averaged into one German series and put on the quarter-hour grid by time weights (`nowcast/data.py`).

## Method
- **Information set.** At issue time t the forecaster knows generation and observations up to the quarter-hour ending 15 minutes before t (one quarter-hour publication delay) and the day-ahead forecast for the whole day.
- **Target.** The day-ahead error at t + h, for h = 15 min, 30 min, 1, 2, 4 and 6 hours; the nowcast is the day-ahead forecast plus the predicted error.
- **Features.** Latest errors and their 1 h and 3 h means, latest generation and its 1 h change, the day-ahead forecast for the target and its change from now, DWD wind and radiation with their 1 h changes, a clear-sky index from the DWD radiation and an approximate clear-sky curve, the sun's elevation now and at the target, time of day and of year.
- **Models.** Ridge regression and gradient boosting (scikit-learn), one per type and horizon, trained on targets in 2023-2024 and tested on 2025. Baselines: day-ahead forecast, day-ahead plus the persisted error, persistence of generation.

## Limitations
- One national series per type: no plant locations, no curtailment or redispatch data, so part of the error that the correction removes may be curtailment that the day-ahead forecast does not know about.
- The publication delay is assumed at one quarter-hour for both generation and DWD data.
- Station averages stand in for weather; satellite cloud data and numerical weather prediction updates are not used.
- The TSO intraday and current forecasts are a reference only, because their issue times are unknown.

## Run
```
python -m venv .venv
.venv/Scripts/pip install -e ".[test]" matplotlib
.venv/Scripts/python scripts/download_dwd.py
.venv/Scripts/python scripts/download_entsoe.py
.venv/Scripts/python -m nowcast.data
.venv/Scripts/python -m nowcast.model
.venv/Scripts/python -m nowcast.plot
.venv/Scripts/python -m pytest -q
```
