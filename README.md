# Intraday nowcasts of German wind and solar generation (v0.2)

How much can live generation data and DWD station observations improve the TSO day-ahead forecast of German wind and solar power in the hours before delivery? This project corrects the day-ahead forecast 15 minutes to 6 hours ahead and tests the correction out of sample on 2025.

Research study on public data. It is not an operational forecast; the trading rules of v0.2 are evaluated on past data only.

**Correction to v0.1 (timing).** ENTSO-E values are labelled by the start of their quarter-hour, and the v0.1 features used the value ending at the issue time itself, so the stated publication delay of one quarter-hour was not applied. The v0.1 numbers below are valid for "data end h before the delivery quarter-hour starts", with no delay. With the 15-minute delay the boosting correction cuts the error at 15 minutes by 72% (onshore wind), 74% (solar) and 61% (offshore) instead of 80%, 81% and 69%, and at 1 hour by 54%, 54% and 42% instead of 60%, 60% and 47% ([results/trading/v01_timing_check.csv](results/trading/v01_timing_check.csv)). At 1 hour the corrected error (onshore 542 MW, solar 310 MW) is still below the TSO intraday forecast (776 and 586 MW), whose issue time is unknown.

**Main findings of v0.1 (test year 2025, mean absolute error)**
- **Most of the day-ahead error can be removed in the first hour.** Correcting the TSO day-ahead forecast with the latest generation, the latest day-ahead error and DWD observations cuts the error by 80% at 15 minutes (onshore wind 1,176 to 237 MW, solar 679 to 130 MW) and by 60% at 1 hour (476 MW and 270 MW).
- **The gain fades with the horizon.** At 4 hours it is 19% for onshore wind and 14% for solar, at 6 hours 10% and 7%. Offshore wind keeps 29% at 2 hours, and at 6 hours only the linear model still beats the day-ahead forecast (5%), while gradient boosting is 2% worse.
- **Most of the short-horizon skill comes from the persisted error.** Adding the last day-ahead error to the day-ahead forecast already gives 76% (onshore) and 75% (solar) at 15 minutes; the models add 4 to 7 points there and up to 27 points for solar at 2 hours, where the cloud signal in the DWD radiation and the sun's position matter. Persisting the error alone becomes worse than the day-ahead forecast at 4 hours for solar and offshore wind and at 6 hours for onshore wind.
- **Solar, daylight only:** the day-ahead error of 1,411 MW falls to 259 MW at 15 minutes and 843 MW at 2 hours (boosting).
- The TSO intraday and current forecasts published on the ENTSO-E platform have errors of 776 and 553 MW (onshore), 586 and 437 MW (solar). Their issue times are not published, so they are shown only as a reference: the 1-hour correction here is better than both for onshore wind and solar.

![Mean absolute error by horizon](figures/mae_by_horizon.png)

## v0.2: trade intraday or leave it to imbalance?

A portfolio with 1% of the German wind and solar feed-in (peak 649 MW, 2,076 GWh in 2025) has sold the TSO day-ahead forecast in the day-ahead auction. Before each quarter-hour it can trade the deviation the nowcast expects at the intraday index ID-AEP; the rest is settled at the imbalance price reBAP. Cost is measured against selling the actual output at the day-ahead price.

Base case: data end 2 hours before delivery (1 hour publication delay and 1 hour order lead), 2 EUR per MWh traded for half spread and fees, at most 50 MW per quarter-hour. The last two are assumptions, varied below. The order is between 0 and 100% of the expected deviation, so no rule opens a position on purpose.

| 2025 | cost, EUR/MWh | daily CVaR 95%, kEUR | open imbalance, % of output |
|---|---|---|---|
| no trade | 2.18 | 82.4 | 7.2 |
| persisted error, full | 2.15 | 76.0 | 5.2 |
| nowcast, half | 2.15 | 77.8 | 5.3 |
| nowcast, full | 2.13 | 74.6 | 4.3 |
| nowcast, full, 5 MW dead band | 2.12 | 74.4 | 4.4 |
| perfect information (bound) | 1.88 | 66.9 | 0.3 |

**What the study shows**
- **Trading the nowcast lowers risk.** Against no trade, the full correction lowers the daily CVaR 95% by 9% (90% block-bootstrap interval 4 to 16%), the daily standard deviation by 13% (5 to 27%) and the open imbalance from 7.2% to 4.3% of output.
- **It does not demonstrably lower the average cost.** The saving is 105 thousand EUR in the year (0.05 EUR/MWh, HAC t = 0.8; bootstrap interval of the change in mean daily cost -6% to +3%). Without the 20 days with the largest effect it is -11 thousand EUR. With the price spreads clipped at their 1st and 99th percentiles it is 42 thousand EUR (t = 0.7).
- **Transaction cost decides the sign.** The saving is 0.16 EUR/MWh at no cost (t = 2.5), 0.11 at 1 EUR, 0.05 at 2 EUR, -0.11 at 5 EUR and -0.38 at 10 EUR per MWh traded.
- **Even perfect knowledge of the output saves only 0.30 EUR/MWh** (14%) at the base cost: intraday prices already move with the shared forecast error, as found for day-ahead forecasts in [de-weather-to-power](https://github.com/serikov-power-markets/de-weather-to-power).
- **Liquidity:** with 10 MW per quarter-hour the mean saving disappears (-0.01 EUR/MWh), with no limit it is 0.06.
- **Information delay:** risk falls with fresher data (CVaR 69 thousand EUR when data end 15 minutes before delivery, 80 at 4 hours). The mean saving does not: between -0.02 and 0.05 EUR/MWh, not significant at any delay.
- **Four weeks fixed in advance** (second full week of January, April, July and October): the full correction was cheaper than no trade in October, level in January and more expensive in April and July.
- **Choosing the hedge ratio from past months** (April to December) mostly picks 100% and does not improve on the fixed full correction.
- **The year hangs on a few quarter-hours.** On 22 March 2025 reBAP fell below -2,000 EUR/MWh while the portfolio was short against its day-ahead sale; buying the shortfall back intraday forgoes being paid for it.

![Cumulative saving](figures/trading_cumulative_saving.png)

![Cost and risk by information delay](figures/trading_by_gap.png)

All tables, including the daily and monthly results of every rule: [results/trading](results/trading).

**Limits of v0.2**
- National profile scaled to 1%: a real portfolio has its own, partly uncorrelated errors.
- Price-taker. Every order is executed at ID-AEP, an index of the last trades before gate closure; an order placed earlier would get another price. No order book, no continuous trading, no 30 or 5 minute gate closure modelled.
- reBAP is not known when the order is placed and is used only for settlement. The adaptive rule leaves out the last two days of each month, although quality-assured reBAP is in fact published later.
- Day-ahead prices are hourly values from SMARD, also after the change to quarter-hour products in October 2025.
- Balance responsible parties in Germany are obliged to keep their quarter-hours balanced. "No trade" is a benchmark for the decision, not a permissible strategy.
- One test year. This is a study of public data, not trading experience.

Price data (not in the repository): reBAP and ID-AEP monthly CSV exports from the netztransparenz.de WebAPI in `data/raw/prices/rebap` and `data/raw/prices/idaep` (loader: de-weather-to-power, `wxpower.netztransparenz`), SMARD filter 4169 JSON files in `data/raw/prices/smard_price`. Run `python -m nowcast.trading`, then `python -m nowcast.checks`.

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
