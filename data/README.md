# Data

US macroeconomic series from [FRED](https://fred.stlouisfed.org) (Federal Reserve Bank of St. Louis), downloaded October 2026. Values are as published by FRED at the time, unadjusted by this project.

## `raw/fred_monthly.csv` (Jan 1959 to Sep 2026)

| Column | Series | Units | Role |
|---|---|---|---|
| FEDFUNDS | Effective federal funds rate | % | Policy interest rate (the "cause") |
| CPIAUCSL | CPI, all items | Index 1982-84=100, SA | Headline inflation (the "outcome") |
| CPILFESL | CPI excluding food and energy | Index 1982-84=100, SA | Core inflation |
| PCEPILFE | Core PCE price index | Index 2017=100, SA | The Fed's preferred inflation gauge |
| UNRATE | Unemployment rate | %, SA | Labour market slack |
| INDPRO | Industrial production | Index 2017=100, SA | Monthly activity proxy |
| M2SL | M2 money stock | $bn, SA | Money supply |
| MICH | Michigan 1-year inflation expectations | % | Expectations (from 1978) |
| GS10 | 10-year Treasury yield | % | Long-term rates |
| MCOILWTICO | WTI crude oil | $/barrel | Supply shocks (from 1986) |
| PPIACO | Producer price index, all commodities | Index 1982=100, NSA | Cost pressures |

Most recent months may be blank where FRED hasn't published yet. October 2025 is missing for CPI and unemployment because the BLS did not publish those during the US government shutdown.

## `raw/fred_quarterly.csv` (Q1 1959 to Q2 2026)

| Column | Series | Units |
|---|---|---|
| GDPC1 | Real GDP | Chained 2017 $bn, SAAR |
| GDPPOT | CBO real potential GDP | Chained 2017 $bn |

Output gap = `100 * (GDPC1 - GDPPOT) / GDPPOT`.

## UK files (downloaded October 2026)

| File | Columns | Source | Coverage |
|---|---|---|---|
| `raw/uk_bank_rate.csv` | BANK_RATE: monthly average of official Bank Rate, % | Bank of England database, series IUMABEDR | Jan 1975 to Sep 2026 |
| `raw/uk_ons_monthly.csv` | CPI: CPI index 2015=100, NSA (ONS D7BT) | ONS | Jan 1988 to Aug 2026 |
| | UNEMP: unemployment rate 16+, %, SA, rolling 3 months (ONS MGSX) | ONS | Feb 1971 to Jun 2026 |
| | IOP: index of production, CVM SA (ONS K222) | ONS | Jan 1970 to Aug 2026 |
| `raw/uk_oecd_cpi_1970_1988.csv` | CPI_OECD: UK CPI, 2015=100 (FRED GBRCPIALLMINMEI) | OECD via FRED | Jan 1970 to Dec 1988 |

## Bond yields (downloaded October 2026)

| File | Columns | Source | Coverage |
|---|---|---|---|
| `raw/fred_treasury_yields.csv` | GS2, GS5: 2-year and 5-year Treasury constant maturity yields, monthly average, % | FRED | GS5 from 1965, GS2 from Jun 1976, to Sep 2026 |
| `raw/uk_gilt_5y.csv` | GILT_5Y: 5-year nominal zero coupon gilt yield, monthly average, % | Bank of England database, series IUMASNZC | Jan 1982 to Sep 2026 |

The Bank of England database has monthly gilt yields at 5, 10 and 20 years only, so the 5-year is used for both countries.

## Exchange rate

| File | Columns | Source | Coverage |
|---|---|---|---|
| `raw/uk_neer_bis_narrow.csv` | NEER_NARROW: sterling nominal effective exchange rate, narrow basket (27 economies), monthly average, index 2020=100. Higher means a stronger pound | BIS via FRED, series NNGBBIS | Jan 1964 to Jul 2026 |

The BIS narrow index is used because it goes back to 1964, covering the full UK sample. It is checked against FRED at 13 dates across the range, and its largest monthly moves match known events (the 1967 devaluation, leaving the ERM in 1992, late 2008, the Brexit vote in 2016).

## Monetary policy surprises (downloaded December 2026)

High-frequency surprises around central bank announcements, used as external instruments. Values are as published. Monthly sums are built in `src/load_data.py` where the provider does not supply them.

### US: Jarocinski and Karadi shocks, updated to September 2026

Source: Marek Jarocinski's GitHub, https://github.com/marekjarocinski/jkshocks_update_fed (commit f788aef, "update Fed shocks until September 2026", 11 Oct 2026). Licence CC BY 4.0. Cite: Jarocinski, M. and Karadi, P. (2020), "Deconstructing Monetary Policy Surprises: The Role of Information Shocks", AEJ: Macroeconomics 12(2), doi:10.1257/mac.20180090.

| File | Columns | Coverage |
|---|---|---|
| `raw/us_mp_surprises.csv` | Provider's monthly file `shocks_fed_jk_m.csv` (summed by the provider, 0 in months with no FOMC announcement). Columns renamed only: `JK_PC1` (policy surprise factor), `JK_SP500` (S&P 500 surprise, 100 x log change), `JK_MP_PM`, `JK_CBI_PM` ("poor man's" sign restrictions), `JK_MP_MEDIAN`, `JK_CBI_MEDIAN` (median rotation) | Feb 1990 to Sep 2026, every month. Nonzero months: 298 for PC1, 200 for MP_pm, 109 for CBI_pm. The "poor man's" MP and CBI shocks are also 0 in months classified as the other shock type |
| `raw/us_mp_surprises_jk_meetings.csv` | Provider's `shocks_fed_jk_t.csv`, one row per announcement: `date`, `time` (announcement time as given, US Eastern), same shock columns | 334 announcements, 8 Feb 1990 to 16 Sep 2026 |

Units: `JK_PC1` is the first principal component of 30-minute surprises in MP1, FF4, ED2, ED3 and ED4 (SOFR futures from 2022), scaled to the standard deviation of the ED4 surprise, so % p.a. MP and CBI shocks are in the same units. Positive = tightening. MP + CBI = PC1, except at 5 announcements with no S&P 500 data (22 Jan 2008, 8 Oct 2008, 9 May 2010, 15 Mar 2020, 23 Mar 2020), all unscheduled or off-hours, where the provider sets MP and CBI to 0 but keeps PC1. `JK_SP500` is blank in those 4 months (Jan 2008, Oct 2008, May 2010, Mar 2020).

Checks: both files match the provider's CSVs exactly (all values). The monthly file equals the sum of the meeting file by month (max difference 3e-17). Every month from Feb 1990 to Sep 2026 is present. Against the older January 2024 vintage (`jkshocks_update_fed_202401`), correlations are 0.98 (MP_pm) and 0.97 (CBI_pm), so earlier values have been revised.

Famous dates (monthly, % p.a.): Jan 2001 surprise cut MP_pm -0.188; Apr 2001 intermeeting cut MP_pm -0.418 (sample minimum); Sep 2008 (no cut) MP_pm +0.108; Oct 2008 PC1 -0.118 (classified CBI); Dec 2015 liftoff PC1 +0.025 (classified CBI, small, as liftoff was expected); Mar 2022 MP_pm +0.097; Jun 2022 (75bp) MP_pm +0.243 (sample maximum). Sep 2001 is 0: the 17 Sep 2001 cut is not in the data (markets were closed).

### UK: UK Monetary Policy Event-Study Database (UKMPD)

Source: Bank of England, https://www.bankofengland.co.uk/working-paper/2023/measuring-monetary-policy-in-the-uk-ukmpd (file `measuring-monetary-policy-in-the-uk-the-ukmpesd.xlsx`, sheet `factors`). Cite: Braun, R., Miranda-Agrippino, S. and Saha, T. (2024/2025), "Measuring Monetary Policy in the UK: the UK Monetary Policy Event-Study Database", Journal of Monetary Economics; Bank of England Staff Working Paper 1050.

The shell cannot reach bankofengland.co.uk, so the workbook came from a copy in a public GitHub repository (https://github.com/jacknoel3/boe-policy-equity-reactions, `data/measuring-monetary-policy-in-the-uk-the-ukmpesd.xlsx`, sha256 cc3e4b73...42709). Its readme sheet is the BoE's, with notes dated 8 Feb 2024 and 10 Jul 2024. **This is an older vintage.** The BoE page says the database was revised and updated in April 2026, and this copy ends on 6 Nov 2025. The values have not been checked against the BoE file. Replace this file with a direct download from the BoE when possible.

| File | Columns | Coverage |
|---|---|---|
| `raw/uk_mp_surprises_ukmpd_events.csv` | One row per event: `date`, `time_gmt`, `IS_MPC` (1 = MPC announcement, 0 = press conference), `UKMPD_TARGET`, `UKMPD_PATH`, `UKMPD_QE` | 415 events (301 MPC, 114 press conferences), 6 Jun 1997 to 6 Nov 2025 |

Units: not stated in the workbook. The factors are on the scale of the underlying yield surprises (percentage points). An increase is a tightening. Target, Path and QE are orthogonal by construction.

Monthly values (`src/load_data.py`): `ukmpd_target`, `ukmpd_path`, `ukmpd_qe` sum all events in the month. `ukmpd_*_mpc` sum MPC announcements only. Months with no event are 0, from Jun 1997 to Nov 2025. Outside that range, NaN. The UKMPD readme lists MPC announcements with no measured surprise; those months are NaN, not 0: Jul 1998, Mar 2001, Apr 2003, Mar 2020 (the 11 Mar emergency cut is missing; 19 and 26 Mar are present), and May, Aug and Nov 2020 (7am releases, outside trading hours; only the press conferences are in the file). That leaves 335 usable months, 298 nonzero.

Checks: the CSV matches the workbook's `factors` sheet exactly (all 415 rows). The workbook's own mean and standard deviation rows recompute exactly from these rows (its std formula includes the mean row, a quirk of the file).

Famous dates (monthly, all events, Target / Path / QE): Nov 2008 (150bp cut) -0.516 / -0.022 / +0.061; Aug 2016 (cut plus QE) -0.035 / +0.021 / -0.069, MPC-only QE -0.119; Sep 2022 (50bp when 75bp was priced) -0.161 / +0.039 / +0.126; Aug 2023 (25bp hike, some expected 50) -0.051 / -0.053 / +0.023.

### Not obtained

- Cesa-Bianchi, Thwaites and Vicondoa (2020) UK surprises: the replication repo (https://github.com/ambropo/MP_HighFrequencyUK) has code only; `CTV_DATA.xlsx` is not included.
- Bauer and Swanson (2023) and Gertler and Karadi (2015): not downloaded, as the Jarocinski-Karadi series was available. Bauer's website is not reachable from the shell.

## Notes

The ONS CPI starts in 1988, so `src/load_data.py` extends it back using the OECD series' growth rates, rescaled to match ONS in January 1988. The two indexes differ in level by about 3% because of vintage and rounding differences.
