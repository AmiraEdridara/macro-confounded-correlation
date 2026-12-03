"""Load raw US and UK data into clean monthly panels.

Each panel has the same columns so the same model can run on both countries:

    output   log industrial production x 100
    prices   log CPI x 100 (seasonally adjusted)
    commod   log commodity price index x 100 (US PPI, all commodities)
    rate     policy interest rate, % (Fed funds / Bank Rate)
    infl     12-month CPI inflation, %
    unemp    unemployment rate, %
    y5       5-year government bond yield, % (US Treasury / UK gilt)
    y2       2-year Treasury yield, % (US only)
    fx       log sterling nominal effective exchange rate x 100 (UK only, higher = stronger)

High-frequency monetary policy surprises (external instruments), monthly sums of
announcement-window surprises. 0 = no announcement that month (inside the
provider's coverage); NaN = outside coverage or a known unmeasured announcement.

    US (Jarocinski-Karadi 2020, updated; provider's own monthly file, Feb 1990 on):
    jk_mp_pm, jk_cbi_pm          "poor man's" sign-restriction MP and CB information shocks
    jk_mp_median, jk_cbi_median  median-rotation MP and CB information shocks
    jk_pc1                       policy surprise factor (= MP + CBI, except where noted)
    Units: % p.a. (pc1 scaled to the std. dev. of the ED4 surprise: 4th Eurodollar future,
    SOFR future from 2022). The "poor man's" split assigns each announcement's whole pc1
    to either MP or CBI, so jk_mp_pm (jk_cbi_pm) is 0 at announcements classified as the
    other type; a month is nonzero only if it has an announcement of that type.

    UK (UKMPD, Braun, Miranda-Agrippino and Saha 2024; Jun 1997 to Nov 2025):
    ukmpd_target, ukmpd_path, ukmpd_qe              sum over all events in the month
                                                    (MPC announcements + press conferences)
    ukmpd_target_mpc, ukmpd_path_mpc, ukmpd_qe_mpc  MPC announcements only
    Units: as published (yield-surprise scale, pp); an increase = tightening.
    Months with an announcement the provider could not measure are NaN, not 0:
    Jul 1998, Mar 2001, Apr 2003, Mar 2020, May 2020, Aug 2020, Nov 2020.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _monthly_index(df: pd.DataFrame) -> pd.DataFrame:
    df.index = pd.to_datetime(df.index).to_period("M").to_timestamp()
    df.index.name = "date"
    return df


def seasonally_adjust_log(x: pd.Series) -> pd.Series:
    """Remove fixed monthly seasonal factors from a log series.

    Takes month-on-month log changes, subtracts each calendar month's mean
    change (keeping the overall mean), and cumulates back to a level.
    """
    d = x.diff()
    month = d.index.month
    seasonal = d.groupby(month).transform("mean") - d.mean()
    adjusted = (d - seasonal).cumsum() + x.iloc[0]
    adjusted.iloc[0] = x.iloc[0]
    return adjusted


def load_us() -> pd.DataFrame:
    m = _monthly_index(pd.read_csv(RAW / "fred_monthly.csv", index_col=0))
    out = pd.DataFrame(index=m.index)
    out["output"] = 100 * np.log(m["INDPRO"])
    out["prices"] = 100 * np.log(m["CPIAUCSL"])  # already seasonally adjusted
    out["commod"] = 100 * np.log(m["PPIACO"])
    out["rate"] = m["FEDFUNDS"]
    out["infl"] = 100 * (m["CPIAUCSL"] / m["CPIAUCSL"].shift(12) - 1)
    out["unemp"] = m["UNRATE"]
    ylds = _monthly_index(pd.read_csv(RAW / "fred_treasury_yields.csv", index_col=0))
    out["y5"] = ylds["GS5"].reindex(out.index)
    out["y2"] = ylds["GS2"].reindex(out.index)
    out = out.join(us_mp_surprises())
    return out


def us_mp_surprises() -> pd.DataFrame:
    """Jarocinski-Karadi monthly shocks as supplied by the provider (already
    summed by month, 0 in months without an FOMC announcement)."""
    jk = _monthly_index(pd.read_csv(RAW / "us_mp_surprises.csv", index_col=0))
    cols = {"JK_MP_PM": "jk_mp_pm", "JK_CBI_PM": "jk_cbi_pm", "JK_MP_MEDIAN": "jk_mp_median",
            "JK_CBI_MEDIAN": "jk_cbi_median", "JK_PC1": "jk_pc1"}
    return jk[list(cols)].rename(columns=cols)


# Months where the UKMPD readme says an MPC announcement exists but has no
# measured surprise (data gaps, or 7am releases in 2020 outside trading hours).
UKMPD_UNMEASURED = ["1998-07", "2001-03", "2003-04", "2020-03", "2020-05", "2020-08", "2020-11"]


def uk_mp_surprises() -> pd.DataFrame:
    """UKMPD event-level factors summed to months.

    0 in months with no event between the first (Jun 1997) and last (Nov 2025)
    month covered; NaN outside that range and in UKMPD_UNMEASURED months.
    """
    ev = pd.read_csv(RAW / "uk_mp_surprises_ukmpd_events.csv", float_precision="round_trip")
    ev["month"] = pd.to_datetime(ev["date"]).dt.to_period("M").dt.to_timestamp()
    factors = {"UKMPD_TARGET": "ukmpd_target", "UKMPD_PATH": "ukmpd_path", "UKMPD_QE": "ukmpd_qe"}
    idx = pd.date_range(ev["month"].min(), ev["month"].max(), freq="MS", name="date")
    allev = ev.groupby("month")[list(factors)].sum().reindex(idx, fill_value=0.0)
    mpc = ev[ev["IS_MPC"] == 1].groupby("month")[list(factors)].sum().reindex(idx, fill_value=0.0)
    out = pd.concat([allev.rename(columns=factors),
                     mpc.rename(columns={k: v + "_mpc" for k, v in factors.items()})], axis=1)
    out.loc[pd.to_datetime(UKMPD_UNMEASURED)] = np.nan
    return out


def uk_cpi() -> pd.Series:
    """ONS CPI (2015=100) from 1988, extended back with OECD CPI growth rates."""
    ons = _monthly_index(pd.read_csv(RAW / "uk_ons_monthly.csv", index_col=0))["CPI"]
    oecd = _monthly_index(pd.read_csv(RAW / "uk_oecd_cpi_1970_1988.csv", index_col=0))["CPI_OECD"]
    splice = pd.Timestamp("1988-01-01")
    back = oecd.loc[:splice] * ons.loc[splice] / oecd.loc[splice]
    return pd.concat([back.loc[: splice - pd.offsets.MonthBegin()], ons.loc[splice:]]).dropna()


def load_uk() -> pd.DataFrame:
    ons = _monthly_index(pd.read_csv(RAW / "uk_ons_monthly.csv", index_col=0))
    rate = _monthly_index(pd.read_csv(RAW / "uk_bank_rate.csv", index_col=0))["BANK_RATE"]
    us = _monthly_index(pd.read_csv(RAW / "fred_monthly.csv", index_col=0))

    out = pd.DataFrame(index=ons.index)
    out["output"] = 100 * np.log(ons["IOP"])
    log_cpi = 100 * np.log(uk_cpi()).reindex(out.index)
    out["prices"] = seasonally_adjust_log(log_cpi.dropna()).reindex(out.index)
    out["commod"] = 100 * np.log(us["PPIACO"]).reindex(out.index)
    out["rate"] = rate.reindex(out.index)
    cpi = uk_cpi().reindex(out.index)
    out["infl"] = 100 * (cpi / cpi.shift(12) - 1)  # 12-month change needs no seasonal adjustment
    out["unemp"] = ons["UNEMP"]
    gilt = _monthly_index(pd.read_csv(RAW / "uk_gilt_5y.csv", index_col=0))["GILT_5Y"]
    out["y5"] = gilt.reindex(out.index)
    neer = _monthly_index(pd.read_csv(RAW / "uk_neer_bis_narrow.csv", index_col=0))["NEER_NARROW"]
    out["fx"] = 100 * np.log(neer.reindex(out.index))  # higher = stronger pound
    out = out.join(uk_mp_surprises())
    return out


def load(country: str) -> pd.DataFrame:
    return {"US": load_us, "UK": load_uk}[country]()
