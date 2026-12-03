"""Checks on the high-frequency-surprise section of run_analysis.py (fast: no bootstrap)."""
import numpy as np
import pandas as pd
import pytest

import run_analysis as ra
from src.load_data import load


@pytest.fixture(scope="module")
def data():
    return {c: load(c) for c in ("US", "UK")}


def test_us_primary_instrument_span(data):
    res = ra.hf_proxy_run("US", "1979-07", "jk_mp_pm", reps=0, df_all=data["US"])
    assert res["instrument_span"] == (pd.Timestamp("1990-02-01"), pd.Timestamp("2019-12-01"))
    assert res["n_instrument"] == 359           # every month Feb 1990 to Dec 2019
    assert res["names"] == ["output", "prices", "commod", "y2"]
    assert res["fit"].resid.shape[0] == len(data["US"].loc["1979-07":"2019-12"]) - ra.LAGS
    assert res["point"][0, 3] == pytest.approx(1.0)


def test_us_robustness_run_starts_after_initial_lags(data):
    res = ra.hf_proxy_run("US", "1990-01", "jk_mp_pm", reps=0, df_all=data["US"])
    assert res["instrument_span"][0] == pd.Timestamp("1991-01-01")
    assert res["n_instrument"] == 348


@pytest.mark.parametrize("inst", ["ukmpd_path", "ukmpd_target", "ukmpd_path_mpc"])
def test_uk_instrument_span_drops_unmeasured_months(data, inst):
    res = ra.hf_proxy_run("UK", "1982-01", inst, reps=0, df_all=data["UK"])
    assert res["instrument_span"] == (pd.Timestamp("1997-06-01"), pd.Timestamp("2019-12-01"))
    assert res["n_instrument"] == 271 - 3        # Jun 1997..Dec 2019 minus Jul 1998, Mar 2001, Apr 2003
    assert res["point"][0, 4] == pytest.approx(1.0)


def test_lp_iv_sample_starts_at_instrument(data):
    lp = ra.hf_lp_run("US", "1990-02", "jk_mp_pm", "prices", df_all=data["US"])
    assert lp["nobs"][0] == 359 and lp["nobs"][48] == 359 - 48
    lp = ra.hf_lp_run("UK", "1997-06", "ukmpd_path", "prices", df_all=data["UK"])
    assert lp["nobs"][0] == 268
    assert np.all(lp["F_robust"] > 0)


def test_us_primary_first_stage_sign(data):
    res = ra.hf_proxy_run("US", "1979-07", "jk_mp_pm", reps=0, df_all=data["US"])
    assert res["gamma"] > 0                       # a tightening surprise raises the 2-year yield
    assert res["first_stage"]["coef"] > 0


def test_known_surprise_months(data):
    assert data["US"].loc["2001-04-01", "jk_mp_pm"] == pytest.approx(-0.418, abs=1e-3)
    assert data["UK"].loc["2008-11-01", "ukmpd_target"] == pytest.approx(-0.516, abs=1e-3)


# Reported first-stage HC1 F values; a change means the data or timing changed.
@pytest.mark.parametrize("country,start,inst,F", [
    ("US", "1979-07", "jk_mp_pm", 5.52),
    ("US", "1979-07", "jk_pc1", 6.52),
    ("UK", "1982-01", "ukmpd_path", 2.35),
    ("UK", "1982-01", "ukmpd_target", 3.19),
])
def test_pinned_first_stage_f(data, country, start, inst, F):
    res = ra.hf_proxy_run(country, start, inst, reps=0, df_all=data[country])
    assert res["first_stage"]["F_robust"] == pytest.approx(F, abs=0.02)


def test_policy_rate_diagnostic_and_drop_largest(data):
    assert ra.hf_policy_rate_first_stage("US", "1979-07", "jk_mp_pm", df_all=data["US"])["F_robust"] \
        == pytest.approx(28.66, abs=0.05)
    assert ra.hf_policy_rate_first_stage("UK", "1982-01", "ukmpd_target", df_all=data["UK"])["F_robust"] \
        == pytest.approx(15.02, abs=0.05)
    fs, months = ra.hf_drop_largest_first_stage("US", "1979-07", "jk_mp_pm", df_all=data["US"])
    assert pd.Timestamp("2001-04-01") in months and len(months) == ra.N_DROP
    assert fs["F_robust"] == pytest.approx(1.16, abs=0.02)
