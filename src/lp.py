"""Local projections (Jorda, 2005) with recursive identification.

For each horizon h = 0..H, I run one OLS regression

    y_{t+h} - y_{t-1} = a_h + b_h * rate_t + sum_j g_hj * x_{j,t}
                        + sum_{l=1..p} d_hl' * Z_{t-l} + e_{t+h}

where x_{j,t} are the variables ordered before the rate (output, prices,
commodity prices), measured in the same month t, and Z collects p lags of all
variables including the rate. b_h is the response of y at horizon h.

Identification is the same as in the recursive VAR (src/var.py, Christiano,
Eichenbaum and Evans 1999): the rate is ordered last, so the central bank can
react to output, prices and commodity prices within the month, but a policy
shock does not move those variables until the next month. Under this
assumption the policy shock is the part of rate_t that is not explained by
the contemporaneous pre-shock variables and the lags. By Frisch-Waugh-Lovell,
b_h is the regression of y_{t+h} - y_{t-1} on exactly that residual. The
residual moves rate_t one-for-one, so b_h is already the response to a shock
that raises the rate by 1 percentage point on impact: no rescaling is needed.
(In the VAR this corresponds to scaling the Cholesky shock so the rate's own
impact response is 1.) With the same lags and controls, the LP and the VAR
estimate the same impulse response at h = 0 and the same population object at
all horizons if the VAR is correctly specified (Plagborg-Moller and Wolf,
2021). LPs impose fewer restrictions at longer horizons, at the cost of
higher variance.

Since y_{t-1} is among the lag controls, using y_{t+h} - y_{t-1} or the
level y_{t+h} gives the same b_h; the difference form just makes the
dependent variable stationary-looking. If y is ordered before the rate, its
h = 0 response is zero by construction, as in the VAR.

Standard errors. Residuals e_{t+h} are serially correlated (MA(h) under the
null) because the forecast horizons overlap, which motivates Newey-West (HAC)
errors with maxlags = h + 1. But Newey-West is biased downwards in small
samples, and in the short UK 1992-2007 sample (about 120-160 observations for
about 50 regressors) it came out smaller than plain OLS errors at long
horizons. Montiel Olea and Plagborg-Moller (2021, Econometrica) show that in a
lag-augmented LP (the lags of the response and shock are controls, as here)
heteroskedasticity-robust HC1 errors are valid without any HAC correction.
That result needs the horizon to be small relative to the sample, so in the
1992-2007 sample (h/T up to about 0.4 at h=48) bands beyond about 24 months
should be treated as indicative only.
To be conservative I compute both and report the LARGER:

    se = max(se_hac, se_hc1)

Bands are point -/+ t_crit * se, with t_crit the Student-t critical value
(two-sided, 90% by default) on the regression's residual degrees of freedom
(nobs - number of regressors), not the normal 1.645. Both se_hac and se_hc1
are returned for transparency. Point estimates are plain OLS and do not
depend on the choice of standard error.

Lagged-only controls: `lagged_only` names extra variables that enter only
through their p lags, not at time t. This is the LP counterpart of a VAR in
which those variables are ordered AFTER the shock variable: they may respond
to the shock within the month, so their time-t values are not controls (they
would absorb part of the shock), but their past values are in the central
bank's information set. Example: the UK exchange rate ordered after Bank Rate.
With the default (empty) the regression is exactly as before.

Sample: the caller must slice `df` to the estimation sample. Leads and lags
never come from outside `df`: the first `lags` months only provide lags, and
the outcome y_{t+h} must also lie inside `df` (with a sample ending in
2007-12, the last outcome month is 2007-12). So with T rows the regression at
horizon h uses exactly nobs = T - lags - h observations. `lp_design` asserts
that `df` has a complete monthly (month-start) DatetimeIndex, or a unit-step
RangeIndex for simulated data, and no missing values in the columns used, so
leads and lags cannot silently misalign across gaps.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def _check_sample(df: pd.DataFrame, cols: list) -> None:
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        full = pd.date_range(idx[0], periods=len(idx), freq="MS")
        assert idx.equals(full), "df index must be a complete monthly (MS) range with no gaps"
    else:
        assert isinstance(idx, pd.RangeIndex) and idx.step == 1, \
            "df index must be a monthly DatetimeIndex or a unit-step RangeIndex"
    missing = df[cols].isna().to_numpy().any()
    assert not missing, f"missing values in {cols}; slice the sample so it has none"


def lp_design(df: pd.DataFrame, response: str, h: int, shock: str = "rate",
              pre_shock=("output", "prices", "commod"), lags: int = 12,
              lagged_only=()) -> pd.DataFrame:
    """Build the regression frame for horizon h. Column 'y' is the outcome."""
    cols = list(dict.fromkeys(list(pre_shock) + [shock] + list(lagged_only)))
    _check_sample(df, list(dict.fromkeys(cols + [response])))
    d = pd.DataFrame(index=df.index)
    d["y"] = df[response].shift(-h) - df[response].shift(1)
    d[shock] = df[shock]
    for c in pre_shock:
        d[f"{c}_t"] = df[c]
    for lag in range(1, lags + 1):
        for c in cols:
            d[f"{c}_l{lag}"] = df[c].shift(lag)
    return d.dropna()


def local_projection(df: pd.DataFrame, response: str, shock: str = "rate",
                     pre_shock=("output", "prices", "commod"), lags: int = 12,
                     horizon: int = 48, level: float = 0.90, lagged_only=()) -> dict:
    """Jorda local projection impulse response of `response` to a 1-unit
    recursively identified shock in `shock`.

    Returns a dict of arrays of length horizon + 1:
      point          OLS coefficient on the shock
      se_hac         Newey-West, maxlags = h + 1
      se_hc1         heteroskedasticity-robust HC1
      se             max(se_hac, se_hc1), used for the bands
      tcrit          two-sided Student-t critical value at `level`, df = nobs - regressors
      lo, hi         point -/+ tcrit * se
      nobs           observations at each horizon (= len(df) - lags - h)
    `lagged_only`: variables controlled for by their lags only (see module docstring).
    """
    n = horizon + 1
    out = {k: np.empty(n) for k in ("point", "se_hac", "se_hc1", "se", "tcrit")}
    out["nobs"] = np.empty(n, dtype=int)
    for h in range(n):
        d = lp_design(df, response, h, shock, pre_shock, lags, lagged_only)
        X = sm.add_constant(d.drop(columns="y"))
        model = sm.OLS(d["y"], X)
        hac = model.fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        hc1 = model.fit(cov_type="HC1")
        out["point"][h] = hac.params[shock]
        out["se_hac"][h], out["se_hc1"][h] = hac.bse[shock], hc1.bse[shock]
        out["se"][h] = max(out["se_hac"][h], out["se_hc1"][h])
        out["tcrit"][h] = stats.t.ppf(0.5 + level / 2, hac.df_resid)
        out["nobs"][h] = int(hac.nobs)
    out["lo"] = out["point"] - out["tcrit"] * out["se"]
    out["hi"] = out["point"] + out["tcrit"] * out["se"]
    return out
