"""External-instrument (high-frequency surprise) identification of monetary
policy shocks: proxy SVAR and local projection IV.

Identifying assumptions (both estimators)
-----------------------------------------
Let e^m_t be the structural monetary policy shock and e^o_t the vector of all
other structural shocks. The instrument z_t (e.g. the change in a fed funds or
short-sterling futures rate in a narrow window around policy announcements,
summed to monthly frequency) must satisfy

  1. Relevance:  E[z_t e^m_t] = alpha != 0.
  2. Exogeneity: E[z_t e^o_t] = 0. z_t is correlated with the monetary shock
     only, not with demand, supply, oil or financial shocks in the same month.
     The narrow announcement window is what makes this plausible: little other
     news arrives in those 30 minutes. It fails if announcements reveal the
     central bank's private information about the economy (the "information
     effect", Nakamura and Steinsson 2018; Jarocinski and Karadi 2020;
     Miranda-Agrippino and Ricco 2021).
  3. For LP-IV additionally (Stock and Watson 2018, lead-lag exogeneity):
     E[z_t e_{t+j}] = 0 for all j != 0, possibly after conditioning on the lag
     controls. If z is serially correlated or predictable from past data,
     include lags of z (and the lags of all variables) as controls.

No timing (zero) restrictions are needed. In particular output and prices may
respond to the shock within the month, unlike the recursive VAR in src/var.py.

Policy indicator. Following Gertler and Karadi (2015) the policy variable can
be a 1- or 2-year government bond yield rather than the overnight policy rate.
The 1-year yield moves with forward guidance as well as with the current rate,
so it still measures the policy stance when the short rate is stuck at the
zero lower bound (2009-2015 US, 2009-2021 UK). Results are scaled so the
chosen policy indicator rises by 1 percentage point on impact.

Proxy SVAR (Stock and Watson 2012; Mertens and Ravn 2013; Gertler and Karadi 2015)
----------------------------------------------------------------------------------
Reduced-form VAR u_t = B e_t. Under 1 and 2, cov(u_t, z_t) = alpha * B[:, m],
so the impact column of the monetary shock is identified up to scale:

    b_i = cov(u_i, z) / cov(u_policy, z),   b_policy = 1.

This equals the 2SLS coefficient of u_i on u_policy instrumented by z (with a
constant). The IRF is then the VAR moving-average dynamics applied to b.
As in Gertler and Karadi, the VAR coefficients are estimated on the full
(long) sample and the covariances on the months where the instrument is
available (the "overlap"); months with a missing (NaN) instrument contribute
to the VAR but not to b.

First-stage strength: regression of u_policy on a constant and z over the
overlap, with heteroskedasticity-robust (HC1) standard errors; F = t^2. With
one instrument this is also the Montiel Olea and Pflueger (2013) effective F.
Stock-Yogo/Staiger-Stock rule of thumb: F < 10 signals a weak instrument and
the bands should not be trusted.

Inference. Two residual-based bootstraps that resample the VAR residuals AND
the instrument jointly, keeping their contemporaneous covariance, which is
what identifies b:
  * "wild": Mertens and Ravn (2013). u*_t = eta_t u_t, z*_t = eta_t z_t with
    the same Rademacher eta_t (+1/-1); missing instrument months stay missing.
    Jentsch and Lunsford (2019, AER comment) show this is not asymptotically
    valid under conditional heteroskedasticity (bands too narrow).
  * "mbb" (default): moving block bootstrap of Jentsch and Lunsford (2022,
    JBES). Blocks of (u_t, z_t, available_t) of length l are drawn with
    replacement; residuals are centred by their position-in-block means.
    Default block length l = round(5.03 * T^(1/4)) (their rule of thumb;
    about 22 months for T = 400). Because blocks move, the number of
    instrument months varies across draws when the instrument covers only part
    of the sample.
In both cases the bootstrap data are rebuilt recursively from the VAR
(fixed initial conditions, as in src/var.py), the VAR is re-estimated, and b
and the IRF recomputed. Bands are percentile intervals.

LP-IV (Stock and Watson 2018; Jorda, Schularick and Taylor 2015)
-----------------------------------------------------------------
For each horizon h, 2SLS of y_{t+h} - y_{t-1} on policy_t, instrumenting
policy_t with z_t, controlling for a constant and `lags` lags of the control
variables (default: all columns of df, which includes the response and the
policy indicator), plus optionally lags of z. The coefficient is the response
to a shock that raises the policy indicator by 1 point on impact, the same
population object as the normalised proxy-SVAR IRF if the VAR is correctly
specified (Plagborg-Moller and Wolf 2021). Standard errors follow src/lp.py:
both Newey-West (maxlags = h + 1) and HC1 are computed and the larger is used,
with Student-t critical values on nobs - regressors degrees of freedom.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.lp import _check_sample
from src.var import VARFit, fit_var


# ---------------------------------------------------------------- helpers

def _split_instrument(df: pd.DataFrame, instrument):
    """Return (df without instrument column, instrument as float array aligned to df)."""
    if isinstance(instrument, str):
        z = df[instrument]
        df = df.drop(columns=instrument)
    else:
        z = pd.Series(instrument)
        if len(z) == len(df) and not isinstance(instrument, pd.Series):
            z.index = df.index
        z = z.reindex(df.index)
    return df, z.to_numpy(dtype=float)


def _hc1_first_stage(x: np.ndarray, z: np.ndarray) -> dict:
    """Regress x on [1, z]; return coef, HC1 se, robust F = t^2, plain F, nobs."""
    n = len(x)
    Z = np.column_stack([np.ones(n), z])
    ZZi = np.linalg.inv(Z.T @ Z)
    beta = ZZi @ Z.T @ x
    e = x - Z @ beta
    meat = (Z * e[:, None] ** 2).T @ Z
    V = ZZi @ meat @ ZZi * n / (n - 2)
    se = np.sqrt(V[1, 1])
    s2 = e @ e / (n - 2)
    se_ols = np.sqrt(s2 * ZZi[1, 1])
    return {"coef": beta[1], "se_hc1": se, "F_robust": (beta[1] / se) ** 2,
            "F": (beta[1] / se_ols) ** 2, "nobs": n}


def _lag_coefs(fit: VARFit) -> np.ndarray:
    """(k, k*p) matrix [A_1, ..., A_p]."""
    k = len(fit.names)
    return np.hstack([fit.coefs[1 + i * k: 1 + (i + 1) * k].T for i in range(fit.p)])


def irf_from_impact(fit: VARFit, impact: np.ndarray, horizon: int) -> np.ndarray:
    """Propagate an impact vector through the VAR dynamics. Shape (horizon+1, k)."""
    k, p = len(fit.names), fit.p
    A = [fit.coefs[1 + i * k: 1 + (i + 1) * k].T for i in range(p)]
    irf = np.zeros((horizon + 1, k))
    irf[0] = impact
    for h in range(1, horizon + 1):
        for i in range(min(h, p)):
            irf[h] += A[i] @ irf[h - 1 - i]
    return irf


def _impact(resid: np.ndarray, z: np.ndarray, avail: np.ndarray, j: int):
    """b_i = cov(u_i, z) / cov(u_j, z) on the available months."""
    u = resid[avail]
    zz = z[avail]
    u = u - u.mean(axis=0)
    zz = zz - zz.mean()
    c = u.T @ zz
    return c / c[j]


def _simulate_fast(fit: VARFit, resid: np.ndarray) -> np.ndarray:
    """Recursive simulation with fixed initial conditions (same as src.var._simulate)."""
    k, p = len(fit.names), fit.p
    T = resid.shape[0]
    Abig = _lag_coefs(fit)                     # (k, k*p), columns ordered lag1, lag2, ...
    y = np.zeros((T + p, k))
    y[:p] = fit.data[:p]
    c = fit.coefs[0]
    for t in range(p, T + p):
        ylag = y[t - p:t][::-1].ravel()        # [y_{t-1}, ..., y_{t-p}]
        y[t] = c + resid[t - p] + Abig @ ylag
    return y


def default_block_length(T: int) -> int:
    """Jentsch and Lunsford (2022) rule of thumb: 5.03 * T^(1/4)."""
    return int(round(5.03 * T ** 0.25))


# ---------------------------------------------------------------- proxy SVAR

def proxy_svar(df: pd.DataFrame, policy: str = "rate", instrument=None, p: int = 12,
               horizon: int = 48, reps: int = 500, level: float = 0.90,
               method: str = "mbb", block_length: int | None = None,
               seed: int = 0) -> dict:
    """Proxy SVAR impulse responses to a monetary shock that raises `policy` by 1 point.

    df          VAR variables, complete monthly index, no missing values. Slice
                it to the VAR sample (the long sample, as in Gertler-Karadi).
    instrument  pd.Series aligned on df's index (NaN outside its coverage), an
                array of len(df), or the name of a column of df (that column is
                then dropped from the VAR).
    method      "mbb" (Jentsch-Lunsford moving block, default) or "wild"
                (Mertens-Ravn Rademacher). reps=0 skips the bootstrap.

    Returns dict with
      point (H+1, k), lo, hi, draws (reps, H+1, k), names, impact (k,),
      first_stage {coef, se_hc1, F_robust, F, nobs}, n_instrument,
      instrument_span (first, last month used), fit, method, block_length,
      n_failed (bootstrap draws discarded: fewer than 24 instrument months or
      zero first-stage covariance).
    """
    assert instrument is not None, "instrument is required"
    df, z = _split_instrument(df, instrument)
    _check_sample(df, list(df.columns))
    assert policy in df.columns, f"{policy} not in VAR variables"
    j = list(df.columns).index(policy)

    fit = fit_var(df, p)
    zr = z[p:]                                  # aligned with residual rows
    avail = ~np.isnan(zr)
    n_inst = int(avail.sum())
    assert n_inst >= 24, f"only {n_inst} instrument months overlap the VAR residuals"

    impact = _impact(fit.resid, zr, avail, j)
    point = irf_from_impact(fit, impact, horizon)
    fs = _hc1_first_stage(fit.resid[avail, j], zr[avail])
    used_idx = df.index[p:][avail]

    k = len(fit.names)
    T = fit.resid.shape[0]
    rng = np.random.default_rng(seed)
    draws = np.full((reps, horizon + 1, k), np.nan)
    n_failed = 0
    if method == "mbb":
        l = block_length or default_block_length(T)
        nblk = T - l + 1
        nb = int(np.ceil(T / l))
        # Position-in-block centring of the residuals (Jentsch-Lunsford 2022)
        pos_mean = np.stack([fit.resid[s:s + nblk].mean(axis=0) for s in range(l)])
    elif method == "wild":
        l = None
    else:
        raise ValueError("method must be 'mbb' or 'wild'")
    z0 = np.where(avail, zr, 0.0)

    for r in range(reps):
        if method == "wild":
            eta = rng.choice([-1.0, 1.0], size=T)
            u_b = fit.resid * eta[:, None]
            z_b = z0 * eta
            a_b = avail
        else:
            starts = rng.integers(0, nblk, nb)
            idx = (starts[:, None] + np.arange(l)[None, :]).ravel()[:T]
            u_b = fit.resid[idx] - np.tile(pos_mean, (nb, 1))[:T]
            z_b = z0[idx]
            a_b = avail[idx]
        if a_b.sum() < 24:
            n_failed += 1
            continue
        sim = _simulate_fast(fit, u_b)
        fb = fit_var(pd.DataFrame(sim, columns=fit.names), p)
        u = fb.resid[a_b] - fb.resid[a_b].mean(axis=0)
        zz = z_b[a_b] - z_b[a_b].mean()
        c = u.T @ zz
        if c[j] == 0:
            n_failed += 1
            continue
        draws[r] = irf_from_impact(fb, c / c[j], horizon)

    if reps:
        a = (1 - level) / 2
        lo = np.nanquantile(draws, a, axis=0)
        hi = np.nanquantile(draws, 1 - a, axis=0)
    else:
        lo = hi = np.full_like(point, np.nan)
    return {"point": point, "lo": lo, "hi": hi, "draws": draws, "names": fit.names,
            "impact": impact, "first_stage": fs, "n_instrument": n_inst,
            "instrument_span": (used_idx[0], used_idx[-1]), "fit": fit,
            "method": method, "block_length": l, "n_failed": n_failed, "level": level}


# ---------------------------------------------------------------- LP-IV

def _iv_fit(y, x, z, W, maxlags):
    """Just-identified 2SLS of y on [x, W] with instruments [z, W] (W includes the constant).

    Returns beta_x, se_hac (Bartlett, maxlags, no small-sample factor, as
    statsmodels' OLS HAC default), se_hc1, df_resid. With z = x this is OLS
    and reproduces statsmodels' HAC and HC1 standard errors exactly.
    """
    n = len(y)
    X = np.column_stack([x, W])
    Z = np.column_stack([z, W])
    ZX = Z.T @ X
    beta = np.linalg.solve(ZX, Z.T @ y)
    e = y - X @ beta
    ZXi = np.linalg.inv(ZX)
    g = Z * e[:, None]
    S = g.T @ g
    kreg = X.shape[1]
    V1 = ZXi @ S @ ZXi.T * n / (n - kreg)
    for L in range(1, maxlags + 1):
        w = 1 - L / (maxlags + 1)
        G = g[L:].T @ g[:-L]
        S = S + w * (G + G.T)
    Vh = ZXi @ S @ ZXi.T
    return beta[0], np.sqrt(Vh[0, 0]), np.sqrt(V1[0, 0]), n - kreg


def lp_iv(df: pd.DataFrame, response: str, policy: str = "rate", instrument=None,
          controls=None, lags: int = 12, horizon: int = 48, instrument_lags: int = 0,
          level: float = 0.90) -> dict:
    """Local projection IV response of `response` to a shock raising `policy` by 1 point.

    df          variables, complete monthly index, no missing values in the
                columns used (instrument excepted).
    instrument  pd.Series on df's index (NaN outside its coverage), array of
                len(df), or the name of a column of df.
    controls    variables entering through lags 1..`lags` (default: all columns
                of df other than the instrument). `response` and `policy` are
                always included (lag augmentation, Montiel Olea and
                Plagborg-Moller 2021).
    instrument_lags  number of lags of z added as controls (default 0).

    At each h the sample is the months t with y_{t+h}, all lags and z_t (and
    its lags) available inside df. Returns dict of arrays of length horizon+1:
      point, se_hac (NW, maxlags h+1), se_hc1, se = max, tcrit, lo, hi, nobs,
      F_robust (HC1 first-stage F of policy_t on z_t given the controls), F.
    """
    assert instrument is not None, "instrument is required"
    df, z = _split_instrument(df, instrument)
    if controls is None:
        controls = list(df.columns)
    controls = list(dict.fromkeys(list(controls) + [response, policy]))
    used = list(dict.fromkeys(controls + [response, policy]))
    _check_sample(df, used)

    zs = pd.Series(z, index=df.index)
    base = pd.DataFrame(index=df.index)
    base["x"] = df[policy]
    base["z"] = zs
    for lag in range(1, lags + 1):
        for c in controls:
            base[f"{c}_l{lag}"] = df[c].shift(lag)
    for lag in range(1, instrument_lags + 1):
        base[f"z_l{lag}"] = zs.shift(lag)

    n = horizon + 1
    keys = ("point", "se_hac", "se_hc1", "se", "tcrit", "F_robust", "F")
    out = {k: np.empty(n) for k in keys}
    out["nobs"] = np.empty(n, dtype=int)
    for h in range(n):
        d = base.copy()
        d["y"] = df[response].shift(-h) - df[response].shift(1)
        d = d.dropna()
        Wc = d.drop(columns=["x", "z", "y"]).to_numpy()
        W = np.column_stack([np.ones(len(d)), Wc])
        y, x, zz = d["y"].to_numpy(), d["x"].to_numpy(), d["z"].to_numpy()
        b, se_hac, se_hc1, dfr = _iv_fit(y, x, zz, W, h + 1)
        out["point"][h], out["se_hac"][h], out["se_hc1"][h] = b, se_hac, se_hc1
        out["se"][h] = max(se_hac, se_hc1)
        out["tcrit"][h] = stats.t.ppf(0.5 + level / 2, dfr)
        out["nobs"][h] = len(d)
        # First stage: x on z and W (OLS = IV with z instrumenting itself)
        g, _, g_hc1, _ = _iv_fit(x, zz, zz, W, 0)
        out["F_robust"][h] = (g / g_hc1) ** 2
        Xf = np.column_stack([zz, W])
        coef, *_ = np.linalg.lstsq(Xf, x, rcond=None)
        e = x - Xf @ coef
        s2 = e @ e / (len(x) - Xf.shape[1])
        se_ols = np.sqrt(s2 * np.linalg.inv(Xf.T @ Xf)[0, 0])
        out["F"][h] = (coef[0] / se_ols) ** 2
    out["lo"] = out["point"] - out["tcrit"] * out["se"]
    out["hi"] = out["point"] + out["tcrit"] * out["se"]
    return out
