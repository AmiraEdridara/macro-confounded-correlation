"""Tests for the external-instrument estimators (proxy SVAR and LP-IV)."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.sandbox.regression.gmm import IV2SLS

from src.proxy import (_simulate_fast, _union_ar, ar_confidence_set, irf_from_impact, lp_iv,
                       proxy_ar_set, proxy_svar)
from src.var import VARFit, fit_var
from src.var import _simulate as var_simulate

NAMES = ["y1", "y2", "y3", "r"]
A1 = np.array([[0.6, 0.1, 0.0, -0.2],
               [0.1, 0.5, 0.1, -0.1],
               [0.0, 0.2, 0.4, 0.1],
               [0.1, 0.2, 0.1, 0.7]])
A2 = np.array([[0.1, 0.0, 0.0, -0.1],
               [0.0, 0.2, 0.0, 0.0],
               [0.0, 0.0, 0.1, 0.0],
               [0.0, 0.1, 0.0, 0.1]])
# Non-recursive impact matrix: column 3 is the monetary shock. It moves y1 and y2
# on impact, which a recursive ordering with r last would rule out.
B = np.array([[1.0, 0.0, 0.0, -0.4],
              [0.3, 1.0, 0.0, -0.3],
              [0.2, 0.1, 1.0, 0.5],
              [0.4, 0.5, 0.2, 0.8]])
TRUE_IMPACT = B[:, 3] / B[3, 3]


def _simulate(T, seed, instrument_noise=0.5, pure_noise=False):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((T, 4))
    y = np.zeros((T, 4))
    for t in range(2, T):
        y[t] = A1 @ y[t - 1] + A2 @ y[t - 2] + B @ e[t]
    idx = pd.date_range("1900-01-01", periods=T, freq="MS")
    noise = instrument_noise * rng.standard_normal(T)
    z = noise if pure_noise else e[:, 3] + noise
    return pd.DataFrame(y, columns=NAMES, index=idx), pd.Series(z, index=idx, name="z")


def _true_irf(horizon):
    fit = VARFit(np.vstack([np.zeros((1, 4)), A1.T, A2.T]), None, None, 2, NAMES, None)
    return irf_from_impact(fit, TRUE_IMPACT, horizon)


@pytest.fixture(scope="module")
def big():
    return _simulate(20000, seed=7)


def test_proxy_svar_recovers_impact_and_irf(big):
    df, z = big
    res = proxy_svar(df, "r", z, p=2, horizon=12, reps=0)
    assert res["impact"][3] == pytest.approx(1.0)
    np.testing.assert_allclose(res["impact"], TRUE_IMPACT, atol=0.03)
    np.testing.assert_allclose(res["point"], _true_irf(12), atol=0.05)
    assert res["first_stage"]["F_robust"] > 1000
    assert res["n_instrument"] == len(df) - 2


def test_impact_equals_2sls_of_residuals_on_policy_residual():
    df, z = _simulate(500, seed=3)
    res = proxy_svar(df, "r", z, p=2, horizon=0, reps=0)
    u = res["fit"].resid
    zz = z.to_numpy()[2:]
    for i in range(4):
        ref = IV2SLS(u[:, i], sm.add_constant(u[:, 3]), sm.add_constant(zz)).fit()
        assert res["impact"][i] == pytest.approx(ref.params[1], abs=1e-10)


def test_instrument_on_shorter_span(big):
    """Gertler-Karadi practice: VAR on the full sample, first stage on the overlap."""
    df, z = big
    z_short = z.copy()
    z_short.iloc[:12000] = np.nan
    res = proxy_svar(df, "r", z_short, p=2, horizon=12, reps=0)
    assert res["n_instrument"] == 8000
    assert res["instrument_span"] == (df.index[12000], df.index[-1])
    np.testing.assert_allclose(res["impact"], TRUE_IMPACT, atol=0.05)
    np.testing.assert_allclose(res["point"], _true_irf(12), atol=0.06)
    # The VAR still uses the whole sample
    assert res["fit"].resid.shape[0] == len(df) - 2
    lp = lp_iv(df, "y1", "r", z_short, lags=2, horizon=4)
    np.testing.assert_array_equal(lp["nobs"], 8000 - np.arange(5))


def test_instrument_as_column_name(big):
    df, z = big
    a = proxy_svar(df.iloc[:2000], "r", z.iloc[:2000], p=2, horizon=4, reps=0)
    b = proxy_svar(df.iloc[:2000].assign(z=z.iloc[:2000]), "r", "z", p=2, horizon=4, reps=0)
    np.testing.assert_allclose(a["point"], b["point"])


def test_first_stage_f_strong_vs_noise():
    df, z = _simulate(600, seed=5)
    strong = proxy_svar(df, "r", z, p=2, horizon=0, reps=0)["first_stage"]
    df, zn = _simulate(600, seed=5, pure_noise=True)
    weak = proxy_svar(df, "r", zn, p=2, horizon=0, reps=0)["first_stage"]
    assert strong["F_robust"] > 100
    assert weak["F_robust"] < 10
    lp_s = lp_iv(df, "y1", "r", z, lags=2, horizon=0)
    lp_w = lp_iv(df, "y1", "r", zn, lags=2, horizon=0)
    assert lp_s["F_robust"][0] > 100 and lp_w["F_robust"][0] < 10


def test_fast_simulator_matches_var_module():
    df, _ = _simulate(300, seed=2)
    fit = fit_var(df, 3)
    np.testing.assert_allclose(_simulate_fast(fit, fit.resid), var_simulate(fit, fit.resid), atol=1e-10)


@pytest.mark.parametrize("method", ["mbb", "wild"])
def test_bootstrap_bands(method):
    df, z = _simulate(400, seed=11)
    z.iloc[:100] = np.nan
    res = proxy_svar(df, "r", z, p=2, horizon=12, reps=60, method=method, seed=1)
    assert res["draws"].shape == (60, 13, 4)
    assert np.all(res["lo"] <= res["hi"])
    np.testing.assert_allclose(res["lo"][0, 3], 1.0)   # normalisation holds in every draw
    np.testing.assert_allclose(res["hi"][0, 3], 1.0)
    true = _true_irf(12)
    inside = (res["lo"] <= true) & (true <= res["hi"])
    assert inside.mean() > 0.7


def test_lp_iv_recovers_true_irf(big):
    df, z = big
    true = _true_irf(6)
    for j, var in enumerate(["y1", "y2"]):
        lp = lp_iv(df, var, "r", z, lags=2, horizon=6)
        for h in (0, 2, 6):
            assert lp["point"][h] == pytest.approx(true[h, j], abs=0.06)
        assert np.all(lp["se"] == np.maximum(lp["se_hac"], lp["se_hc1"]))
    # Policy's own impact response is 1 by construction
    lp = lp_iv(df, "r", "r", z, lags=2, horizon=0)
    assert lp["point"][0] == pytest.approx(1.0)


def test_lp_iv_matches_statsmodels_references():
    df, z = _simulate(500, seed=9)
    h, lags = 3, 2
    lp = lp_iv(df, "y1", "r", z, lags=lags, horizon=h, instrument_lags=1)
    d = pd.DataFrame({"y": df["y1"].shift(-h) - df["y1"].shift(1), "x": df["r"], "z": z})
    for lag in range(1, lags + 1):
        for c in NAMES:
            d[f"{c}{lag}"] = df[c].shift(lag)
    d["z1"] = z.shift(1)
    d = d.dropna()
    W = sm.add_constant(d.drop(columns=["y", "x", "z"]))
    ref = IV2SLS(d["y"], pd.concat([d[["x"]], W], axis=1), pd.concat([d[["z"]], W], axis=1)).fit()
    assert lp["point"][h] == pytest.approx(ref.params["x"], abs=1e-10)
    assert lp["nobs"][h] == len(d)
    # With z = x, 2SLS is OLS: standard errors must equal statsmodels' (as in src/lp.py)
    lp_ols = lp_iv(df, "y1", "r", df["r"], lags=lags, horizon=h)
    d2 = d.drop(columns=["z", "z1"])
    X = sm.add_constant(d2.drop(columns="y"))
    hac = sm.OLS(d2["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
    hc1 = sm.OLS(d2["y"], X).fit(cov_type="HC1")
    assert lp_ols["point"][h] == pytest.approx(hac.params["x"], abs=1e-10)
    assert lp_ols["se_hac"][h] == pytest.approx(hac.bse["x"], rel=1e-8)
    assert lp_ols["se_hc1"][h] == pytest.approx(hc1.bse["x"], rel=1e-8)


def test_rejects_gaps_and_missing_values(big):
    df, z = big
    df, z = df.iloc[:300], z.iloc[:300]
    with pytest.raises(AssertionError):
        proxy_svar(df.drop(df.index[100]), "r", z, p=2, reps=0)
    bad = df.copy()
    bad.iloc[50, 0] = np.nan
    with pytest.raises(AssertionError):
        lp_iv(bad, "y1", "r", z, lags=2, horizon=2)


# ---------------------------------------------------------------- AR sets

def _grid_accept(a, c, vaa, vac, vcc, crit, grid):
    g = a - grid * c
    return g ** 2 <= crit ** 2 * (vaa - 2 * grid * vac + grid ** 2 * vcc)


@pytest.mark.parametrize("a,c,vaa,vac,vcc,kind", [
    (2.0, 1.0, 0.3, 0.05, 0.04, "interval"),    # strong first stage (c^2/vcc = 25)
    (0.5, 0.3, 0.2, 0.01, 0.04, "rays"),        # weak, numerator significant
    (0.1, 0.1, 0.2, 0.00, 0.04, "all"),         # weak, nothing significant
])
def test_ar_set_matches_grid(a, c, vaa, vac, vcc, kind):
    crit = 1.645
    res = ar_confidence_set(a, c, vaa, vac, vcc, crit)
    assert res[0] == kind
    grid = np.linspace(-200, 200, 400001)
    acc = _grid_accept(a, c, vaa, vac, vcc, crit, grid)
    if kind == "interval":
        mine = (grid >= res[1]) & (grid <= res[2])
    elif kind == "rays":
        mine = (grid <= res[1]) | (grid >= res[2])
    else:
        mine = np.ones_like(grid, dtype=bool)
    assert (mine != acc).sum() <= 2               # grid points exactly at the boundary
    assert _grid_accept(a, c, vaa, vac, vcc, crit, np.array([a / c]))[0]  # point is always in


def test_union_ar_matches_grid():
    grid = np.linspace(-50, 50, 100001)
    def member(s):
        if s[0] == "interval":
            return (grid >= s[1]) & (grid <= s[2])
        if s[0] == "rays":
            return (grid <= s[1]) | (grid >= s[2])
        return np.ones_like(grid, dtype=bool)
    sets = [("interval", -1.0, 2.0), ("interval", 0.0, 3.0), ("rays", -1.5, 4.0),
            ("rays", -3.0, 1.0), ("rays", 0.5, 6.0), ("all", -np.inf, np.inf)]
    for s1 in sets:
        for s2 in sets:
            if not (member(s1) & member(s2) & (np.abs(grid - 0.0) < 0.6)).any() and "all" not in (s1[0], s2[0]):
                continue                              # both sets must share the point estimate
            u = _union_ar(s1, s2)
            assert ((member(s1) | member(s2)) != member(u)).sum() <= 2


def test_lp_iv_ar_bounds_match_statsmodels_ar_regression():
    """At the AR bound lambda, the robust t-stat on z in the OLS of y - lambda x on
    [z, W] equals the t critical value under the more lenient of NW and HC1."""
    df, z = _simulate(600, seed=4)
    h, lags = 2, 2
    lp = lp_iv(df, "y1", "r", z, lags=lags, horizon=h)
    assert lp["ar_kind"][h] == "interval"
    assert lp["ar_lo"][h] < lp["point"][h] < lp["ar_hi"][h]
    d = pd.DataFrame({"y": df["y1"].shift(-h) - df["y1"].shift(1), "x": df["r"], "z": z})
    for lag in range(1, lags + 1):
        for c in NAMES:
            d[f"{c}{lag}"] = df[c].shift(lag)
    d = d.dropna()
    X = sm.add_constant(d.drop(columns=["y", "x"]))
    for lam in (lp["ar_lo"][h], lp["ar_hi"][h]):
        m = sm.OLS(d["y"] - lam * d["x"], X)
        t_hac = m.fit(cov_type="HAC", cov_kwds={"maxlags": h + 1}).tvalues["z"]
        t_hc1 = m.fit(cov_type="HC1").tvalues["z"]
        assert min(abs(t_hac), abs(t_hc1)) == pytest.approx(lp["tcrit"][h], rel=1e-6)


def test_proxy_ar_set_strong_vs_weak():
    df, z = _simulate(600, seed=12)
    res = proxy_svar(df, "r", z, p=2, horizon=6, reps=200, seed=3)
    u = res["fit"].resid
    gamma = np.cov(u[:, 3], z.to_numpy()[2:], bias=True)[0, 1]
    assert res["gamma"] == pytest.approx(gamma)
    kind, lo, hi = proxy_ar_set(res, "y1", 4)
    assert kind == "interval" and lo < res["point"][4, 0] < hi
    df, zn = _simulate(600, seed=12, pure_noise=True)
    weak = proxy_svar(df, "r", zn, p=2, horizon=6, reps=200, seed=3)
    assert proxy_ar_set(weak, "y1", 4)[0] in ("rays", "all")
