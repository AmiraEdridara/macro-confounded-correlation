"""Tests for the local projection estimator."""
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from src.lp import local_projection
from src.var import VARFit, impulse_response


def _simulate_var1(T=20000, seed=1):
    """Recursive VAR(1) in (x, r): r is ordered last, so x does not respond
    to the r shock on impact."""
    rng = np.random.default_rng(seed)
    A = np.array([[0.5, -0.3],
                  [0.2, 0.6]])
    B = np.array([[1.0, 0.0],      # structural impact matrix (lower triangular)
                  [0.5, 1.0]])
    y = np.zeros((T, 2))
    e = rng.standard_normal((T, 2))
    for t in range(1, T):
        y[t] = A @ y[t - 1] + B @ e[t]
    return pd.DataFrame(y, columns=["x", "r"]), A, B


def _true_irf(A, B, horizon):
    k = A.shape[0]
    fit = VARFit(np.vstack([np.zeros((1, k)), A.T]), None, B @ B.T, 1, ["x", "r"], None)
    return impulse_response(fit, horizon, "r")


def test_lp_recovers_true_recursive_irf():
    df, A, B = _simulate_var1()
    true = _true_irf(A, B, 4)
    lp = local_projection(df, "x", shock="r", pre_shock=["x"], lags=1, horizon=4)
    # x(t-1) is a control, so the LP coefficient on r(t) is the level response of x(t+h)
    np.testing.assert_allclose(lp["point"][0], 0.0, atol=1e-10)
    np.testing.assert_allclose(lp["point"], true[:, 0], atol=0.03)
    assert np.all(lp["se"][1:] > 0)


def test_h0_matches_manual_ols_with_hac():
    df, _, _ = _simulate_var1(T=600, seed=3)
    lp = local_projection(df, "r", shock="r", pre_shock=["x"], lags=2, horizon=2)
    for h in (0, 2):
        d = pd.DataFrame({"y": df["r"].shift(-h) - df["r"].shift(1), "r": df["r"], "x_t": df["x"],
                          "x1": df["x"].shift(1), "r1": df["r"].shift(1),
                          "x2": df["x"].shift(2), "r2": df["r"].shift(2)}).dropna()
        ref = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(
            cov_type="HAC", cov_kwds={"maxlags": h + 1})
        ref1 = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(cov_type="HC1")
        assert lp["point"][h] == pytest.approx(ref.params["r"], abs=1e-10)
        assert lp["se_hac"][h] == pytest.approx(ref.bse["r"], abs=1e-10)
        assert lp["se_hc1"][h] == pytest.approx(ref1.bse["r"], abs=1e-10)
        tcrit = stats.t.ppf(0.95, ref.df_resid)
        se = max(ref.bse["r"], ref1.bse["r"])
        assert lp["hi"][h] - lp["point"][h] == pytest.approx(tcrit * se)
        assert lp["point"][h] - lp["lo"][h] == pytest.approx(tcrit * se)
    # The rate's own impact response is 1 by construction (y(t) - y(t-1) on r(t) with r(t-1) controlled)
    assert lp["point"][0] == pytest.approx(1.0)


def _simulate_var1_3(T=600, seed=5):
    rng = np.random.default_rng(seed)
    A = np.array([[0.5, -0.2, 0.1], [0.2, 0.6, 0.0], [0.1, 0.3, 0.4]])
    B = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.2, -0.8, 1.0]])
    y = np.zeros((T, 3))
    e = rng.standard_normal((T, 3))
    for t in range(1, T):
        y[t] = A @ y[t - 1] + B @ e[t]
    return pd.DataFrame(y, columns=["x", "r", "f"])


def test_lagged_only_control_matches_manual_ols():
    """lagged_only=['f']: f enters through its lags but not at time t."""
    df = _simulate_var1_3()
    lp = local_projection(df, "x", shock="r", pre_shock=["x"], lags=2, horizon=3, lagged_only=["f"])
    for h in (0, 3):
        d = pd.DataFrame({"y": df["x"].shift(-h) - df["x"].shift(1), "r": df["r"], "x_t": df["x"]})
        for lag in (1, 2):
            for c in ("x", "r", "f"):
                d[f"{c}{lag}"] = df[c].shift(lag)
        d = d.dropna()
        ref = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(
            cov_type="HAC", cov_kwds={"maxlags": h + 1})
        assert lp["point"][h] == pytest.approx(ref.params["r"], abs=1e-10)
        assert lp["se_hac"][h] == pytest.approx(ref.bse["r"], abs=1e-10)


def test_lagged_only_recovers_true_irf_with_variable_ordered_after_shock():
    """True DGP: recursive (x, r, f) with f after r, so f reacts to the r shock on
    impact. LP with f lagged-only recovers the true response of x to the r shock."""
    rng = np.random.default_rng(11)
    A = np.array([[0.5, -0.2, 0.1], [0.2, 0.6, 0.0], [0.1, 0.3, 0.4]])
    B = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.2, -0.8, 1.0]])
    T = 20000
    y = np.zeros((T, 3))
    e = rng.standard_normal((T, 3))
    for t in range(1, T):
        y[t] = A @ y[t - 1] + B @ e[t]
    df = pd.DataFrame(y, columns=["x", "r", "f"])
    fit = VARFit(np.vstack([np.zeros((1, 3)), A.T]), None, B @ B.T, 1, ["x", "r", "f"], None)
    true = impulse_response(fit, 4, "r")
    lp = local_projection(df, "x", shock="r", pre_shock=["x"], lags=1, horizon=4, lagged_only=["f"])
    np.testing.assert_allclose(lp["point"], true[:, 0], atol=0.03)
    # Wrongly treating f(t) as a pre-shock control absorbs part of the shock and biases the IRF
    bad = local_projection(df, "x", shock="r", pre_shock=["x", "f"], lags=1, horizon=4)
    assert np.max(np.abs(bad["point"] - true[:, 0])) > 0.05


def _simulate_var2_4(T, seed):
    """Stable recursive VAR(2) in (y1, y2, y3, r), r ordered last."""
    rng = np.random.default_rng(seed)
    A1 = np.array([[0.6, 0.1, 0.0, -0.2],
                   [0.1, 0.5, 0.1, -0.1],
                   [0.0, 0.2, 0.4, 0.1],
                   [0.1, 0.2, 0.1, 0.7]])
    A2 = np.array([[0.1, 0.0, 0.0, -0.1],
                   [0.0, 0.2, 0.0, 0.0],
                   [0.0, 0.0, 0.1, 0.0],
                   [0.0, 0.1, 0.0, 0.1]])
    B = np.array([[1.0, 0.0, 0.0, 0.0],
                  [0.3, 1.0, 0.0, 0.0],
                  [0.2, 0.1, 1.0, 0.0],
                  [0.4, 0.5, 0.2, 0.8]])
    comp = np.block([[A1, A2], [np.eye(4), np.zeros((4, 4))]])
    assert np.max(np.abs(np.linalg.eigvals(comp))) < 0.95
    y = np.zeros((T, 4))
    e = rng.standard_normal((T, 4))
    for t in range(2, T):
        y[t] = A1 @ y[t - 1] + A2 @ y[t - 2] + B @ e[t]
    names = ["y1", "y2", "y3", "r"]
    idx = pd.date_range("1900-01-01", periods=T, freq="MS")
    fit = VARFit(np.vstack([np.zeros((1, 4)), A1.T, A2.T]), None, B @ B.T, 2, names, None)
    return pd.DataFrame(y, columns=names, index=idx), fit


def test_lp_recovers_var2_irf_to_h12_and_nobs():
    T, lags, H = 20000, 2, 12
    df, fit = _simulate_var2_4(T, seed=21)
    true = impulse_response(fit, H, "r")
    for j, var in enumerate(["y1", "y2"]):
        lp = local_projection(df, var, shock="r", pre_shock=["y1", "y2", "y3"], lags=lags, horizon=H)
        assert np.max(np.abs(lp["point"] - true[:, j])) < 0.06
        assert np.max(np.abs(true[:, j])) > 0.15  # non-trivial response to recover
        # Each horizon uses exactly the months whose lags and lead lie inside df
        np.testing.assert_array_equal(lp["nobs"], T - lags - np.arange(H + 1))


def test_reported_se_is_max_of_hac_and_hc1():
    df, _ = _simulate_var2_4(400, seed=4)
    lp = local_projection(df, "y1", shock="r", pre_shock=["y1", "y2", "y3"], lags=2, horizon=12)
    np.testing.assert_array_equal(lp["se"], np.maximum(lp["se_hac"], lp["se_hc1"]))
    assert np.all(lp["se"] >= lp["se_hac"]) and np.all(lp["se"] >= lp["se_hc1"])
    assert np.all(lp["tcrit"] > stats.norm.ppf(0.95))


def test_lp_rejects_gaps_and_missing_values():
    df, _ = _simulate_var2_4(300, seed=2)
    kw = dict(shock="r", pre_shock=["y1", "y2", "y3"], lags=2, horizon=2)
    with pytest.raises(AssertionError):
        local_projection(df.drop(df.index[100]), "y1", **kw)     # missing month
    bad = df.copy()
    bad.iloc[50, 0] = np.nan
    with pytest.raises(AssertionError):
        local_projection(bad, "y1", **kw)
