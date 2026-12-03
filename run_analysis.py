"""Does raising interest rates lower inflation? US and UK evidence.

Three steps, each adding a layer of control for confounding:

1. Naive correlation between the policy rate and inflation
2. Regressions of future inflation on today's rate, with and without controls
3. Recursive VARs, adding confounders one at a time, to trace the response
   of the price level to a +1 percentage point interest rate shock

Usage:
    python run_analysis.py            # full run, 500 bootstrap draws
    python run_analysis.py --quick    # 100 draws, for a fast check
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.load_data import load
from src.var import bootstrap_irf
from src.lp import local_projection

OUT = Path(__file__).resolve().parent / "results"
LAGS = 12
HORIZON = 48
REPS = 100 if "--quick" in sys.argv else 500

SAMPLES = {
    # Main samples end in 2007, before rates hit zero and QE took over
    "US": [("1965-01", "2007-12", "main"), ("1984-01", "2007-12", "post-Volcker")],
    "UK": [("1975-01", "2007-12", "main"), ("1992-10", "2007-12", "inflation targeting")],
}

SPECS = {
    "A: prices + rate": ["prices", "rate"],
    "B: + output": ["output", "prices", "rate"],
    "C: + commodity prices": ["output", "prices", "commod", "rate"],
}
RATE_NAME = {"US": "Fed funds rate", "UK": "Bank Rate"}

# Major oil supply shocks: OPEC embargo, Iranian revolution / Iran-Iraq war,
# Gulf War. Each window runs from the shock to when oil prices settled.
OIL_SHOCKS = [("1973-10", "1975-06"), ("1979-01", "1981-06"), ("1990-08", "1991-06")]


def outside_oil_shocks(index: pd.DatetimeIndex) -> np.ndarray:
    keep = np.ones(len(index), dtype=bool)
    for start, end in OIL_SHOCKS:
        keep &= ~((index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end) + pd.offsets.MonthEnd(0)))
    return keep


def naive_correlations(df: pd.DataFrame, exclude_shocks: bool = False) -> dict:
    out = {}
    for label, h in [("same month", 0), ("inflation 12m later", 12), ("inflation 24m later", 24)]:
        d = pd.DataFrame({"rate": df["rate"], "infl": df["infl"].shift(-h)}).dropna()
        if exclude_shocks:
            d = d[_window_clear(d.index, h)]
        out[label] = d["rate"].corr(d["infl"])
    return out


def _window_clear(index: pd.DatetimeIndex, h: int) -> np.ndarray:
    """True where months t-12 to t+h (inputs and outcome) avoid every oil shock."""
    shocks = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in OIL_SHOCKS]
    clear = []
    for t in index:
        lo, hi = t - pd.DateOffset(months=12), t + pd.DateOffset(months=h)
        clear.append(all(hi < s or lo > e for s, e in shocks))
    return np.array(clear)


def forecast_regression(df: pd.DataFrame, h: int, controls: bool, exclude_shocks: bool = False,
                        fx_control: bool = False):
    """Regress inflation h months ahead on today's rate (Newey-West errors).
    `fx_control` (UK only) adds the 12-month log change in the sterling
    effective exchange rate to the controls; the default leaves earlier
    results unchanged."""
    d = pd.DataFrame({"y": df["infl"].shift(-h), "rate": df["rate"]})
    if controls:
        d["infl"] = df["infl"]
        d["infl_l12"] = df["infl"].shift(12)
        d["unemp"] = df["unemp"]
        d["output_growth"] = df["output"].diff(12)
        d["commod_growth"] = df["commod"].diff(12)
    if fx_control:
        d["fx_growth"] = df["fx"].diff(12)
    d = d.dropna()
    if exclude_shocks:
        d = d[_window_clear(d.index, h)]
    res = sm.OLS(d["y"], sm.add_constant(d.drop(columns="y"))).fit(
        cov_type="HAC", cov_kwds={"maxlags": h + 1})
    return res.params["rate"], res.bse["rate"], int(res.nobs)


def summarise(boot: dict, var: str, horizons=(12, 24, 36, 48)) -> dict:
    j = boot["names"].index(var)
    out = {}
    for h in horizons:
        draws = boot["draws"][:, h, j]
        lo, hi = np.percentile(draws, [5, 95])
        out[h] = (boot["point"][h, j], lo, hi)
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    lines, rows = [], []
    boots = {}

    for country, samples in SAMPLES.items():
        df_all = load(country)
        for start, end, label in samples:
            df = df_all.loc[start:end]
            lines.append(f"\n=== {country} {start} to {end} ({label}) ===")

            lines.append("Naive correlation of rate with inflation:")
            for k, v in naive_correlations(df).items():
                lines.append(f"  {k:22s} {v:+.2f}")

            lines.append("Effect of +1pp rate today on inflation h months ahead (pp):")
            for h in (12, 24):
                for ctrl in (False, True):
                    b, se, n = forecast_regression(df, h, ctrl)
                    tag = "with controls" if ctrl else "no controls  "
                    lines.append(f"  h={h:2d} {tag} {b:+.2f} (se {se:.2f}, n={n})")
                    rows.append(dict(country=country, sample=label, method=f"regression {tag.strip()}",
                                     horizon=h, estimate=b, lo=b - 1.645 * se, hi=b + 1.645 * se))

            lines.append("VAR: response of price level (%) to a +1pp rate shock [90% band]:")
            for spec, cols in SPECS.items():
                data = df[cols].dropna()
                boot = bootstrap_irf(data, LAGS, HORIZON, "rate", reps=REPS)
                boots[(country, label, spec)] = boot
                s = summarise(boot, "prices")
                txt = "  ".join(f"{h}m {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]" for h, v in s.items())
                lines.append(f"  {spec:24s} {txt}")
                for h, (pt, lo, hi) in s.items():
                    rows.append(dict(country=country, sample=label, method=f"VAR {spec}",
                                     horizon=h, estimate=pt, lo=lo, hi=hi))
                if "output" in cols:
                    so = summarise(boot, "output")
                    rows += [dict(country=country, sample=label, method=f"VAR {spec} (output)",
                                  horizon=h, estimate=v[0], lo=v[1], hi=v[2]) for h, v in so.items()]

    lines.append("\n=== Oil-shock test: main samples with oil-shock months left out ===")
    lines.append("Excluded: " + ", ".join(f"{s} to {e}" for s, e in OIL_SHOCKS))
    for country, samples in SAMPLES.items():
        start, end, _ = samples[0]
        df = load(country).loc[start:end]
        lines.append(f"\n{country} {start} to {end}, excluding oil shocks")
        full, excl = naive_correlations(df), naive_correlations(df, exclude_shocks=True)
        lines.append("Naive correlation (all months -> excluding shocks):")
        for k in full:
            lines.append(f"  {k:22s} {full[k]:+.2f} -> {excl[k]:+.2f}")
        lines.append("Effect of +1pp rate on inflation h months ahead, excluding shocks (pp):")
        for h in (12, 24):
            for ctrl in (False, True):
                b, se, n = forecast_regression(df, h, ctrl, exclude_shocks=True)
                tag = "with controls" if ctrl else "no controls  "
                lines.append(f"  h={h:2d} {tag} {b:+.2f} (se {se:.2f}, n={n})")
                rows.append(dict(country=country, sample="main excl. oil shocks",
                                 method=f"regression {tag.strip()}", horizon=h,
                                 estimate=b, lo=b - 1.645 * se, hi=b + 1.645 * se))
        lines.append("VAR price level response, excluding shocks (%) [90% band]:")
        for spec in ["A: prices + rate", "C: + commodity prices"]:
            data = df[SPECS[spec]].dropna()
            keep = outside_oil_shocks(data.index)
            boot = bootstrap_irf(data, LAGS, HORIZON, "rate", reps=REPS, keep=keep)
            boots[(country, "excl. oil shocks", spec)] = boot
            s = summarise(boot, "prices")
            txt = "  ".join(f"{h}m {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]" for h, v in s.items())
            lines.append(f"  {spec:24s} {txt}")
            for h, (pt, lo, hi) in s.items():
                rows.append(dict(country=country, sample="main excl. oil shocks", method=f"VAR {spec}",
                                 horizon=h, estimate=pt, lo=lo, hi=hi))

    extended_analysis(lines, rows, boots)
    lp_analysis(lines, rows, boots)
    fx_analysis(lines, rows, boots)

    text = "\n".join(lines)
    print(text)
    (OUT / "summary.txt").write_text(text + "\n")
    pd.DataFrame(rows).round(3).to_csv(OUT / "summary.csv", index=False)
    plot_price_responses(boots)
    plot_output_responses(boots)
    plot_oil_shock_test(boots)


# ---------------------------------------------------------------------------
# Extension past 2007: policy rates sat near zero for years, so I swap the
# policy rate for a government bond yield, which kept moving with QE and
# forward guidance. COVID months are left out because output swings in 2020
# would dominate everything else.
# ---------------------------------------------------------------------------

COVID = ("2020-03", "2021-06")
EXTENDED = {
    # (yield column, start, end, label)
    "US": [("y5", "1965-01", "2007-12", "5y yield, to 2007"),
           ("y5", "1965-01", "2026-08", "5y yield, to 2026"),
           ("y2", "1976-06", "2026-08", "2y yield, to 2026")],
    "UK": [("y5", "1982-01", "2007-12", "5y yield, to 2007"),
           ("y5", "1982-01", "2026-08", "5y yield, to 2026"),
           ("y5", "1992-10", "2026-08", "5y yield, inflation targeting to 2026")],
}


def outside_covid(index: pd.DatetimeIndex) -> np.ndarray:
    s, e = pd.Timestamp(COVID[0]), pd.Timestamp(COVID[1])
    return ~((index >= s) & (index <= e))


def extended_analysis(lines: list, rows: list, boots: dict) -> None:
    lines.append("\n=== Extending past 2007: bond yield in place of the policy rate ===")
    lines.append(f"Spec C (output, prices, commodity prices, yield). COVID months {COVID[0]} to {COVID[1]} left out.")
    for country, runs in EXTENDED.items():
        df_all = load(country)
        for ycol, start, end, label in runs:
            df = df_all.loc[start:end].copy()
            df["rate"] = df[ycol]
            lines.append(f"\n{country} {start} to {end} ({label})")

            b, se, n = forecast_regression(df.loc[outside_covid(df.index)], 24, controls=True)
            lines.append(f"  Regression, h=24 with controls: {b:+.2f} (se {se:.2f}, n={n})")
            rows.append(dict(country=country, sample=label, method="regression with controls",
                             horizon=24, estimate=b, lo=b - 1.645 * se, hi=b + 1.645 * se))

            data = df[SPECS["C: + commodity prices"]].dropna()
            boot = bootstrap_irf(data, LAGS, HORIZON, "rate", reps=REPS, keep=outside_covid(data.index))
            boots[(country, label, "C: + commodity prices")] = boot
            for var in ["prices", "output"]:
                s = summarise(boot, var)
                txt = "  ".join(f"{h}m {v[0]:+.2f} [{v[1]:+.2f},{v[2]:+.2f}]" for h, v in s.items())
                lines.append(f"  VAR {var:7s} {txt}")
                for h, (pt, lo, hi) in s.items():
                    rows.append(dict(country=country, sample=label, method=f"VAR C ({var})",
                                     horizon=h, estimate=pt, lo=lo, hi=hi))
    plot_extended(boots)


def plot_extended(boots: dict) -> None:
    spec = "C: + commodity prices"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True)
    for col, country in enumerate(["US", "UK"]):
        for row, var in enumerate(["prices", "output"]):
            ax = axes[row, col]
            _band(ax, boots[(country, "5y yield, to 2007", spec)], var, "#7f8c8d", "5y yield, to 2007")
            _band(ax, boots[(country, "5y yield, to 2026", spec)], var, "#8e44ad", "5y yield, to 2026")
            ax.axhline(0, color="black", lw=0.8)
            what = "Price level" if var == "prices" else "Industrial production"
            ax.set_title(f"{country}: {what.lower()} after +1pp 5-year yield shock")
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(f"% change in {what.lower()}")
            if row == 1:
                ax.set_xlabel("Months after shock")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "extended_to_2026.png", dpi=150, bbox_inches="tight")


def plot_oil_shock_test(boots: dict) -> None:
    spec = "C: + commodity prices"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, country in zip(axes, ["US", "UK"]):
        _band(ax, boots[(country, "main", spec)], "prices", "#7f8c8d", "All months")
        _band(ax, boots[(country, "excl. oil shocks", spec)], "prices", "#16a085", "Oil-shock months left out")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{country}: price level after +1pp {RATE_NAME[country]} shock (spec C)")
        ax.set_xlabel("Months after shock")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("% change in price level")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "oil_shock_test.png", dpi=150, bbox_inches="tight")


def _band(ax, boot, var, color, label):
    j = boot["names"].index(var)
    x = np.arange(boot["point"].shape[0])
    lo, hi = np.percentile(boot["draws"][:, :, j], [5, 95], axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(x, boot["point"][:, j], color=color, lw=2, label=label)


def plot_price_responses(boots: dict) -> None:
    colors = ["#c0392b", "#e67e22", "#2471a3"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, country in zip(axes, ["US", "UK"]):
        for color, spec in zip(colors, SPECS):
            _band(ax, boots[(country, "main", spec)], "prices", color, spec)
        start, end, _ = SAMPLES[country][0]
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{country}: price level after +1pp {RATE_NAME[country]} shock\n({start[:4]} to {end[:4]})")
        ax.set_xlabel("Months after shock")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("% change in price level")
    axes[0].legend(frameon=False, fontsize=9)
    fig.text(0.5, -0.02, "Shaded areas: 90% bootstrap bands. Rate ordered last in a recursive VAR with 12 lags.",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "price_response.png", dpi=150, bbox_inches="tight")


def plot_output_responses(boots: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    spec = "C: + commodity prices"
    for ax, country in zip(axes, ["US", "UK"]):
        _band(ax, boots[(country, "main", spec)], "output", "#2471a3", "Industrial production")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{country}: output after +1pp {RATE_NAME[country]} shock (spec C)")
        ax.set_xlabel("Months after shock")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("% change in industrial production")
    fig.tight_layout()
    fig.savefig(OUT / "output_response.png", dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Robustness: Jorda (2005) local projections with the same recursive
# identification as VAR spec C (rate ordered last; output, prices, commodity
# prices enter at t; 12 lags of all four). Bands use max(Newey-West, HC1) se
# and a t critical value (see src/lp.py).
# Uses the same samples as the VAR; nothing above is changed.
# ---------------------------------------------------------------------------

LP_SAMPLES = [("US", "1965-01", "2007-12", "main"),
              ("UK", "1975-01", "2007-12", "main"),
              ("UK", "1992-10", "2007-12", "inflation targeting")]
LP_PRE_SHOCK = ["output", "prices", "commod"]


def lp_analysis(lines: list, rows: list, boots: dict) -> None:
    spec = "C: + commodity prices"
    cols = SPECS[spec]
    lines.append("\n=== Local projections (spec C) vs VAR ===")
    lines.append("Jorda (2005) LP: y(t+h) - y(t-1) on rate(t), controlling for output, prices, commod at t")
    lines.append(f"and {LAGS} lags of all four. Response (%) to +1pp rate shock. LP: estimate [90% band].")
    lines.append("LP band: point +/- t(0.95, resid df) x max(Newey-West se [maxlags h+1], HC1 se).")
    lines.append("VAR: spec C point estimate [90% bootstrap band].")
    lps = {}
    for country, start, end, label in LP_SAMPLES:
        data = load(country).loc[start:end, cols].dropna()
        boot = boots[(country, label, spec)]
        lines.append(f"\n{country} {start} to {end} ({label})")
        for var in ["prices", "output"]:
            lp = local_projection(data, var, "rate", LP_PRE_SHOCK, LAGS, HORIZON)
            lps[(country, label, var)] = lp
            s = summarise(boot, var)
            lines.append(f"  {var}:")
            for h in (12, 24, 36, 48):
                pt, lo, hi = s[h]
                lines.append(f"    {h}m  LP {lp['point'][h]:+.2f} [{lp['lo'][h]:+.2f},{lp['hi'][h]:+.2f}]"
                             f"  VAR {pt:+.2f} [{lo:+.2f},{hi:+.2f}]  (LP n={lp['nobs'][h]})")
                rows.append(dict(country=country, sample=label, method=f"LP C ({var})", horizon=h,
                                 estimate=lp["point"][h], lo=lp["lo"][h], hi=lp["hi"][h]))
    plot_lp_vs_var(lps, boots)


def plot_lp_vs_var(lps: dict, boots: dict) -> None:
    spec = "C: + commodity prices"
    panels = [(c, s, e, l) for c, s, e, l in LP_SAMPLES]
    fig, axes = plt.subplots(2, len(panels), figsize=(5.5 * len(panels), 7.6), sharex=True)
    for col, (country, start, end, label) in enumerate(panels):
        for row, var in enumerate(["prices", "output"]):
            ax = axes[row, col]
            _band(ax, boots[(country, label, spec)], var, "#2471a3", "VAR spec C (90% bootstrap band)")
            lp = lps[(country, label, var)]
            x = np.arange(len(lp["point"]))
            ax.fill_between(x, lp["lo"], lp["hi"], color="#c0392b", alpha=0.15, lw=0)
            ax.plot(x, lp["point"], color="#c0392b", lw=2, ls="--", label="Local projection (90% band, max of HAC/HC1 se)")
            ax.axhline(0, color="black", lw=0.8)
            what = "Price level" if var == "prices" else "Industrial production"
            ax.set_title(f"{country} {start[:4]} to {end[:4]} ({label}): {what.lower()}\n"
                         f"after +1pp {RATE_NAME[country]} shock")
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(f"% change in {what.lower()}")
            if row == 1:
                ax.set_xlabel("Months after shock")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.01, "Both methods: rate ordered last, controls output, prices, commodity prices, 12 lags.",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "lp_vs_var.png", dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# UK: adding the exchange rate (fx = 100 x log sterling NEER, BIS narrow,
# higher = stronger pound). Motivation: the Bank of England reacts to sterling,
# and a stronger pound lowers import prices, so leaving fx out of a small open
# economy VAR can bias the price response (Kim and Roubini, 2000).
#
# Identifying assumptions (recursive / Cholesky, +1pp Bank Rate shock):
#   D  (output, prices, commod, rate, fx): fx is ordered after the rate. The
#      exchange rate is a fast-moving asset price, so it may respond to the
#      rate shock within the month; the Bank does not react to same-month fx
#      moves, only to past fx (12 lags). The rate shock still hits output and
#      prices only from the next month. Note that with fx last, the rate shock
#      is identified exactly as if fx entered through its lags only.
#   D2 (output, prices, commod, fx, rate): fx is ordered before the rate. The
#      Bank reacts to same-month fx, but the pound cannot respond to the rate
#      shock within the month (its impact response is zero by construction).
# Neither ordering is fully satisfactory for an asset price (the classic
# simultaneity problem, Kim and Roubini 2000 use non-recursive restrictions);
# running both brackets the answer.
# Same samples, lags (12), horizon, bootstrap reps and seed as spec C above.
# Earlier sections are not changed.
# ---------------------------------------------------------------------------

FX_SPECS = {
    "D: + exchange rate": ["output", "prices", "commod", "rate", "fx"],
    "D2: fx before rate": ["output", "prices", "commod", "fx", "rate"],
}
# LP counterparts: D -> fx enters through lags only; D2 -> fx at t is a control
FX_LP = {
    "D: + exchange rate": dict(pre_shock=["output", "prices", "commod"], lagged_only=["fx"]),
    "D2: fx before rate": dict(pre_shock=["output", "prices", "commod", "fx"], lagged_only=[]),
}


def _fmt(s: dict, horizons) -> str:
    return "  ".join(f"{h}m {s[h][0]:+.2f} [{s[h][1]:+.2f},{s[h][2]:+.2f}]" for h in horizons)


def fx_analysis(lines: list, rows: list, boots: dict) -> None:
    spec_c = "C: + commodity prices"
    df_all = load("UK")
    lines.append("\n=== UK: adding the exchange rate ===")
    lines.append("fx = 100 x log sterling NEER (BIS narrow; higher = stronger pound). +1pp Bank Rate shock, 12 lags.")
    lines.append("D: output, prices, commod, rate, fx (fx after rate: can react within the month).")
    lines.append("D2: output, prices, commod, fx, rate (fx before rate: Bank reacts to same-month fx).")
    lines.append("VAR: point [90% bootstrap band]. LP: point [90% band, max(Newey-West, HC1) se, t crit]. Regression: coef (se).")
    lps = {}
    for start, end, label in SAMPLES["UK"]:
        df = df_all.loc[start:end]
        lines.append(f"\nUK {start} to {end} ({label})")
        for spec, cols in FX_SPECS.items():
            data = df[cols].dropna()
            boots[("UK", label, spec)] = bootstrap_irf(data, LAGS, HORIZON, "rate", reps=REPS)

        for var in ["prices", "output"]:
            lines.append(f"  VAR {var} (%):")
            for spec in [spec_c, *FX_SPECS]:
                s = summarise(boots[("UK", label, spec)], var)
                lines.append(f"    {spec:24s} {_fmt(s, (12, 24, 36, 48))}")
                if spec != spec_c:
                    tag = "" if var == "prices" else f" ({var})"
                    rows += [dict(country="UK", sample=label, method=f"VAR {spec}{tag}", horizon=h,
                                  estimate=v[0], lo=v[1], hi=v[2]) for h, v in s.items()]

        lines.append("  VAR exchange rate (%, + = stronger pound):")
        for spec in FX_SPECS:
            s = summarise(boots[("UK", label, spec)], "fx", horizons=(0, 1, 3, 6, 12, 24, 48))
            lines.append(f"    {spec:24s} {_fmt(s, s.keys())}")
            rows += [dict(country="UK", sample=label, method=f"VAR {spec} (fx)", horizon=h,
                          estimate=v[0], lo=v[1], hi=v[2]) for h, v in s.items()]

        lines.append("  LP price level (%):")
        cols = ["output", "prices", "commod", "rate", "fx"]
        data = df[cols].dropna()
        for spec, kw in FX_LP.items():
            lp = local_projection(data, "prices", "rate", kw["pre_shock"], LAGS, HORIZON,
                                  lagged_only=kw["lagged_only"])
            lps[(label, spec)] = lp
            lines.append(f"    {spec:24s} " + "  ".join(
                f"{h}m {lp['point'][h]:+.2f} [{lp['lo'][h]:+.2f},{lp['hi'][h]:+.2f}]" for h in (24, 48))
                + f"  (n={lp['nobs'][24]}/{lp['nobs'][48]})")
            short = spec.split(":")[0]
            rows += [dict(country="UK", sample=label, method=f"LP {short} (prices)", horizon=h,
                          estimate=lp["point"][h], lo=lp["lo"][h], hi=lp["hi"][h]) for h in (12, 24, 36, 48)]

        lines.append("  Regression, inflation h months ahead on rate, with controls (pp):")
        for h in (12, 24):
            b0, se0, n0 = forecast_regression(df, h, controls=True)
            b1, se1, n1 = forecast_regression(df, h, controls=True, fx_control=True)
            lines.append(f"    h={h:2d} without fx {b0:+.2f} (se {se0:.2f}, n={n0})"
                         f"   with 12m fx change {b1:+.2f} (se {se1:.2f}, n={n1})")
            rows.append(dict(country="UK", sample=label, method="regression with controls + fx", horizon=h,
                             estimate=b1, lo=b1 - 1.645 * se1, hi=b1 + 1.645 * se1))
    plot_exchange_rate(boots)


def plot_exchange_rate(boots: dict) -> None:
    spec_c, spec_d = "C: + commodity prices", "D: + exchange rate"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (start, end, label) in zip(axes[:2], SAMPLES["UK"]):
        _band(ax, boots[("UK", label, spec_c)], "prices", "#7f8c8d", "C: without exchange rate")
        _band(ax, boots[("UK", label, spec_d)], "prices", "#2471a3", "D: with exchange rate (fx after rate)")
        ax.set_title(f"UK {start[:4]} to {end[:4]} ({label}):\nprice level after +1pp Bank Rate shock")
        ax.set_ylabel("% change in price level")
    ax = axes[2]
    start, end, label = SAMPLES["UK"][0]
    _band(ax, boots[("UK", label, spec_d)], "fx", "#16a085", f"{start[:4]} to {end[:4]} (main)")
    start, end, label = SAMPLES["UK"][1]
    _band(ax, boots[("UK", label, spec_d)], "fx", "#8e44ad", f"{start[:4]} to {end[:4]} (inflation targeting)")
    ax.set_title("UK: sterling effective exchange rate\nafter +1pp Bank Rate shock (spec D)")
    ax.set_ylabel("% change in sterling NEER (+ = stronger)")
    for ax in axes:
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Months after shock")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.02, f"Shaded areas: 90% bootstrap bands ({REPS} draws). Recursive VAR, {LAGS} lags. "
             "D orders output, prices, commodity prices, Bank Rate, exchange rate.",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "uk_exchange_rate.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
