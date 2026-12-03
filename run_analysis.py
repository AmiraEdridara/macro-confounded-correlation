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
from src.proxy import lp_iv, proxy_ar_set, proxy_svar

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
    hf_surprises_analysis(lines, rows, boots)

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


# ---------------------------------------------------------------------------
# High-frequency policy surprises as external instruments.
#
# Motivation. The recursive VAR cannot separate the central bank reacting to
# expected inflation (which it sees in its forecasts, the model does not) from
# the effect of its policy; that is one explanation for the price puzzle.
# Surprises in futures/OIS rates measured in a narrow window around policy
# announcements are plausibly exogenous to the state of the economy: little
# other news arrives in those minutes, and anything already expected is priced
# before the window opens. Raw surprises can still carry the "central bank
# information effect": the market learns about the economy from the
# announcement (a hike read as "the Fed sees inflation coming"), which can
# itself push expected prices up and recreate a price puzzle. Jarocinski and
# Karadi (2020) split surprises with sign restrictions on the co-movement of
# rates and stock prices: rates up / stocks down = pure monetary policy
# (jk_mp_pm), rates up / stocks up = information (jk_cbi_pm). jk_pc1 is the raw
# surprise (MP + CBI).
#
# Identification (see src/proxy.py for details): the instrument is correlated
# with the monetary shock (relevance) and uncorrelated with all other
# structural shocks (exogeneity); for LP-IV also with past and future shocks.
# No timing restrictions: output and prices may react within the month.
#
# Specifications (fixed before estimation, Gertler and Karadi 2015 style):
#   US proxy SVAR: output, prices, commod, y2 (2-year Treasury; moves with
#      forward guidance so still measures policy at the zero lower bound).
#      VAR 1979-07 to 2019-12 (Volcker on, pre-COVID), 12 lags. Instrument
#      covariances on the overlap with the instrument (Feb 1990 on).
#   UK proxy SVAR: output, prices, commod, fx, y5 (5-year gilt: the only
#      monthly gilt maturity available; Bank Rate was at its floor from 2009).
#      VAR 1982-01 to 2019-12, 12 lags. UKMPD from Jun 1997; NaN months
#      (unmeasured announcements) are left out of the first stage.
#   Shocks are scaled to raise the yield by 1pp on impact. Bands: 90%
#   Jentsch-Lunsford moving block bootstrap (REPS draws). Weak-IV-robust AR
#   sets alongside (src/proxy.py). The UKMPD target and path factors are not
#   summed: the workbook does not state their scaling, so the weights of a sum
#   would be arbitrary.
#   LP-IV: same variables as controls (12 lags), the yield instrumented,
#   instrument months from the start of instrument coverage to 2019-12. Data
#   before that supply only lags; outcomes stop at 2019-12.
# The recursive comparison is a Cholesky VAR on exactly the same variables and
# sample with the yield ordered last (iid residual bootstrap, as src/var.py),
# so only the identification differs. The earlier spec C runs use the policy
# rate and other samples, so they are not directly comparable.
# Earlier sections are not changed.
# ---------------------------------------------------------------------------

HF_END = "2019-12"
HF_VARS = {"US": ["output", "prices", "commod", "y2"],
           "UK": ["output", "prices", "commod", "fx", "y5"]}
HF_POLICY = {"US": "y2", "UK": "y5"}
HF_POLICY_NAME = {"US": "2-year Treasury yield", "UK": "5-year gilt yield"}
# (country, role, VAR start, instrument); primary runs first
HF_RUNS = [
    ("US", "primary", "1979-07", "jk_mp_pm"),
    ("US", "info effect: raw surprise", "1979-07", "jk_pc1"),
    ("US", "robustness: VAR from 1990", "1990-01", "jk_mp_pm"),
    ("UK", "primary", "1982-01", "ukmpd_path"),
    ("UK", "alternative: target factor", "1982-01", "ukmpd_target"),
    ("UK", "robustness: MPC announcements only", "1982-01", "ukmpd_path_mpc"),
    ("UK", "robustness: MPC announcements only", "1982-01", "ukmpd_target_mpc"),
]
# (country, role, first instrument month, instrument)
HF_LP = [
    ("US", "primary", "1990-02", "jk_mp_pm"),
    ("UK", "primary", "1997-06", "ukmpd_path"),
    ("UK", "alternative: target factor", "1997-06", "ukmpd_target"),
]
# Robustness (Stock-Watson 2018 lead-lag exogeneity): one lag of the instrument as a control
HF_LP_ZLAG = [("UK", "robustness: 1 lag of instrument", "1997-06", "ukmpd_path")]
HF_H = (12, 24, 36, 48)
WEAK_F = 10          # Staiger-Stock rule of thumb
MOP_F = 23           # Montiel Olea-Pflueger: ~23.1 for 10% worst-case bias, one instrument
HF_RATE_POLICY = {"US": "rate", "UK": "rate"}
HF_RATE_NAME = {"US": "Fed funds rate", "UK": "Bank Rate"}
N_DROP = 5           # fragility check: drop this many largest |z| months


def hf_proxy_run(country: str, start: str, instrument: str, reps: int = REPS,
                 df_all: pd.DataFrame | None = None) -> dict:
    df = (load(country) if df_all is None else df_all).loc[start:HF_END]
    return proxy_svar(df[HF_VARS[country]], HF_POLICY[country], df[instrument],
                      p=LAGS, horizon=HORIZON, reps=reps)


def hf_policy_rate_first_stage(country: str, start: str, instrument: str,
                               df_all: pd.DataFrame | None = None) -> dict:
    """Post-hoc diagnostic: the same VAR and sample with the policy rate in place
    of the yield (ordered in the same position); first stage only (no bootstrap)."""
    df = (load(country) if df_all is None else df_all).loc[start:HF_END]
    cols = [HF_RATE_POLICY[country] if c == HF_POLICY[country] else c for c in HF_VARS[country]]
    res = proxy_svar(df[cols], HF_RATE_POLICY[country], df[instrument], p=LAGS, horizon=0, reps=0)
    return res["first_stage"]


def hf_drop_largest_first_stage(country: str, start: str, instrument: str, n_drop: int = N_DROP,
                                df_all: pd.DataFrame | None = None) -> tuple:
    """Fragility diagnostic: first stage of the primary VAR after setting the n_drop
    largest |z| months (within the VAR residual span) to missing. Returns (first_stage, months)."""
    df = (load(country) if df_all is None else df_all).loc[start:HF_END]
    z = df[instrument].copy()
    zr = z.iloc[LAGS:]
    months = zr.abs().nlargest(n_drop).index
    z.loc[months] = np.nan
    res = proxy_svar(df[HF_VARS[country]], HF_POLICY[country], z, p=LAGS, horizon=0, reps=0)
    return res["first_stage"], list(months)


def hf_lp_run(country: str, z_start: str, instrument: str, response: str,
              df_all: pd.DataFrame | None = None, instrument_lags: int = 0) -> dict:
    df_all = load(country) if df_all is None else df_all
    first = pd.Timestamp(z_start) - pd.DateOffset(months=LAGS)   # lags only
    df = df_all.loc[first:HF_END, HF_VARS[country] + [instrument]].copy()
    df.loc[: pd.Timestamp(z_start) - pd.DateOffset(months=1), instrument] = np.nan
    return lp_iv(df, response, HF_POLICY[country], instrument, lags=LAGS, horizon=HORIZON,
                 instrument_lags=instrument_lags)


def _fmt_ar(kind, lo, hi) -> str:
    if kind == "interval":
        return f"[{lo:+.2f},{hi:+.2f}]"
    if kind == "rays":
        return f"(-inf,{lo:+.2f}]U[{hi:+.2f},inf)"
    return "unbounded"


def _weak_tag(F: float) -> str:
    if F < WEAK_F:
        return (f"WEAK INSTRUMENT (F < {WEAK_F}): bootstrap/Wald bands unreliable; "
                "report the AR sets, which stay valid")
    if F < MOP_F:
        return f"F below the Montiel Olea-Pflueger ~{MOP_F} threshold: AR sets preferred"
    return f"F >= {MOP_F}"


def hf_surprises_analysis(lines: list, rows: list, boots: dict) -> None:
    lines.append("\n=== High-frequency policy surprises (external instruments) ===")
    lines.append("Recursive VARs cannot tell the central bank reacting to expected inflation from the effect")
    lines.append("of policy. Announcement-window surprises are plausibly exogenous; Jarocinski-Karadi 'pure MP'")
    lines.append("(jk_mp_pm) also strips out the information effect, which raw surprises (jk_pc1) contain.")
    lines.append("Proxy SVAR (Gertler-Karadi 2015): VAR on the full sample, instrument covariances on the overlap.")
    lines.append(f"{LAGS} lags. Shock scaled to +1pp in the yield (US 2-year, UK 5-year gilt) on impact.")
    lines.append(f"Bands: 90% moving block bootstrap (Jentsch-Lunsford 2022, {REPS} draws). Under a weak instrument these")
    lines.append("bands (and Wald bands) are unreliable and the bootstrap distribution is off-centre (the point estimate")
    lines.append("can sit near a band edge). AR: 90% Anderson-Rubin set, which stays valid with weak instruments and is")
    lines.append("the inference to report. It uses the block-bootstrap covariance of (numerator, gamma), so it is unbounded")
    lines.append("whenever the bootstrap F below is under 2.71 (first stage not significant at 10%).")
    lines.append("First stage: VAR residual of the yield on the instrument. HC1 F = robust t^2 (= effective F, one")
    lines.append("instrument). Bootstrap F = gamma^2 / Var(gamma*) over the block-bootstrap draws, gamma = cov(u_yield, z).")
    lines.append(f"Thresholds: rule of thumb {WEAK_F}; Montiel Olea-Pflueger ~{MOP_F} for 10% worst-case bias.")
    lines.append("Recursive (same VAR): Cholesky on the same variables and sample, yield last, 90% iid bootstrap band.")
    lines.append("UK NaN instrument months inside the sample (unmeasured announcements): 1998-07, 2001-03, 2003-04.")

    data_all = {c: load(c) for c in ("US", "UK")}
    hf = {}
    for country, role, start, inst in HF_RUNS:
        res = hf_proxy_run(country, start, inst, df_all=data_all[country])
        hf[(country, role, inst)] = res
        fs = res["first_stage"]
        a, b = res["instrument_span"]
        sample = f"proxy VAR {start} to {HF_END}"
        lines.append(f"\n{country} proxy SVAR [{role}]  VAR {start} to {HF_END}, {', '.join(HF_VARS[country])}")
        lines.append(f"  Instrument {inst}: {a:%Y-%m} to {b:%Y-%m}, {res['n_instrument']} months used. "
                     f"First-stage F: HC1 {fs['F_robust']:.1f}, bootstrap {res['F_boot']:.1f} (non-robust {fs['F']:.1f}).")
        lines.append(f"  gamma = {res['gamma']:+.4f}. {_weak_tag(min(fs['F_robust'], res['F_boot']))}")
        if res["n_failed"]:
            lines.append(f"  ({res['n_failed']} of {REPS} bootstrap draws discarded)")
        rows.append(dict(country=country, sample=sample, method=f"proxy SVAR {inst} first-stage robust F",
                         horizon=0, estimate=fs["F_robust"], lo=np.nan, hi=np.nan))
        rows.append(dict(country=country, sample=sample, method=f"proxy SVAR {inst} first-stage bootstrap F",
                         horizon=0, estimate=res["F_boot"], lo=np.nan, hi=np.nan))
        rows.append(dict(country=country, sample=sample, method=f"proxy SVAR {inst} instrument months",
                         horizon=0, estimate=res["n_instrument"], lo=np.nan, hi=np.nan))
        for var in ["prices", "output"]:
            j = res["names"].index(var)
            s = {h: (res["point"][h, j], res["lo"][h, j], res["hi"][h, j]) for h in HF_H}
            lines.append(f"  {var:7s} {_fmt(s, HF_H)}")
            lines.append(f"  {'':7s} AR: " + "  ".join(
                f"{h}m {_fmt_ar(*proxy_ar_set(res, var, h))}" for h in HF_H))
            rows += [dict(country=country, sample=sample, method=f"proxy SVAR {inst} ({var})", horizon=h,
                          estimate=v[0], lo=v[1], hi=v[2]) for h, v in s.items()]
        if role == "primary":
            df = data_all[country].loc[start:HF_END, HF_VARS[country]]
            rec = bootstrap_irf(df, LAGS, HORIZON, HF_POLICY[country], reps=REPS)
            boots[(country, f"hf {start} to {HF_END}", "recursive, yield last")] = rec
            for var in ["prices", "output"]:
                s = summarise(rec, var, HF_H)
                lines.append(f"  Recursive (same VAR) {var:7s} {_fmt(s, HF_H)}")
                rows += [dict(country=country, sample=sample, method=f"recursive same VAR, yield last ({var})",
                              horizon=h, estimate=v[0], lo=v[1], hi=v[2]) for h, v in s.items()]

    lines.append("\nLP-IV (Stock-Watson 2018): y(t+h) - y(t-1) on the yield at t, instrumented by the surprise;")
    lines.append(f"controls: {LAGS} lags of all VAR variables. Band: point +/- t crit x max(Newey-West, HC1) se.")
    lines.append("AR: weak-IV-robust 90% set (accepted under either NW or HC1). F: first-stage F given controls,")
    lines.append("HC1 and with max(Newey-West, HC1) se (the convention used for the bands).")
    lps = {}
    for country, role, z_start, inst in HF_LP + HF_LP_ZLAG:
        zlags = 1 if (country, role, z_start, inst) in HF_LP_ZLAG else 0
        sample = f"LP-IV {z_start} to {HF_END}"
        lines.append(f"\n{country} LP-IV [{role}]  instrument {inst}, months {z_start} to {HF_END} "
                     f"(minus h at the end), policy {HF_POLICY[country]}")
        for var in ["prices", "output"]:
            lp = hf_lp_run(country, z_start, inst, var, df_all=data_all[country], instrument_lags=zlags)
            lps[(country, role, inst, var)] = lp
            F, Fm = lp["F_robust"], lp["F_max_se"]
            tag = f"LP-IV {inst}" + (" zlag1" if zlags else "")
            if var == "prices":
                lines.append(f"  n at h=0: {lp['nobs'][0]}. First-stage F at h=0: HC1 {F[0]:.1f}, max-se {Fm[0]:.1f}; "
                             f"range over h=0..{HORIZON}: HC1 {F.min():.1f} to {F.max():.1f}, "
                             f"max-se {Fm.min():.1f} to {Fm.max():.1f}.")
                lines.append(f"  {_weak_tag(min(F[0], Fm[0]))}")
                rows.append(dict(country=country, sample=sample, method=f"{tag} first-stage robust F",
                                 horizon=0, estimate=F[0], lo=F.min(), hi=F.max()))
                rows.append(dict(country=country, sample=sample, method=f"{tag} first-stage max-se F",
                                 horizon=0, estimate=Fm[0], lo=Fm.min(), hi=Fm.max()))
            lines.append(f"  {var:7s} " + "  ".join(
                f"{h}m {lp['point'][h]:+.2f} [{lp['lo'][h]:+.2f},{lp['hi'][h]:+.2f}]" for h in HF_H))
            lines.append(f"  {'':7s} AR: " + "  ".join(
                f"{h}m {_fmt_ar(lp['ar_kind'][h], lp['ar_lo'][h], lp['ar_hi'][h])}" for h in HF_H))
            rows += [dict(country=country, sample=sample, method=f"{tag} ({var})", horizon=h,
                          estimate=lp["point"][h], lo=lp["lo"][h], hi=lp["hi"][h]) for h in HF_H]

    n_ar = 2 * len(HF_H) * (len(HF_RUNS) + len(HF_LP) + len(HF_LP_ZLAG))
    lines.append(f"\nMultiple testing: this block reports {n_ar} pointwise 90% AR sets. About 10% would exclude a")
    lines.append("given value by chance even if it were true, so isolated rejections (e.g. US jk_pc1 output at")
    lines.append("36/48m, UK LP-IV output at 24m) are not findings. Note: the UK path LP-IV output AR sets with one")
    lines.append("instrument lag exclude zero at 12-48m, all on the wrong (positive) side with implausible sizes.")
    lines.append("Horizons share the same data, so these are not independent rejections; they are reported, not")
    lines.append("interpreted as an output rise, and may reflect a violated LP-IV exogeneity assumption.")

    lines.append("\nPost-hoc diagnostic (not primary): first-stage F with the POLICY RATE in place of the yield,")
    lines.append("same VAR variables, ordering and samples, first stage only. Not used for any estimate above.")
    strong, weak = [], []
    for country, role, start, inst in HF_RUNS:
        fs = hf_policy_rate_first_stage(country, start, inst, df_all=data_all[country])
        (strong if fs["F_robust"] >= WEAK_F else weak).append(f"{country} {inst} ({start[:4]})")
        fy = hf[(country, role, inst)]["first_stage"]
        lines.append(f"  {country} VAR {start} to {HF_END}, {inst:17s} HC1 F: {HF_RATE_NAME[country]} "
                     f"{fs['F_robust']:5.1f}  vs  {HF_POLICY[country]} {fy['F_robust']:4.1f}")
        rows.append(dict(country=country, sample=f"proxy VAR {start} to {HF_END}",
                         method=f"diagnostic {inst} first-stage robust F vs policy rate",
                         horizon=0, estimate=fs["F_robust"], lo=np.nan, hi=np.nan))
    if strong:
        lines.append(f"  F >= {WEAK_F} against the policy rate: {', '.join(strong)}. These surprises are weak")
        lines.append("  instruments for the 2-year/5-year yield at monthly frequency, not weak in general.")
    if weak:
        lines.append(f"  F < {WEAK_F} against the policy rate too: {', '.join(weak)}.")

    country, role, start, inst = HF_RUNS[0]
    fs, months = hf_drop_largest_first_stage(country, start, inst, df_all=data_all[country])
    lines.append(f"\nFragility diagnostic: {country} primary ({inst}) HC1 F "
                 f"{hf[(country, role, inst)]['first_stage']['F_robust']:.1f} -> {fs['F_robust']:.1f} after dropping the "
                 f"{N_DROP} largest |z| months ({', '.join(f'{m:%Y-%m}' for m in sorted(months))}).")
    rows.append(dict(country=country, sample=f"proxy VAR {start} to {HF_END}",
                     method=f"diagnostic {inst} first-stage robust F, drop {N_DROP} largest |z|",
                     horizon=0, estimate=fs["F_robust"], lo=np.nan, hi=np.nan))
    plot_hf_surprises(hf, boots)
    plot_us_info_effect(hf)


def _band_proxy(ax, res, var, color, label, ls="-"):
    j = res["names"].index(var)
    x = np.arange(res["point"].shape[0])
    ax.fill_between(x, res["lo"][:, j], res["hi"][:, j], color=color, alpha=0.15, lw=0)
    ax.plot(x, res["point"][:, j], color=color, lw=2, ls=ls, label=label)


def plot_hf_surprises(hf: dict, boots: dict) -> None:
    primary = {"US": ("1979-07", "jk_mp_pm"), "UK": ("1982-01", "ukmpd_path")}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for col, country in enumerate(["US", "UK"]):
        start, inst = primary[country]
        res = hf[(country, "primary", inst)]
        rec = boots[(country, f"hf {start} to {HF_END}", "recursive, yield last")]
        F = res["first_stage"]["F_robust"]
        for row, var in enumerate(["prices", "output"]):
            ax = axes[row, col]
            _band(ax, rec, var, "#7f8c8d", "Recursive VAR, same variables and sample, yield ordered last")
            _band_proxy(ax, res, var, "#c0392b", f"Proxy SVAR, instrument {inst} (F = {F:.1f})")
            ax.axhline(0, color="black", lw=0.8)
            what = "Price level" if var == "prices" else "Industrial production"
            ax.set_title(f"{country} {start[:4]} to {HF_END[:4]}: {what.lower()} after +1pp\n"
                         f"{HF_POLICY_NAME[country]} shock (first-stage F = {F:.1f}"
                         f"{', WEAK' if F < WEAK_F else ''})", fontsize=10)
            ax.grid(alpha=0.3)
            ax.set_ylabel(f"% change in {what.lower()}")
            if row == 1:
                ax.set_xlabel("Months after shock")
            ax.legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.02, f"Shaded: 90% bands (proxy: moving block bootstrap; recursive: iid residual bootstrap; "
             f"{REPS} draws). {LAGS} lags.\nWhere first-stage F < {WEAK_F}, proxy bands are unreliable and off-centre "
             "(point estimate can sit near a band edge); see the Anderson-Rubin sets in summary.txt.",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "hf_surprises.png", dpi=150, bbox_inches="tight")


def plot_us_info_effect(hf: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    weak = [i for i, r in [("jk_mp_pm", "primary"), ("jk_pc1", "info effect: raw surprise")]
            if hf[("US", r, i)]["first_stage"]["F_robust"] < WEAK_F]
    for ax, var in zip(axes, ["prices", "output"]):
        for inst, role, color, desc in [("jk_mp_pm", "primary", "#c0392b", "pure MP shock"),
                                        ("jk_pc1", "info effect: raw surprise", "#2471a3", "raw surprise")]:
            res = hf[("US", role, inst)]
            F = res["first_stage"]["F_robust"]
            _band_proxy(ax, res, var, color, f"{inst} ({desc}), F = {F:.1f}")
        ax.axhline(0, color="black", lw=0.8)
        what = "Price level" if var == "prices" else "Industrial production"
        ax.set_title(f"US 1979 to 2019: {what.lower()} after +1pp 2-year yield shock\n"
                     "Jarocinski-Karadi pure MP vs raw surprise (proxy SVAR)", fontsize=10)
        ax.set_xlabel("Months after shock")
        ax.set_ylabel(f"% change in {what.lower()}")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    note = (f"\nFirst-stage F < {WEAK_F} for {' and '.join(weak)}: those bands are unreliable and off-centre "
            "(point estimate can sit near a band edge); see the Anderson-Rubin sets in summary.txt." if weak else "")
    fig.text(0.5, -0.02, f"Shaded: 90% moving block bootstrap bands ({REPS} draws).{note}",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(OUT / "us_info_effect.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
