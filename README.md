# Testing Economic Theory Against the Data

I'm testing well-known economic claims against real US and UK data to see if the data backs them up. The first claim is the big one: **do higher interest rates lower inflation?**

## What theory says

Raising rates makes borrowing more expensive. People and firms spend and invest less, demand falls, output slows and unemployment rises. With less pressure on prices, inflation comes down, usually 1 to 2 years later.

So after a rate rise I expect **output to fall first, then prices**.

Theory also already accounts for the fact that central banks raise rates *because* inflation is high. That's the central bank's reaction function, like the Taylor rule. So the question isn't whether theory misses this. The question is whether we can measure the effect of rates on inflation when the two are tangled together like that.

## The measurement problem

In the raw data, rates and inflation move **together**:

| Correlation of policy rate with inflation | US 1965–2007 | UK 1975–2007 |
|---|---|---|
| Same month | +0.72 | +0.64 |
| Inflation 12 months later | +0.51 | +0.63 |

That doesn't mean rate rises cause inflation. Most of it is the central bank reacting to inflation. To get the real effect, I need the part of rate changes that wasn't just a predictable reaction.

There are also other things that move both at once. Output and demand conditions are always there. Big oil shocks (1973, 1979, 1990) aren't the normal state of the economy, but they push inflation and rates up together when they happen, so I test them separately.

## What I did

1. **Forecast regressions.** Inflation 12 and 24 months ahead on today's policy rate. First on its own, then controlling for current and past inflation, unemployment, output growth and commodity prices. Newey-West standard errors.
2. **VARs.** A 12-lag monthly model with the policy rate ordered last (the Christiano, Eichenbaum and Evans 1999 approach). The central bank can react to the economy within the month, but its rate surprise only hits the economy from the next month. I add controls one at a time:
   - **A:** prices + rate
   - **B:** + output
   - **C:** + commodity prices

   Results are scaled to a +1 percentage point rate rise, with 90% bootstrap bands (500 draws).
3. **Oil-shock test.** I rerun everything leaving out the three big oil-shock periods (Oct 1973 to Jun 1975, Jan 1979 to Jun 1981, Aug 1990 to Jun 1991) to see how much they drive the results.

4. **Going past 2007.** I swap the policy rate for the 5-year government bond yield and rerun to August 2026 (see below for why).
5. **Local projections (Jordà, 2005).** A second way to get the same responses. For each horizon h, I regress the change in the variable from t−1 to t+h on today's rate, with the same controls and the same timing assumption as the VAR. Bands use the larger of Newey-West and HC1 standard errors, with t critical values.
6. **Adding the exchange rate (UK).** I add the BIS sterling effective exchange rate to the UK model. Spec **D** orders it after Bank Rate (the pound can react to the rate within the month). Spec **D2** orders it before (the Bank can react to the pound within the month). Neither is ideal for an asset price, so I treat the two as bracketing the answer. I also add the 12-month change in the exchange rate as a control in the regression.
7. **Announcement-day surprises as instruments.** The oil test pointed to the central bank reacting to inflation it expects. Market moves in a narrow window around a policy announcement shouldn't be driven by the economy, because economic news was already priced in just before. So they can separate the effect of policy from the central bank's reaction. I use them as external instruments in a proxy SVAR (Gertler and Karadi 2015 style) and in local projections (LP-IV).
   - **US:** Jarocinski and Karadi (2020) "pure monetary policy" surprises. These also strip out the central bank information effect (a surprise hike can tell markets the Fed sees a stronger economy). Policy indicator: the 2-year Treasury yield. VAR 1979 to 2019, surprises from 1990.
   - **UK:** Bank of England UKMPD path factor (primary) and target factor. Policy indicator: the 5-year gilt yield. VAR 1982 to 2019, surprises from 1997.

   Same variables as spec C, with the yield in place of the policy rate (plus the exchange rate in the UK). The shock is scaled to +1 point in the yield. Bootstrap and Wald bands mislead when an instrument is weak, so I also report Anderson-Rubin (AR) sets, which stay valid when it is.

My main samples stop at 2007. That's on purpose: from 2009 policy rates sat near zero for years (US until 2015, UK until 2021) and central banks used QE instead. A model built on rate changes breaks when rates can't move. But it also means the main results miss the 2022–23 rate rises, so I test the full period separately with bond yields.

## What I found

![Price level response](results/price_response.png)

**1. Controls flip the sign in the US.** With no controls, a 1 point higher Fed funds rate goes with inflation 0.15 points *higher* two years later. Holding the economy constant, it's **0.43 points lower** (s.e. 0.13).

**2. Each control shrinks the wrong-way effect.** In the US model, the rise in prices after a rate hike drops from +0.66% (A) to +0.34% (B) to +0.17% (C) at 24 months. With commodity prices in, prices end up **0.43% lower after four years**, though the band still just includes zero.

**3. Output falls like theory says, in both countries.** A 1 point rate rise cuts industrial production by about **1.3% in the US and 1.5% in the UK** after 2 to 3 years. This is the clearest result.

![Output response](results/output_response.png)

**4. The UK only fits theory under inflation targeting.** Over 1975–2007, UK prices go up after a rate rise in every version. From October 1992 on, prices fall by about **1.1% after four years** (spec C, band includes zero, with only 15 years of data). The regression with controls gives **−0.30 points** at 24 months (s.e. 0.06).

**5. The US after 1984 still points the wrong way.** This is a known issue with this method (Ramey, 2016). Once a central bank is predictable, very few rate moves are real surprises, so it's hard to isolate them.

### Oil-shock test

![Oil-shock test](results/oil_shock_test.png)

**In the US, oil shocks drive a lot of the raw correlation.** Leaving them out cuts the 12-month correlation from +0.51 to +0.25, and the 24-month one from +0.17 to +0.07.

**But they don't explain the wrong-way effect in the model.** Once commodity prices are already controlled for, dropping the shock months doesn't help: the US price response at 24 months is +0.35% without them vs +0.17% with them. The regression with controls is still negative (−0.24 at 24 months, s.e. 0.10).

**In the UK, oil shocks aren't the issue.** The correlation barely changes, or rises. The wrong-way effect gets smaller but doesn't go away.

So the problem isn't mainly the unusual shock periods. It's in normal times too, which points back to the central bank reacting to inflation it expects. The model doesn't see the forecasts the central bank was looking at.

### Local projections

![Local projections vs VAR](results/lp_vs_var.png)

**Prices: the two methods agree.** In all three samples the LP and VAR price responses have the same sign at nearly every horizon and a broadly similar size. For the UK 1975–2007 at 24 months, the LP gives **+1.12%** and the VAR **+1.16%**. So the UK price puzzle is not something the VAR creates. LP bands are usually wider, but not always.

**Output: they only agree in the short run.** Both show output falling. But in the US at 24 months the LP fall is bigger (**−2.05%** vs **−1.28%**), and in both countries the LP output response dies out faster. So the LP does not confirm the size or length of the VAR output fall.

**The 1992–2007 sample is too short for LP to say much past 2 years.** It has about 120 to 180 months for 50+ coefficients. LP results there from about 24 months on are indicative only, so I don't treat them as findings. That includes an output rise at 24 and 36 months that the VAR doesn't show. The same goes for the few places where only the LP band excludes zero at 48 months.

### Adding the exchange rate (UK)

![UK exchange rate](results/uk_exchange_rate.png)

**It doesn't remove the UK price puzzle.** Over 1975–2007, prices are still higher 24 months after a rate rise: **+1.16%** (C), **+1.18%** (D), **+1.14%** (D2), all with bands above zero. The LP gives **+1.10%** for both D and D2. The output fall is unchanged at about **−1.4%** after 24 months, still significant.

**After 1992 it barely changes anything.** At 48 months prices are **−1.14%** (C), **−1.10%** (D), **−0.89%** (D2). The bands get wider and all the D and D2 bands include zero. So in the VAR, the exchange rate doesn't make the post-1992 price fall significant either.

**The regression doesn't move.** For 1992–2007 at 24 months, the effect is **−0.30 points** without the fx control and **−0.32** with it (s.e. 0.06). For 1975–2007 it stays at **+0.08**.

**The pound itself.** After 1992 it strengthens on impact, by **2.0%** [0.5, 3.4] under D, as theory says. Over 1975–2007 it first weakens (**−0.51%** [−0.91, −0.10]) and only strengthens by about 1% after 6 months. That is a mild "exchange rate puzzle". A possible cause: some large shocks may fall in sterling-crisis months (like 1976 and 1984–85), when the Bank raised rates to defend a falling pound. A recursive ordering can't separate those.

### Announcement-day surprises

![Announcement-day surprises](results/hf_surprises.png)

**The instrument is weak in every run I set out in advance.** The robust (HC1) first-stage F is 4.1 to 6.5 in the US and 1.4 to 3.7 in the UK (LP-IV at impact; it falls as low as 1.1 at longer UK horizons), against a rule of thumb of 10. So the point estimates and bootstrap bands in the chart aren't reliable. The AR sets are the valid inference. In the UK primary proxy SVAR they are unbounded at every horizon, so they tell me nothing.

**The surprises are weak for the yields, not in general.** In a post-hoc check (not part of the plan, first stage only), I swapped the yield for the policy rate:

| Robust first-stage F (rule of thumb 10) | US | UK path | UK target |
|---|---|---|---|
| Yield I used (US 2-year, UK 5-year) | 5.5 | 2.4 | 3.2 |
| Policy rate (post-hoc) | 28.7 | 1.1 | 15.0 |

This suggests the main problem is my choice of policy indicator at monthly frequency, not the US surprises or the UK target factor. The UK path factor is weak for both. Gertler and Karadi used the 1-year yield, which isn't in my data.

**What the US sets do say.** Per 1 point on the 2-year yield, the AR set for prices at 48 months is −3.22% to +0.85%. At the 90% level, that rules out price rises above about 0.85%, but not falls of about 3%. No primary run in either country shows a significant price response under the AR sets.

**The US first stage rests on a few months.** Dropping the 5 largest surprise months cuts the F from 5.5 to 1.2.

![US information effect](results/us_info_effect.png)

**I can't test the information effect here.** The pure policy surprise and the raw surprise give overlapping results, so I can't tell them apart.

**Rejections I don't read as findings.** A few AR sets exclude zero: US output with the raw surprise at 36 and 48 months, and UK output in the LP-IV (24 months in the main run, 12 to 48 months with one lag of the surprise), on the positive side and implausibly large. Horizons share the same data, so these aren't independent, and they may mean the LP-IV assumptions fail. This block has 88 pointwise 90% AR sets, so about 1 in 10 could reject by chance.

So this step can neither confirm nor reject that the price puzzle comes from the identification method.

### Going past 2007

![Extended to 2026](results/extended_to_2026.png)

Bond yields kept moving when policy rates were stuck at zero, because they react to QE and to what markets expect central banks to do next. The Bank of England database only has monthly gilt yields at 5, 10 and 20 years, so I use the 5-year yield for both countries to keep them comparable, plus the US 2-year as a check. I leave out the COVID months (March 2020 to June 2021), because the output collapse would swamp everything else.

**First, the yield works as a stand-in.** Up to 2007, a +1 point rise in the US 5-year yield lowers prices by **1.1% after four years** (band below zero) and output by **1.6%** after two years. That's actually cleaner than the policy-rate results.

**Adding 2008–2026 makes the effects much weaker.** With the full US sample, the price effect is close to zero (+0.15% at four years, wide band) and the output effect roughly halves (−0.7%, the band just includes zero). The 2-year yield gives the same picture. In the UK, only a short-run wrong-way price rise is significant.

**Why it weakens:**
- From 2009 to 2021, yields moved a lot for reasons other than policy (QE, global demand for safe bonds), so the "rate shock" becomes noisier
- In 2021–22, inflation shot up from supply shocks first and central banks raised rates after. That's the same reverse-causality problem as the 1970s, and this model can't fully separate it

So the recent period doesn't overturn the theory, but this method can't confirm it either. A cleaner measure of policy surprises is needed for the post-2008 world.

## Theory vs what I found

| Prediction | US | UK |
|---|---|---|
| Output falls after a rate rise | Yes, about −1.3% | Yes, about −1.5% |
| Prices fall after a rate rise | Partly: only with controls, weak | Partly: only after 1992 |
| Effect takes 1 to 2+ years | Yes | Yes |
| Oil shocks explain the wrong-way effect | No, only the raw correlation | No |
| Still holds when extended to 2026 | Weaker, mostly not significant | Not significant, apart from a short-run wrong-way price rise |
| The pound strengthens after a rate rise | n/a | Yes after 1992 with the pound ordered after the rate (not clearly with it before); over 1975–2007 only after about 6 months |
| Adding the exchange rate removes the UK price puzzle | n/a | No |
| Local projections agree with the VAR | Prices yes; output only in the short run | Prices yes; output only in the short run |
| Announcement-day surprises remove the price puzzle | Can't tell, instrument too weak for the 2-year yield | Can't tell, instrument too weak |

**So far:** rate rises clearly slowed the economy before 2008. The effect on inflation is there, but it's weaker, slower and more dependent on the monetary regime than the textbook makes it sound. The UK price puzzle survives both a second method and the exchange rate. Announcement-day surprises couldn't settle where it comes from yet, because the instrument was too weak for the yields I used. After 2008 this method can't pin it down.

### Limitations

- The model assumes rates don't affect prices or output in the same month
- I use US commodity prices (PPI) as the commodity control for both countries
- Both exchange rate orderings are restrictive. Results depend on the recursive ordering
- LP bands in the short 1992–2007 sample are unreliable from about 24 months on
- The VAR percentile bootstrap bands are often lopsided around the point estimate
- UK CPI before 1988 comes from OECD data, spliced onto the ONS series
- The main results stop at 2007. The extension to 2026 uses 5-year yields, which also move with things other than policy (QE, term premia, global bond demand)
- The UK 5-year gilt series only starts in 1982
- The announcement-day surprises are weak instruments for the 2-year and 5-year yields, so those results are inconclusive
- The US first stage depends on a few large surprise months
- The UK surprise file is an older third-party copy of the UKMPD. The Bank's April 2026 revision is not used

## What I expect next

| Next step | What I expect |
|---|---|
| Redo the surprise analysis with the 1-year yield (Gertler and Karadi's choice) or the policy rate as the indicator | The post-hoc check suggests a much stronger first stage for the US surprises and the UK target factor, but not the UK path factor. The 1-year yield comes first, since the policy rate sat near zero for years in the sample. This would be a pre-specified replication of the standard design, not a search for a better answer. If the instrument is strong, I expect a clearer test of whether the price puzzle comes from the method |
| Add central bank forecasts as controls | Should remove the "reacting to expected inflation" problem the oil test pointed to |
| Shadow rates for 2009–2021 | A closer measure of policy at zero than bond yields; should give clearer post-2008 results |
| Bias-corrected bootstrap (Kilian, 1998) for the VAR bands | Better centred bands, small changes to the results |
| Claim 2: does money supply cause inflation? | Theory says yes in the long run. I expect a weak link in low-inflation periods |
| Claim 3: the Phillips curve | Lower unemployment should push inflation up. I expect this link to have flattened since the 1990s |

## Data

US: FRED. UK: ONS (CPI, unemployment, industrial production), Bank of England (Bank Rate), OECD via FRED (CPI before 1988), BIS via FRED (sterling effective exchange rate). Policy surprises: Jarocinski and Karadi (2020, updated) via the authors' GitHub, and the Bank of England UKMPD (Braun, Miranda-Agrippino and Saha, 2024). Details in [`data/README.md`](data/README.md).

## Run it

```bash
pip install -r requirements.txt
python run_analysis.py      # writes results/ (about 2 minutes)
pytest                      # tests, including a check against statsmodels' VAR
```

## Structure

```
run_analysis.py      regressions, VARs, local projections, oil-shock test, exchange rate, extension to 2026, policy surprises, charts
src/load_data.py     builds the US and UK monthly panels
src/var.py           VAR, impulse responses, bootstrap
src/lp.py            local projections
src/proxy.py         proxy SVAR, LP-IV, Anderson-Rubin sets
tests/               unit tests
data/raw/            source data as downloaded
results/             summary tables and charts
```
