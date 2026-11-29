# Risk Lab

**English** · [한국어](README.ko.md)

**Live demo:** [giana-risk-lab.streamlit.app](https://giana-risk-lab.streamlit.app/?lang=en)

A Streamlit app that shows where a stock portfolio could be in a few weeks.

- **The front page is a calculator.** Enter stocks, an amount and a period, and it shows the value in a typical
  outcome, a 1-in-20 bad outcome and a 1-in-100 bad outcome, plus the chance of beating a market index. Below that:
  which stocks drive the swings, and what past crashes would have done to the same mix. Written for people with no
  finance background.
- **"Show the detailed analysis" opens the risk-desk view**: VaR and ES across methods, backtests, stress tests,
  performance attribution, intraday monitoring and liquidity. I first built it during the Bloomberg Global Trading Challenge to check our
  team's model book every day. The competition ranks teams on return relative to a benchmark, so this part reports
  every measure both in **absolute** terms and **relative to the benchmark**.

![Front page](docs/front_en.jpg)

## Detailed analysis: what it answers

| Tab | Question | Method |
|---|---|---|
| Outlook | Probability of beating the benchmark over the chosen period, and how bad the downside is | GARCH(1,1) on excess returns with earnings days removed → filtered historical simulation (20,000 paths) + each holding's historical earnings-day reactions added as jumps. Compared side by side with the model-free realized distribution |
| Risk | Size of a one-day loss; which holdings drive risk | Historical VaR/ES, beta, tracking error, information ratio, Euler decomposition of normal VaR (component VaR) |
| VaR | How much VaR depends on the method | Historical · variance-covariance · Cornish-Fisher · EWMA (RiskMetrics) · FHS-GARCH · GARCH-t (VaR and ES) · HAR / HAR-X (VaR and ES) · Monte Carlo (normal / multivariate t) |
| Backtest | Which method was actually right in the past | Rolling out-of-sample backtest of VaR and ES (adds GARCH(1,1)-t, HAR and HAR-X); Kupiec POF, Christoffersen independence and conditional coverage; Basel traffic light; ES backtests: Acerbi–Székely Z2 and McNeil–Frey exceedance residuals |
| Stress | What if a CPI surprise or a past crisis repeats | Replay of 5 CPI release days and 10 crisis windows (holdings not yet listed are proxied by beta); five-factor regression shocks |
| Attribution | Why the mix beat or trailed the benchmark over the past 1–12 months | Buy-and-hold with drifting weights; per-holding contribution; Brinson-Fachler sector allocation vs selection (sector ETFs as benchmark sectors, benchmark weights rolled back from current fund data, reconstruction error shown); factor attribution with betas estimated before the period; Carino linking so every breakdown sums exactly to the active return; a random-portfolio test (20,000 same-weight portfolios with stocks swapped within their sector from the S&P 1500) to ask whether the result is skill or luck |
| Intraday | Where the book stands versus the benchmark right now | 5-minute relative return against VaR lines, refreshed every 60 seconds |
| Liquidity | Can the book be exited quickly | Days to liquidate at a participation rate of average daily traded value |

<p float="left">
  <img src="docs/backtest_en.jpg" width="49%" />
  <img src="docs/stress_en.jpg" width="49%" />
</p>

## Design decisions

- **Relative first.** Rankings depend on return versus the benchmark, so VaR, ES and stress results are all
  reported for `book − benchmark` as well as for the book.
- **No double counting of earnings.** When estimating the ordinary-day distribution, past earnings reaction
  days are replaced with `β × benchmark`. Only holdings that report within the evaluation window get a jump
  drawn from their own past earnings-day excess returns, and that jump sample is shrunk by one ordinary day of
  idiosyncratic variance so the same day's noise is not counted twice.
- **Earnings reaction day.** A report before the 09:30 ET open reacts the same day; anything later reacts the
  next trading day. When the time is recorded as 00:00, the candidate day with the larger excess reaction is
  used. Trading days follow the NYSE holiday calendar.
- **No look-ahead.** Each day's backtest forecast uses only data up to the previous close; GARCH parameters are
  re-estimated every 20 days.
- **Don't trust the model blindly.** The Outlook tab shows the model distribution next to the realized distribution of
  the same book and a variance ratio (Lo–MacKinlay corrected), and explains in words why they differ (usually
  the current volatility regime).
- **No partial bars.** When the app runs during the session, yfinance's unfinished daily bar for today is
  dropped from the sample.
- **ES is backtested too.** VaR tests only count exceptions; the ES tests check how much was lost on those days.
  Acerbi–Székely (2014) Z2 gets its p-value by redrawing the period 2,000 times (seeded) from each method's own
  forecast distribution, not from the published critical values (which are for 97.5%, T=250 only). McNeil–Frey
  (2000) tests that (loss − ES)/σ on exception days averages zero with a studentized bootstrap. Both are one-sided.
  EWMA has no ES of its own and uses the normal ES at its volatility; Cornish-Fisher integrates its adjusted
  quantile over the tail.
- **GARCH-t.** GARCH(1,1) with unit-variance Student-t innovations; VaR and ES from the closed-form t quantile and
  t ES. On 250 days the fitted volatility runs a few percent low and ν is noisy (finite-sample effect), so a
  correct model under-covers. FHS-GARCH and GARCH-t are therefore estimated on 500 days while the other methods
  keep their window; the backtest starts where every method has enough history, so all methods are scored on
  the same days. On simulated t-GARCH data this cut the 99% Kupiec rejection rate from 15% to 5% (GARCH-t) and
  from 40% to 20% (FHS-GARCH).
- **HAR / HAR-X (volatility regression).** OLS of tomorrow's log squared return on log variance over the last
  day, week and month (HAR, Corsi 2009); HAR-X adds 3-month variance, leverage terms (yesterday's drop, 5-day
  downside semivariance) and the weight of holdings with a *projected* earnings report near the forecast day.
  Projections use past reports only (same quarter a year earlier + 364 days, else last + 91), never the
  announced calendar, because there is no record of when each date became known. With daily data the realized
  variance is just r², so the log needs a floor (1% of the 66-day mean) and the forecast is rescaled by
  c = mean(r²/exp ŷ) on the fit window; VaR/ES use the window's standardized residuals as in FHS. Both are fitted
  on the 500-day GARCH window and scored on the same days. Evidence (99%, 2011–2026, 3,750 test days, expected
  37.5): exceptions SPY EWMA 88 · FHS-GARCH 44 · GARCH-t 62 · HAR 53 · HAR-X 45; equal-weight 8 large caps
  78 · 54 · 56 · 52 · 45; the same book relative to SPY 55 · 46 · 34 · 52 · 49. HAR-X beats HAR on forecast
  likelihood and halves exceptions on earnings days, but it is not uniformly the best VaR (its exceptions still
  cluster on the book, and GARCH-t wins on relative returns). On the last 5 years (750 days) no absolute-return
  method is clearly better. Better volatility forecasts do not by themselves mean a better VaR.
  **Out-of-sample check (2026-11-30, quant_auto `ml/research/var_cluster.py`):** on 39 series not used in
  development (SPY 2000–2010, 18 sector/region/style ETFs over their full history, 20 random 8-stock S&P 500
  books), every method had more 99% exceptions than expected: 1,660 expected vs FHS-GARCH 2,133 (1.28×),
  HAR-X 2,332 (1.40×), GARCH-t 2,460 (1.48×). HAR-X being closest to nominal above is a single development
  series; over long samples FHS-GARCH covers best. A variant that adds GARCH(1,1) on HAR-X residuals cut
  independence rejections on books (8→2 of 20; 9→5 on 20 fresh books) but missed the pre-set bar (sign test
  p < .05), so it is not included.
- **FHS-GARCH ACI (adaptive tail).** The under-coverage comes from the tail, not the volatility level:
  out-of-sample r/σ̂ has a standard deviation of 1.02–1.05, but its 1% quantile is 6–11% deeper than the fit-window
  residuals. t and GPD tails, or quantiles of past out-of-sample residuals, stayed around 1.2× too many exceptions.
  Adaptive conformal calibration (Gibbs–Candès 2021) fixes the long-run rate: after frequent exceptions the next
  day's quantile level is lowered (γ = 0.005), and the level is clipped to [p/10, 5p] every day so that quiet
  stretches do not pile up into an over-conservative limit. Two pre-registered rounds on fresh series
  (quant_auto `ml/research/var_tail.py`, `var_aci.py`): ACI on HAR-X brought exceptions to 1.01× but averaged
  1.20× the HAR-X VaR; on FHS-GARCH with the clipped level it gave 1.08× expected exceptions, Kupiec rejections
  0/30 (HAR-X 20/30), at 1.08× the HAR-X VaR. 'FHS-GARCH ACI' is in the 1-day VaR table (level tuned on the last
  1,000 trading days) and the backtest (full replay). It fixes the long-run rate, not clustering.
- **numpy and pandas only.** No scipy: GARCH uses variance targeting to reduce the MLE to two parameters and
  evaluates a parameter grid in vectorized form. GARCH-t adds a ν grid on top of the same σ² paths and refines ν
  by golden-section search; the t distribution comes from the regularized incomplete beta function.
- **Bilingual.** Every visible string is written in Korean and English; switch at the top right or with
  `?lang=en` / `?lang=ko`.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py          # http://localhost:8501/?lang=en
```

The first load takes about 20 seconds to download prices back to 2007. Run from the repository root so the
page colours and fonts in `.streamlit/config.toml` apply.

### Using your own book

Edit tickers and weights (in percent) directly in the table on the front page. To keep a history of books and choose by
date, create a JSONL file and point the `BOOK_LOG` environment variable to it:

```jsonl
{"date": "2026-11-05", "kind": "My book", "kind_en": "My book", "book": {"MSFT": 0.15, "JPM": 0.15, "XOM": 0.10}}
```

Without `BOOK_LOG`, the app loads `sample_books.jsonl` (two hypothetical books).

### Streamlit Community Cloud

share.streamlit.io → Create app → this repository, branch `main`, main file `app.py`. Append `?lang=en` to the
app URL to open it in English.

## Tests

```bash
python3 -m pytest test_risk.py     # or, without pytest:
python3 -c "import test_risk as t; [f() for n,f in vars(t).items() if n.startswith('test_')]"
```

Forty-three checks on synthetic data with known answers: each VaR/ES method against theoretical values under a
normal distribution, component VaR summing to portfolio VaR, chi-square tail probabilities, the independence
test catching clustered exceptions, recovery of GARCH parameters from a simulated series, earnings reaction-day
mapping (before open, after close, Friday after close, 00:00), variance addition from jumps, unbiasedness of the
variance ratio, the NYSE holiday calendar, GARCH-t and the ES backtests, the longer GARCH window, and HAR/HAR-X (OLS recovers simulated HAR
coefficients, projected earnings dates use only past reports, no look-ahead in the backtest, paired test days), and FHS-GARCH ACI
(restores coverage when the tail thickens mid-sample; a full replay equals the backtest forecast; the 1,000-day live value stays within 10%).

## Structure

| File | Contents |
|---|---|
| `risk.py` | All calculations (VaR, ES, GARCH, FHS, backtests, stress, liquidity) |
| `data.py` | Book log, prices and earnings calendar; NYSE holiday calendar |
| `ui.py` | Page components (front-page figures, ruled tables, notes), money formatting (won or dollars), language switch |
| `app.py` | Page layout and text |
| `test_risk.py` | Calculation tests |

## Limitations

- All figures are in-sample estimates from historical data. If a book was selected on recent performance, its
  information ratio and mean return over the same window look better than they should.
- The outlook assumes the book is held unchanged until the evaluation date; stop-losses and rebalancing are not
  modelled.
- The backtest replays the current book over the full history; it is not the book's actual track record.
- Correlation between holdings' earnings reactions is ignored. Five-factor shocks are indicative only for
  holdings with low R².
- Prices and earnings dates come from yfinance. Intraday bars may be delayed, and requests from cloud hosts are
  occasionally rate-limited.

Not investment advice. The sample books are hypothetical and are not actual holdings.
