# Tail-Risk Migration from Crypto to AI Equities

**Bachelor thesis — Vienna University of Economics and Business (WU), 2026**
Andrei Mija · Supervisor: Bettina Grün, Institute for Statistics and Mathematics

Hourly-frequency tail-risk analysis of BTC, NVDA, AMD, and QQQ (2018–2025),
asking whether the speculative capital that once defined crypto markets carried
its tail risk into AI-sector equities.

---

## The finding, in one sentence

> **NVDA's crash profile matches Bitcoin's euro for euro — not because it trades
> like Bitcoin moment to moment, but because its tail risk migrated into the
> gaps of the trading day, priced off information (including Bitcoin's own
> overnight tape) that arrives while the equity market sleeps.**

## The four-layer result

| Layer | Evidence | Verdict |
|---|---|---|
| **Hourly loss distribution** (raw grid, diurnal structure included) | GAS-t LR test: BTC≠NVDA in crypto era (p=0.003), BTC=NVDA in AI era (p=0.63); validated ES ratio 1.93 → 0.95; average 5%-tail hour costs EUR 17,207 (BTC) vs EUR 17,216 (NVDA) per 1m — identical to a tenth of a basis point | **Converged, persists** |
| **Innovation process** (intraday diurnal cycle removed) | Deseasonalised LR: rejected in both eras (p=0.0001 AI era); gap halves across eras (LR 59→15) but never closes; Hill calibration concurs | **Partial convergence only** |
| **Daily co-crash dependence** | Clayton λ_L: 0.03 → 0.56 (2022 macro shock) → 0.13 (decays to baseline); Ethereum Merge (death of the GPU-mining channel, 2022-09-15) passes with no effect — fundamental channel ruled out | **Transient, reverted** |
| **Overnight transmission** | BTC overnight crash → NVDA opening-hour tail: OR 4.1 (crypto era) → 8.4 (AI boom), p<0.001, strictly non-overlapping windows; direction of lead reversed between eras | **Strengthened, persists** |

The equivalence of hourly loss distributions is real and economically complete
(holders bear the diurnal cycle), but it is carried by NVDA's **diurnal risk
architecture** — tail events concentrate in overnight gaps, premarket, and the
open, on 5–9× median volume (genuine repricing, not illiquidity) — rather than
by a Bitcoin-like trading process. The thesis found its own headline
overclaimed and reports the decomposition as the contribution.

## Chronology of the analysis (the robustness campaign)

1. **Core model**: GAS-t(μ) score-driven volatility (Creal–Koopman–Lucas /
   Harvey), ν as tail-class fingerprint; 240-start Nelder–Mead grids, numba JIT;
   estimates stable to 4 decimals across repeated runs.
2. **Complete pairwise taxonomy** (12 LR tests): crypto-era partition {BTC~AMD};
   AI-era partition {BTC~NVDA, BTC~AMD}; index excluded at era level.
3. **Risk-model validation**: parametric t-VaR fails Kupiec everywhere →
   GARCH-EVT (McNeil–Frey) improves → **rolling filtered historical simulation
   passes 8/8 Kupiec and 8/8 McNeil–Frey ES tests** (walk-forward, N=1000).
4. **Timing**: sup-F permutation test on rolling ν dates NVDA's tail break to
   **April 2023** (four months post-ChatGPT); BTC's to August 2020. PELT on
   |returns| independently finds November 2022 (ChatGPT month) for NVDA.
5. **Natural experiment**: the Ethereum Merge kills the GPU-mining channel on a
   known date → no dependence response → fundamental channel eliminated;
   2022 dependence spike identified as macro, not integration.
6. **Directionality**: true overnight windows built from 24/7 BTC data
   (unified dataset only spans equity hours) — BTC's night leads the equity
   open; the reverse dominated in the crypto era.
7. **Boundary tests that reshaped the thesis**: daily-frequency test (rejects
   equivalence), mid-session-only test (rejects), Hill parametric-bootstrap
   calibration (equities lighter than fitted t in the extreme), and per-year ×
   per-hour **deseasonalisation** (rejects, p=0.0001) — four independent
   constructions agreeing that the equivalence lives in the diurnal
   architecture. Tail anatomy confirms the architecture is real risk:
   NVDA's tail events occur at the open/premarket on 5–9× median volume.
8. **Profile-likelihood CIs** for ν validate Wald inference away from the
   ν=2 boundary (AMD's lower bounds boundary-censored, disclosed).

## Repository map

| File | Purpose |
|---|---|
| `main.tex`, `references.bib` | The thesis (compiles with pdflatex + bibtex; 76 pp) |
| `Results_Check.ipynb` | Complete analysis notebook, §1–§23 (65 cells, self-contained) |
| `run_horse_race.py` | Main pipeline: GAS-t + GARCH fits, diagnostics, EVT, FHS, LR tests (§11–16) |
| `narrative_tests.py` | Full LR matrix, sub-era tests, rolling-ν gap |
| `tail_class_taxonomy.py` | All 6 pairs × 2 eras + NVDA allegiance figure |
| `perspective_tests.py` / `perspective_tests2.py` | Hill, co-exceedance logits, overnight lead–lag (v2 = corrected windows) |
| `hill_calibration.py` | Parametric bootstrap: observed Hill vs fitted t(ν) band |
| `merge_event_test.py` | Ethereum Merge natural experiment (copulas, DiD logit) |
| `overnight_by_period.py` | Overnight transmission by regime |
| `daily_prehistory_test.py`, `fetch_daily_prehistory.py` | Daily-frequency tests back to 2005 |
| `rth_robustness.py` | Mid-session-only refit |
| `deseasonalized_test.py` | **The decisive test**: per-year × per-hour deseasonalisation |
| `tail_anatomy.py` | Where tail events live (hour buckets × volume) |
| `profile_ci.py` | Profile-likelihood CIs for ν |
| `make_ch4_figures.py` | ES bridge / overnight OR / Hill calibration figures |
| `*_output.txt` | Logged output of every script (results as reported in the thesis) |
| `figures/` | All thesis figures |

## Data (not included)

The hourly equity data derive from **NYSE TAQ millisecond trades** (licensed —
cannot be redistributed); BTC hourly data from the Binance API. The thesis
appendix (`main.tex`, Chapter "Data Processing Code") contains the complete
extraction, filtering, bar-construction, split-adjustment, and unification
code. Expected inputs:

- `Data/Unified_Market_Data_BTC_2018_2025.csv` — unified hourly VWAP bars
  (BTC filtered to equity hours 04:00–19:00)
- `Data/BTC_2018_2025_raw.csv` — full 24/7 hourly BTC (needed for overnight tests)
- `Data/daily_prehistory.csv` — daily closes 2005–2025 (rebuild with
  `fetch_daily_prehistory.py`, public Yahoo data)

## Requirements

Python ≥3.11: `numpy pandas scipy numba matplotlib statsmodels yfinance ruptures`.
See `requirements.txt` for a pinnable install (`pip install -r requirements.txt`).
On Windows, run scripts with `PYTHONIOENCODING=utf-8`. Full-grid fits use
numba; the notebook contains an accelerator cell that must run before §11.
`ruptures` is only needed for the PELT/BinSeg structural-break cell in
`Thesis_Empirical_Summary.ipynb`; that cell skips gracefully with a note if
it's missing.

## Honest limitations

Four assets, not a cross-section; mechanism identified by elimination (no flow
data); Christoffersen independence fails 7/8 (violation clustering unmodelled);
sub-era splits are post-hoc-labelled dating evidence; the headline equivalence
must always be quoted with its scope (hourly horizon, diurnal structure
included).
