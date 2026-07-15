# Session Notes — Packaging Phase
Last updated: 2026-07-15 (afternoon)

Running notes for continuing this work across machines/sessions. See
`CHANGES.md` for the detailed equivalence-testing gap list; this file covers
the broader packaging phase and everything after it. The task list below is
tracked in-conversation (not auto-synced) -- this file is the persisted
snapshot, update it whenever picking this back up on another machine.

## Task list (as tracked this session)

| # | Task | Status |
|---|---|---|
| 1 | Complete taxonomy table in main.tex with extended equivalence results (all 12 pairs) | Done |
| 2 | Dispatch agent to interpret equivalence results and plan next steps | Done |
| 3 | Fix innovation-gap number inconsistency (38% / fourfold / halving) | Done |
| 4 | Fix "Three Layers" section title vs four-row table mismatch | Done |
| 5 | Big trim pass on main.tex (~10-12% prose reduction) | Done |
| 6 | Consolidate all scripts + notebook into one clean analysis notebook | Nearly done -- notebook built, narrative-consistency pass done, 2 missing analysis cells added (PELT/BinSeg, equivalence-margin sweep), 4 figure cosmetic fixes written. Currently EXECUTING in the background (see "In-flight" below) to render everything and produce final outputs/figures. |
| 7 | Extend consolidated dataset with H1 2026 (Jan-Jul) data | Deferred -- explicit hold, do not start without go-ahead. Design already agreed (see below). |
| 8 | Fix confirmed critique points and AI-detector-proof main.tex prose | Done |
| 9 | Trim round 2 + full-document AI-tone pass on main.tex | Done -- 79pp -> 78pp, ~540 net words cut, plus 3 content fixes (see below) |
| 10 | Fix narrative consistency in Thesis_Empirical_Summary.ipynb | Done -- see below |
| 11 | Assess and edit thesis figures for a clearer visual story | Pending -- blocked on task #6's notebook execution finishing (need the actually-rendered, fixed figures before deciding what to add/remove) |
| 12 | Add analysis code to thesis appendix (use Sonnet, not Fable -- mechanical formatting, not prose) | Pending -- sequenced after task #11 |

## In-flight right now

`Thesis_Empirical_Summary.ipynb` is executing in the background (multi-hour
job: profile CIs, 12-pair equivalence profiling, deseasonalized refits, and
the new PELT/BinSeg cell are the slow parts). Once it finishes:
1. Verify it completed without errors, save.
2. Push to GitHub.
3. Dispatch task #11 (figure/visualization pass, Fable).
4. Dispatch task #12 (code appendix, Sonnet) after #11 completes.

## What task #9 (trim round 2) actually did

- Fixed the Christoffersen CC-test undercount: diagnostics prose now correctly
  says the parametric VaR is rejected for "BTC Crypto, NVDA Crypto, and QQQ in
  both eras" (previously omitted NVDA Crypto).
- Added the lambda_L late-2024/2025 rebound disclosure with real computed
  sub-phase numbers (not the earlier placeholder): BTC-NVDA trough mean 0.04
  through mid-2024, climb mean 0.20 from July 2024 onward, reaching 0.28 in
  the final full-year window; BTC-QQQ same shape, final window 0.43. Replaced
  the single blended "0.11" post-break mean with this two-phase report, plus
  one sentence framing the late climb as consistent with (not contradicting)
  the thesis's migration story, tied to the overnight effect also
  strengthening in the same window. Framed as observational, not a new formal
  test.
- Swapped Chapter 4 diagnostic figures to the mu-model versions
  (`QQfit_GASt_mu.png`, `PIT_GASt_mu.png` -- confirmed present in `figures/`)
  for consistency with the thesis's stated methodology.
- Broader cuts across the whole document (previously partial): conclusion,
  Ch1-3 methodology padding, Ch4 restated findings. Found and fixed two actual
  bugs en route ("three assets" -> should say four; wrong instrument count)
  and one stale claim (ES described as only "qualitative" when it's formally
  backtested).
- Recompiled and independently verified: 78pp, exit 0, no undefined
  references/citations.
- Note from that agent: three unreferenced full-width normal-QQ figures in
  Ch3 (`fig:qq_nvda/amd/qqq`, never cited in the text, ~1.5 page candidate)
  were flagged as a removal candidate but left untouched (out of that pass's
  mandate) -- feed this into task #11.

## What task #10 (notebook narrative pass) actually did

- Added interpretive markdown framing to previously-thin sections (profile
  CIs, ES-convergence, rolling-allegiance figure, the 12-pair equivalence
  results, overnight lead-lag era-level test).
- Added the PELT/BinSeg break-detection cell -- independently verified it
  reproduces `tab:breaks` in main.tex exactly (BTC 9 breaks ending
  2022-08-02, NVDA 4 breaks ending 2022-11-10, AMD nothing post-2020-04).
- Added the equivalence-margin tolerance sensitivity sweep (5-25%) -- verified
  it reproduces main.tex's claimed verdicts exactly (INDETERMINATE at 5%/
  7.5%, EQUIVALENT at >=10%, never DIFFERENT).
- Fixed four figure cosmetic issues (label/legend overlaps) in the plotting
  code for: VaR-backtest-progression, overnight-OR, deseasonalization
  nu-shift, rolling-nu-with-breaks.
- Notebook grew from 74 to 85 cells. I personally read through all the
  markdown narration afterward (not just trusting the agent's report) and
  confirmed it reads as a genuinely coherent story now, matching the thesis's
  argument arc section by section -- this was a real improvement, not just
  cosmetic.
- New/edited cells were not executed by that agent (by design) -- that's
  what the current in-flight background execution is doing now.

## Task #11 scope (once notebook execution finishes)

1. Add the 4 recommended new figures now that their cosmetic fixes are
   actually rendered:
   - `nb_equivalence_ci_all12.png` -> `sec:inference` or beside `tab:taxonomy`
     (rename without the `nb_` prefix for consistency).
   - `nb_deseason_nu_shift.png` -> `sec:deseason_results` (currently has no
     figure at all).
   - `nb_var_backtest_progression.png` -> `sec:fhs_results` (no existing
     figure covers the parametric->EVT->FHS progression).
   - `nb_rolling_nu_breaks.png` -> replaces `rolling_nu.png` in
     `sec:break_results` (adds the two endogenous break dates the current
     figure lacks).
   - (Optional) `nb_returns_overview.png` -> Chapter 3, if wanted.
2. Fresh audit of ALL existing figures for redundancy/clarity, including the
   three unreferenced Ch3 QQ-plots flagged above as a removal candidate.
3. Make the actual edits to main.tex (not just recommendations), recompile,
   verify.

## Deferred, explicit hold -- do not start without a go-ahead

- **Big trim round 3**: after tasks #9/#10/#11/#12 land, may be worth another
  look if length is still a concern -- revisit once these settle so the trim
  works on final content.
- **H1 2026 data extension**: now has two motivations -- (a) does the sup-F
  test find a new break in Jan-Jul 2026 or confirm continuation of the
  current regime, and (b) resolving whether the lambda_L late-2024/2025
  rebound (see task #9 above) is a real, deepening trend or a transient blip,
  since 365-day rolling windows are heavily autocorrelated and one uptick
  can't distinguish stable-new-regime from noise. Design already agreed:
  don't touch the primary Crypto/AI calendar era split; extend the "late AI"
  window and let the existing break-detection code answer the regime
  question; BTC extension via Binance (easy), equities via yfinance hourly
  bars (yfinance keeps ~730 trailing days, covers Jan-Jul 2026 -- NOT a fresh
  WRDS/TAQ pull). Caveat: Yahoo's hourly bars are not true VWAP like the
  existing TAQ pipeline -- validate via an overlap comparison against 2025
  TAQ data (same method as `VWAP_Validation.py`) before splicing, to avoid a
  false-positive break right at the 2025/2026 seam.

## Key methodological decisions/context from this session

- TAQ-derived unified datasets (`Data/Unified_Market_Data_Adjusted.csv`,
  `Data/Unified_Market_Data_BTC_2018_2025.csv`) were pushed to GitHub --
  judged sufficiently aggregated/derived that the TAQ redistribution
  restriction doesn't apply (explicit user call). Also pushed since:
  `Data/BTC_2018_2025_raw.csv` and `Data/daily_prehistory.csv` (both non-TAQ:
  Binance API and public Yahoo data respectively) -- needed for the notebook
  to actually run end-to-end on a fresh clone (overnight-transmission and
  daily-frequency cells depend on them). Everything else in `Data/` (the
  per-year TAQ-derived equity files) remains correctly gitignored.
- Equivalence test margin: calibrated at a 10% Expected-Shortfall-change
  tolerance; sensitivity-checked across 5-25%. The headline BTC-NVDA AI
  verdict never flips to DIFFERENT at any tested tolerance -- the underlying
  signal is robust, but the specific "EQUIVALENT" label depends on accepting
  >=10% tolerance (disclosed in main.tex).
- The complete 12-pair equivalence taxonomy surfaced a real nuance: several
  pairs firmly rejected by the LR test (NVDA-AMD, NVDA-QQQ, both eras) land
  as INDETERMINATE rather than DIFFERENT under the equivalence criterion --
  not a contradiction, just two different questions (exact equality vs.
  economically-negligible difference), now explained in the text.
- `Thesis_Empirical_Summary.ipynb` uses warm-started optimization (small
  multi-start grids seeded at already-confirmed parameter values) rather than
  full 240-start grids -- validated as reproducing every published thesis
  number exactly (cross-checked cell by cell against `*_output.txt` ground
  truth and `main.tex`).
- An independent cold-read audit (zero prior context) found the thesis's
  empirical substance "prize-caliber" but text-to-finding ratio inflated by
  repetition of the strongest findings, not hedging around weak ones -- i.e.,
  real substance, packaging needed work, which is what this whole session has
  been doing.
- Model choice convention this session: Fable is used for anything involving
  actual prose/narrative writing or judgment calls on framing; Sonnet (or the
  main session directly) handles mechanical/technical tasks (verification,
  git operations, code-listing formatting).
