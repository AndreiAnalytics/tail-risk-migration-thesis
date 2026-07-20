# Session Notes — Packaging Phase
Last updated: 2026-07-15 (evening) — packaging phase complete except task #7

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
| 6 | Consolidate all scripts + notebook into one clean analysis notebook | **Done.** Built, narrative-consistency pass done, PELT/BinSeg + equivalence-margin-sweep cells added, 4 figure fixes applied, fully executed (85 cells, 42/42 code cells run, zero errors). Pushed. |
| 7 | Extend consolidated dataset with H1 2026 (Jan-Jul) data | **Deferred** -- explicit hold, do not start without go-ahead. Design already agreed (see below). |
| 8 | Fix confirmed critique points and AI-detector-proof main.tex prose | Done |
| 9 | Trim round 2 + full-document AI-tone pass on main.tex | Done |
| 10 | Fix narrative consistency in Thesis_Empirical_Summary.ipynb | Done |
| 11 | Assess and edit thesis figures for a clearer visual story | Done |
| 12 | Add analysis code to thesis appendix (Sonnet) | Done |

**Everything is pushed to GitHub as of commit `b09adab`.** The only open item
in the whole packaging phase is task #7, which is explicitly parked pending
a go-ahead. If nothing else has changed since this note, the thesis, the
notebook, and all data needed to run it are in a consistent, complete,
verified state on another machine.

## Current thesis state

- `main.tex`: **88 pages**, compiles clean (bibtex + pdflatex x2, exit 0, no
  undefined references/citations -- independently re-verified after every
  agent pass this session, not just trusted from agent reports).
- Page count history this session: 76 (start) -> 79 (equivalence-test
  additions) -> 77 (trim pass #5) -> 79 (critique fixes #8) -> 78 (trim
  round 2 #9) -> 82 (figure pass #11, +4 genuine gaps filled / -1.5pp dead
  weight removed) -> 88 (code appendix #12). **User's standing view: still
  possibly too long for a Bachelor's thesis** -- worth another trim look
  once/if nothing else is being actively added. Not started, no go-ahead
  given yet.
- `Thesis_Empirical_Summary.ipynb`: 85 cells (42 code), fully executed, zero
  errors, cross-checked cell-by-cell against `main.tex` and the archived
  `*_output.txt` ground truth with zero contradictions found (by an
  independent audit agent, then spot-verified further by the main session).
- Known pre-existing (not fixed, not urgent) cosmetic issue: the custom
  `lstlisting` environment (`main.tex` lines ~34-41, a `fancyvrb` `Verbatim`
  alias) silently discards the `caption=`/`label=` bracket options passed to
  `\begin{lstlisting}[...]`. Affects all 8 code listings in the appendix (4
  from before this session, 4 added in task #12). Not a reader-facing gap --
  every listing has a full section header (e.g. "C.1 GAS-t(mu) Filter and
  Log-Likelihood") plus a substantive lead-in paragraph -- but if true
  figure/table-style captions are wanted, the macro would need a real fix
  (e.g. implementing an actual `\caption`-capable wrapper, since the real
  `listings`/`caption` packages aren't available in this TinyTeX install).

## Deferred, explicit hold -- do not start without a go-ahead

- **Big trim round 3**: see page-count history above. Would need to look at
  what's grown since round 2 -- specifically the 4 new figures + their
  captions (task #11) and the new code appendix (task #12) -- for anything
  compressible without losing content.
- **H1 2026 data extension** (task #7): now has two motivations -- (a) does
  the sup-F test find a new break in Jan-Jul 2026 or confirm continuation of
  the current regime, and (b) resolving whether the lambda_L late-2024/2025
  rebound (disclosed in main.tex as of task #9, real sub-phase numbers: BTC-
  NVDA trough 0.04 through mid-2024, climb to 0.20 from Jul 2024, 0.28 final
  window) is a real, deepening trend or a transient blip, since 365-day
  rolling windows are heavily autocorrelated and one uptick can't distinguish
  stable-new-regime from noise. Design already agreed: don't touch the
  primary Crypto/AI calendar era split; extend the "late AI" window and let
  the existing break-detection code answer the regime question; BTC
  extension via Binance (easy), equities via yfinance hourly bars (yfinance
  keeps ~730 trailing days, covers Jan-Jul 2026 -- NOT a fresh WRDS/TAQ
  pull). Caveat: Yahoo's hourly bars are not true VWAP like the existing TAQ
  pipeline -- validate via an overlap comparison against 2025 TAQ data (same
  method as `VWAP_Validation.py`) before splicing, to avoid a false-positive
  break right at the 2025/2026 seam.

## Key methodological decisions/context from this session

- TAQ-derived unified datasets (`Data/Unified_Market_Data_Adjusted.csv`,
  `Data/Unified_Market_Data_BTC_2018_2025.csv`) were pushed to GitHub --
  judged sufficiently aggregated/derived that the TAQ redistribution
  restriction doesn't apply (explicit user call). Also pushed:
  `Data/BTC_2018_2025_raw.csv` and `Data/daily_prehistory.csv` (both non-TAQ:
  Binance API and public Yahoo data respectively) -- needed for the notebook
  to run end-to-end on a fresh clone (overnight-transmission and
  daily-frequency cells depend on them). Everything else in `Data/` (the
  per-year TAQ-derived equity files) remains correctly gitignored. **Repo is
  now clone-and-run capable for the full notebook, not just the thesis
  text.**
- Equivalence test margin: calibrated at a 10% Expected-Shortfall-change
  tolerance; sensitivity-checked across 5-25%. The headline BTC-NVDA AI
  verdict never flips to DIFFERENT at any tested tolerance -- the underlying
  signal is robust, but the specific "EQUIVALENT" label depends on accepting
  >=10% tolerance (disclosed in main.tex, and now also in the notebook's own
  reproduction of the sweep).
- The complete 12-pair equivalence taxonomy surfaced a real nuance: several
  pairs firmly rejected by the LR test (NVDA-AMD, NVDA-QQQ, both eras) land
  as INDETERMINATE rather than DIFFERENT under the equivalence criterion --
  not a contradiction, just two different questions (exact equality vs.
  economically-negligible difference), now explained in the text.
- `Thesis_Empirical_Summary.ipynb` uses warm-started optimization (small
  multi-start grids seeded at already-confirmed parameter values) rather than
  full 240-start grids -- validated as reproducing every published thesis
  number exactly.
- An independent cold-read audit (zero prior context) found the thesis's
  empirical substance "prize-caliber" but text-to-finding ratio inflated by
  repetition of the strongest findings, not hedging around weak ones -- i.e.,
  real substance, packaging needed work, which is what this whole session has
  been doing.
- Model choice convention this session: Fable is used for anything involving
  actual prose/narrative writing or judgment calls on framing; Sonnet (or the
  main session directly) handles mechanical/technical tasks (verification,
  git operations, code-listing formatting).
- Every agent's work this session was independently re-verified by the main
  session before committing (recompiling main.tex from scratch, spot-checking
  specific numeric/factual claims against ground-truth output files, actually
  viewing figures rather than trusting descriptions) -- this caught nothing
  wrong this round, but was worth doing given at least two agents this
  session hit rate-limit/session-limit interruptions with an accompanying
  safety-classifier-unavailable warning, which is reason enough to verify
  rather than trust blindly.

## 2026-07-20: Notebook re-execution landed (commit f70f8e6)

- Full 85-cell re-execution of Thesis_Empirical_Summary.ipynb completed clean
  (zero error outputs; per-cell timeout had to be disabled -- the TOST
  profile-CI cell alone runs >40 min).
- Corrected (centred) McNeil-Frey bootstrap: all 8 asset-era cells still pass,
  now with real p-values (one-sided p = 0.39-0.82) instead of the broken
  test's p~0.5-by-construction. Pass-branch wording used in main.tex with an
  explicit disclosure of the centred scheme.
- All headline numbers verified unchanged (LR p = 0.0027/0.6283, ORs
  4.11/8.35, TOST verdicts, nu estimates to 4 dp, Clayton/Merge/sup-F).
- Numbers that moved by design: co-exceedance under era-specific thresholds
  (crypto 12.36/10.49/14.86% N=801; AI 25.64/22.45/31.76% N=784; ratio ~2.1x
  against the corrected 5% conditional baseline, replacing the wrong 0.25%
  joint baseline and the 40-57x framing); Kupiec 5.0-5.4% / p = 0.27-0.91;
  ES ratios 0.95 -> 0.96 and QQQ benchmark 2.19 -> 2.21 (train-only refit).
- Section 4.6 prose restyled (the 15th and last AI-tone location). Document
  recompiles with zero errors/undefined refs at 84 pages.
- Finalization pipeline complete; all work pushed to PR #1 (review-fixes).
