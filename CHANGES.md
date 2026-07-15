# Thesis Changes — WU Prize / Supervisor Polish
Last updated: 2026-07-15

See also `SESSION_NOTES.md` for the full running task list, open decisions,
and context across the whole packaging phase (this file covers the original
equivalence-testing gap list only).

## Status

| Item | Status | Needs PC? |
|---|---|---|
| Write `equivalence_test.py` | DONE | Run on PC |
| Fix Gap 2 (H₀ error, line 1463) | DONE (2026-07-14) | No |
| Fix Gap 5 ("halves" × 3) | DONE, all 4 occurrences (2026-07-14/15) | No |
| Fix Gap 4 (independence caveat) | DONE (2026-07-14) | No |
| Plug equivalence results into thesis | DONE (all 12 pairs in tab:taxonomy, 2026-07-14) | No |
| Prize jury polish (captions, abstract) | Mostly done -- both figure captions added; abstract closer judged already present in substance, not duplicated | No |
| Margin-sensitivity disclosure (5-25% ES-tolerance sweep) | DONE (2026-07-14) | No |
| Overnight-transmission omitted-variable (NQ futures) limitation | DONE (2026-07-15) | No |
| ν-reliability defense (GARCH cross-validation argument) | DONE, sharpened (2026-07-15) | No |
| Triangulation-framing sentence in methods | DONE (2026-07-15) | No |
| 8.3 vs 8.4 odds-ratio mismatch | DONE, fixed to 8.3 (2026-07-15) | No |
| 33-observation gap footnote (Table sample coverage vs GAS-t table) | DONE (2026-07-15) | No |
| AI-detector-sounding prose pass (Ch. 1-3) | DONE (2026-07-15) | No |
| Diagnostics prose CC-failure undercount (missing NVDA Crypto) | Pending | No |
| λ_L late-2024/2025 rebound disclosure + post-break phase re-split | Pending -- design agreed, not yet written | No |
| Swap Ch.4 diagnostic figures to μ-model versions | Pending -- decided yes, not yet done | No |
| Add 4 new notebook-derived figures to main.tex (after cosmetic fixes) | Pending | No |
| Big trim round 2 (user: still too long for a Bachelor's thesis) | Deferred, explicit hold | No |

---

## Gap 1 — Equivalence testing (requires PC)

### What to run
```
cd C:\Users\andre\Documents\Bachelor_Thesis
python equivalence_test.py
```
Runtime: ~30–60 min (profiling ~300 GAS-t fits with warm starts).

### What the script produces
- `equivalence_test_output.txt` — full results table with Delta_hat, 90% CI, verdict
- `figures/equivalence_ci.png` — CI plot (can go in thesis or appendix)

### What to add to main.tex after running

**1. New subsection in methodology (~§3.5, after the LR test description near line 1010)**

Add after the paragraph ending "...asymptotically χ²(1) under the null." (line ~1011):

```latex
\subsection{From Non-Rejection to Equivalence}
\label{subsec:equivalence}

A likelihood-ratio test that fails to reject $H_0\!:\nu_A = \nu_B$ establishes
only that the data are consistent with equality, not that equality holds. To make
a positive equivalence claim we follow the two one-sided tests (TOST) approach
\citep{Schuirmann1987}: equivalence is declared if the 90\% profile confidence
interval for $\Delta\nu = \hat\nu_A - \hat\nu_B$ falls entirely within a
pre-specified margin $(-\delta, \delta)$.

The margin $\delta = [INSERT VALUE FROM OUTPUT]$ is calibrated from the
Expected Shortfall: it is the largest $|\Delta\nu|$ that produces less than a
10\% change in the 5\%-ES of a $t(\nu)$ distribution evaluated at the midpoint
$\nu = 2.28$ of the two AI-era estimates. This links the statistical margin to
the risk-economic quantity the thesis ultimately uses to express the result.
The profile CI is obtained by fixing $\Delta\nu$ on a grid, maximising the joint
log-likelihood over all remaining parameters, and inverting the LR criterion
at the 90\% level ($\chi^2_{1,0.90} = 2.706$).
```

**2. After the existing LR result paragraph in §4.2 (around line 1375)**

Find: "There is no statistical evidence that BTC and NVDA belong to different
tail classes in the AI era"

Add immediately after:
```latex
The profile 90\% confidence interval for $\Delta\nu = \hat\nu_{\mathrm{BTC}}
- \hat\nu_{\mathrm{NVDA}}$ in the AI era is $[INSERT\_LO, INSERT\_HI]$,
entirely contained within the ES-calibrated equivalence margin
$(-[INSERT\_DELTA], [INSERT\_DELTA])$: the two assets are not merely
statistically indistinguishable but positively equivalent within a margin that
corresponds to a 10\% difference in Expected Shortfall
(Section~\ref{subsec:equivalence}).
```

**3. Taxonomy table (tab:taxonomy, around line 1396)**

Add a "Verdict" column replacing the current caption note about bold p-values.
New column values (fill in after running):

| Pair | Era | Verdict |
|---|---|---|
| BTC–NVDA | Crypto | Different |
| BTC–NVDA | AI | **[INSERT FROM OUTPUT]** |
| BTC–AMD | Crypto | **[INSERT FROM OUTPUT]** |
| BTC–AMD | AI | **[INSERT FROM OUTPUT]** |
| BTC–QQQ | Crypto | Different |
| BTC–QQQ | AI | Different |
| NVDA–AMD | Crypto | Different |
| NVDA–AMD | AI | Different |
| NVDA–QQQ | Crypto | Different |
| NVDA–QQQ | AI | Different |
| AMD–QQQ | Crypto | Different |
| AMD–QQQ | AI | Different |

New caption: replace "Bold $p$-values indicate pairs that share a tail class at
the 5\% level" with "The Verdict column reports the equivalence-test outcome
(Section~\ref{subsec:equivalence}): Equivalent if the 90\% profile CI for
$\Delta\nu$ lies within the ES-calibrated margin; Indeterminate if the CI
overlaps the margin boundary; Different if the LR test rejects at 5\%."

**4. Add citation to references.bib**

```bibtex
@article{Schuirmann1987,
  author  = {Schuirmann, Donald J.},
  title   = {A Comparison of the Two One-Sided Tests Procedure and the
             Power Approach for Assessing the Equivalence of Average
             Bioavailability},
  journal = {Journal of Pharmacokinetics and Biopharmaceutics},
  year    = {1987},
  volume  = {15},
  number  = {6},
  pages   = {657--680},
  doi     = {10.1007/BF01068419}
}
```

---

## Gap 2 — Statistical error at lines 1463–1466 (no PC needed)

### The problem
Current text: "the two non-rejections are decisions in favour of $H_0$,
which multiple-testing corrections only reinforce."

"Decisions in favour of H₀" is wrong in classical NHST — you can never accept H₀.
"Corrections only reinforce" is backwards logic. Prof. Grün will flag this.

### The fix
Find in main.tex (around line 1463):
```
and the two
non-rejections are decisions in favour of $H_0$, which multiple-testing
corrections only reinforce.
```

Replace with:
```
and the two non-rejections --- BTC--NVDA ($p = 0.628$) and BTC--AMD Crypto
($p = 0.424$) --- remain non-rejections under any Bonferroni threshold,
as both $p$-values far exceed any corrected critical value.
```

(Once Gap 1 is done, this sentence will be further upgraded to reference the
equivalence test results instead.)

---

## Gap 4 — Independence assumption caveat (no PC needed)

### The problem
The paired LR test adds LL_A + LL_B assuming the two series contribute
independent likelihood terms. But BTC and NVDA returns overlap during equity
trading hours, so this is approximate.

### The fix
In §3.6 (Student-t GAS Model Specification, inference on ν section, around
line 998), after the paragraph on the LR test construction, add:

```latex
A technical caveat attaches to the paired likelihood. The LR statistic
$\Lambda = 2[\ell(\hat\theta_{\mathrm{free}}) - \ell(\hat\theta_{\mathrm{restricted}})]$
is constructed by summing two log-likelihoods estimated on series that share
a contemporaneous correlation during overlapping trading hours, so the
$\chi^2(1)$ reference distribution is approximate. Two features of the data
mitigate this: Bitcoin trades continuously while the equity series covers only
equity-market hours (04:00--19:00~EST), so the two series are not jointly
observed for all $t$; and the pattern of rejections and non-rejections is
replicated under an independent GARCH(1,1)-$t$ benchmark
(Section~\ref{sec:gas_results}), where the fitted distributions differ in
dynamics but the $\nu$-ordering is preserved.
```

---

## Gap 5 — "halves" is factually wrong in 3 places (no PC needed)

### The numbers
- Deseasonalized Δν gap: 1.12 (crypto) → 0.70 (AI) = 37.5% reduction (NOT half)
- LR statistic: 58.879 → 15.461 = 74% reduction (quartered, NOT halved)
- "halves (LR 59 → 15)" in the synthesis table is self-contradictory

### Lines to fix

**Line 101 (abstract):**
Change: `while the innovation gap between the two assets halves`
To: `while the innovation gap between the two assets narrows by 38\%`

**Lines 1832–1833:**
Change: `the deseasonalised gap between Bitcoin and NVDA \emph{halves} from
the crypto era to the AI era (LR statistic falling from 59 to 15)`
To: `the deseasonalised gap between Bitcoin and NVDA narrows substantially
across eras --- the LR statistic falls from 59 to 15, a fourfold reduction ---`

**Line 1950–1951 (synthesis table):**
Change: `gap halves (LR $59 \to 15$) but does not close`
To: `gap narrows fourfold (LR $59 \to 15$) but does not close`

**Line 1996:**
Change: `gap halves across eras) without meeting`
To: `gap narrows across eras) without meeting`

---

## Prize jury polish (no PC needed, do last)

1. **Abstract closing line** — add as the final sentence of the abstract:
   `NVDA stopped crashing with Bitcoin as it began crashing like it.`

2. **Figure caption: rolling_lambdaL_merge.png** (around line 1714)
   Add to caption: `The death of GPU mining at the Ethereum Merge left
   co-crash dependence untouched, ruling out a fundamental channel.`

3. **Figure caption: overnight_OR.png** (around line 1751)
   Add to caption: `Windows are strictly non-overlapping with equity trading hours.`

4. **Consistency** — search for `0.0000` in the thesis and replace with
   `{<}0.001` in all p-value contexts (the output log format leaks into tables).
