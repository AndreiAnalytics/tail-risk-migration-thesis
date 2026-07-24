"""
equivalence_test.py — Profile CI for Delta_nu and ES-calibrated equivalence test.

CONTEXT
-------
The thesis uses "fail to reject H0: nu_BTC = nu_NVDA" as evidence of tail-class
equivalence (p = 0.628, AI era). A statistician will flag this: non-rejection is
not evidence of equivalence. This script replaces that framing with a proper
equivalence test using a profile CI for Delta_nu = nu_A - nu_B.

METHOD
------
1. Calibrate the equivalence margin delta from ES economics:
   Find |Delta_nu| at nu ~ 2.3 that causes a 10% change in 5%-ES of t(nu).
   This makes the margin substantive (linked to actual risk) rather than arbitrary.

2. For each pair, profile the joint log-likelihood over a grid of fixed Delta values:
   - Fix Delta = nu_A - nu_B
   - Maximize over all other params (muA, omA, bA, aA, nuA, muB, omB, bB, aB)
   - LR(Delta) = 2 * (LL_free - LL_profile(Delta))
   - 90% CI for Delta = {Delta : LR(Delta) <= chi2(1, 0.90) = 2.706}

3. Equivalence verdict:
   - EQUIVALENT    if 90% CI for Delta is entirely within (-delta, +delta)
   - INDETERMINATE if CI overlaps the margin boundary
   - DIFFERENT     if CI is entirely outside the margin (or LR test rejects)

PAIRS TESTED
------------
  BTC-NVDA  AI      <- headline, must be EQUIVALENT
  BTC-NVDA  Crypto  <- must be DIFFERENT (validation)
  BTC-AMD   Crypto  <- currently p=0.424, expect EQUIVALENT
  BTC-AMD   AI      <- currently p=0.053, expect INDETERMINATE
  BTC-QQQ   AI      <- must be DIFFERENT (validation of margin)

OUTPUT
------
  equivalence_test_output.txt  — full results with CIs and verdicts
  figures/equivalence_ci.png   — CI plot showing margin and pairs

RESULTS GO INTO main.tex
------------------------
See CHANGES.md for exact line numbers and what to update.
"""
import sys, time
import numpy as np
import pandas as pd
from scipy import stats, integrate
from scipy.optimize import minimize, brentq
from scipy.special import gammaln
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Logging ──────────────────────────────────────────────────────────────────
class Tee:
    def __init__(self, *files): self.files = files
    def write(self, obj):
        for f in self.files:
            try: f.write(obj); f.flush()
            except Exception: pass
    def flush(self):
        for f in self.files:
            try: f.flush()
            except Exception: pass

log = open('equivalence_test_output.txt', 'w', encoding='utf-8')
sys.stdout = Tee(sys.__stdout__, log)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH = r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv'
ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'), 'AI': ('2022-01-01', '2025-12-31')}

# Confirmed nu values from narrative_tests_output.txt — used as warm starts
NU_CONFIRMED = {
    ('BTC',  'Crypto'): 2.1465, ('BTC',  'AI'): 2.2644,
    ('NVDA', 'Crypto'): 2.3450, ('NVDA', 'AI'): 2.2988,
    ('AMD',  'Crypto'): 2.1007, ('AMD',  'AI'): 2.1347,
    ('QQQ',  'Crypto'): 2.6157, ('QQQ',  'AI'): 2.5577,
}

PAIRS_TO_TEST = [
    ('BTC', 'NVDA', 'AI'),      # headline
    ('BTC', 'NVDA', 'Crypto'),  # must be DIFFERENT — validation
    ('BTC', 'AMD',  'Crypto'),  # currently same class
    ('BTC', 'AMD',  'AI'),      # borderline p=0.053
    ('BTC', 'QQQ',  'AI'),      # must be DIFFERENT — margin validation
]

# ── GAS-t core (copied verbatim from profile_ci.py / tail_class_taxonomy.py) ─
@njit(cache=True)
def _gas_filter_jit(mu, omega, beta, alpha, nu, y):
    T = len(y); f = np.empty(T); s2 = np.empty(T)
    var0 = 0.0
    for i in range(T): var0 += (y[i] - mu)**2
    var0 = max(var0 / T, 1e-8)
    f[0] = np.log(var0); s2[0] = var0
    for t in range(1, T):
        e = y[t-1] - mu
        u = (nu+1)*e*e/((nu-2)*s2[t-1]+e*e) - 1
        f[t] = omega + beta*f[t-1] + alpha*u
        v = np.exp(f[t])
        s2[t] = min(max(v, 1e-12), 1e6)
    return f, s2

def neg_loglik_mu(params, y):
    mu, omega, beta, alpha, nu = params
    if nu <= 2.05 or abs(beta) >= 0.9999 or alpha <= 0: return 1e10
    eps = y - mu; f, s2 = _gas_filter_jit(mu, omega, beta, alpha, nu, y)
    ll = (gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*np.log(np.pi*(nu-2))
          - 0.5*f - 0.5*(nu+1)*np.log(1+eps**2/((nu-2)*s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

def fit_gas_mu(y, nu_hint=None):
    """Full multi-start fit. If nu_hint provided, add it to the nu start grid."""
    v0 = max(np.var(y), 1e-8); lv0 = np.log(v0)
    y_mean = float(np.mean(y))
    nu_starts = [2.1, 2.5, 3.5, 5.0, 8.0, 15.0]
    if nu_hint is not None:
        nu_starts = [nu_hint] + nu_starts
    best_val = np.inf; best_res = None
    for mu0 in [0.0, y_mean]:
        for b0 in [0.70, 0.85, 0.92, 0.96, 0.99]:
            for a0 in [0.02, 0.05, 0.10, 0.20]:
                if a0 + b0 >= 0.9999: continue
                om0 = (1 - b0) * lv0
                for n0 in nu_starts:
                    try:
                        res = minimize(neg_loglik_mu, [mu0, om0, b0, a0, n0],
                                       args=(y,), method='Nelder-Mead',
                                       options={'maxiter': 50000, 'xatol': 1e-8, 'fatol': 1e-8})
                        if res.fun < best_val:
                            best_val, best_res = res.fun, res
                    except Exception:
                        pass
    return best_res

# ── Step 1: Calibrate delta from ES economics ─────────────────────────────────
print("="*70)
print("STEP 1 — Calibrate equivalence margin delta from 5%-ES of t(nu)")
print("="*70)

def es5_t(nu):
    """5% Expected Shortfall of standardised t(nu). Returns a positive number."""
    q05 = stats.t.ppf(0.05, df=nu)
    num, _ = integrate.quad(lambda x: x * stats.t.pdf(x, df=nu), -np.inf, q05)
    return -num / 0.05

nu_ref = 2.28   # midpoint of BTC(2.2644) and NVDA(2.2988) in AI era
es_ref = es5_t(nu_ref)
print(f"\nReference point: nu = {nu_ref}, ES5% = {es_ref:.6f}")

# Find delta such that |ES5(nu_ref + delta) - ES5(nu_ref)| / ES5(nu_ref) = 0.10
def es_rel_change(d):
    return abs(es5_t(nu_ref + d) - es_ref) / es_ref - 0.10

delta_upper = brentq(es_rel_change, 0.001, 2.0)
delta_lower = brentq(es_rel_change, -1.5, -0.001)
DELTA = min(abs(delta_upper), abs(delta_lower))

print(f"10% ES change at nu_ref={nu_ref}: delta_upper={delta_upper:.4f}, delta_lower={delta_lower:.4f}")
print(f"Equivalence margin DELTA = {DELTA:.4f}  (symmetric, conservative choice)")
print(f"Interpretation: |Delta_nu| < {DELTA:.4f} <=> less than 10% difference in 5%-ES")

# ── Load data ─────────────────────────────────────────────────────────────────
print("\nLoading data...", flush=True)
raw = pd.read_csv(DATA_PATH)
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()
print(f"Loaded {len(df):,} rows.", flush=True)

def get_y(sym, era):
    s, e = ERA_DATES[era]
    mask = (df['Symbol'] == sym) & (df['DateTime'] >= s) & (df['DateTime'] <= e)
    return df.loc[mask, 'Log_Return'].values * 100

# ── Warm up JIT ───────────────────────────────────────────────────────────────
print("Warming up JIT...", flush=True)
_gas_filter_jit(0.0, 0.01, 0.95, 0.05, 4.0, np.random.randn(100).astype(np.float64))
print("JIT ready.\n", flush=True)

# ── Step 2: Fit all needed cells ──────────────────────────────────────────────
print("="*70)
print("STEP 2 — Fit individual cells (validated against confirmed nu)")
print("="*70)
needed = set()
for sA, sB, era in PAIRS_TO_TEST:
    needed.add((sA, era)); needed.add((sB, era))

fits = {}
for sym, era in sorted(needed):
    t0 = time.time()
    y = get_y(sym, era)
    nu_hint = NU_CONFIRMED.get((sym, era))
    res = fit_gas_mu(y, nu_hint=nu_hint)
    fits[(sym, era)] = res
    conf = NU_CONFIRMED.get((sym, era), np.nan)
    flag = 'OK' if abs(res.x[4] - conf) < 0.02 else '*** MISMATCH - recheck'
    print(f"  {sym:4s} {era:8s}  nu={res.x[4]:.4f}  (expected {conf:.4f})  {flag}  ({time.time()-t0:.0f}s)",
          flush=True)

# ── Step 3: Profile CI for Delta_nu per pair ──────────────────────────────────
print("\n" + "="*70)
print("STEP 3 — Profile CI for Delta_nu = nu_A - nu_B")
print(f"         90% CI (chi2(1, 0.90) = 2.706)  |  TOST margin = +/-{DELTA:.4f}")
print("="*70)

CRIT_90 = stats.chi2.ppf(0.90, 1)   # 2.706 for 90% CI

def neg_ll_fixed_delta(params, delta, yA, yB):
    """
    Joint NLL with nu_B = nu_A - delta (delta = nu_A - nu_B is fixed).
    Free params: (muA, omA, bA, aA, nuA, muB, omB, bB, aB)
    """
    muA, omA, bA, aA, nuA, muB, omB, bB, aB = params
    nuB = nuA - delta
    if nuA <= 2.05 or nuB <= 2.05: return 1e10
    if abs(bA) >= 0.9999 or aA <= 0 or abs(bB) >= 0.9999 or aB <= 0: return 1e10
    return neg_loglik_mu([muA, omA, bA, aA, nuA], yA) + neg_loglik_mu([muB, omB, bB, aB, nuB], yB)

def profile_at_delta(delta, resA, resB, yA, yB):
    """Maximize joint LL with Delta fixed. Returns profile LL (positive)."""
    pA = resA.x; pB = resB.x
    # Init: nuA = nu_hat_A, nuB forced = nuA - delta
    nuA_init = pA[4]
    init = [pA[0], pA[1], pA[2], pA[3], nuA_init,
            pB[0], pB[1], pB[2], pB[3]]
    best_val = np.inf; best_res = None
    # Try a few warm starts for nuA in case the surface is bumpy
    for nuA_try in [nuA_init, nuA_init + delta/2, pB[4] + delta]:
        if nuA_try <= 2.05 or nuA_try - delta <= 2.05: continue
        x0 = [pA[0], pA[1], pA[2], pA[3], nuA_try,
               pB[0], pB[1], pB[2], pB[3]]
        try:
            r = minimize(neg_ll_fixed_delta, x0, args=(delta, yA, yB),
                         method='Nelder-Mead',
                         options={'maxiter': 50000, 'xatol': 1e-8, 'fatol': 1e-8})
            if r.fun < best_val:
                best_val, best_res = r.fun, r
        except Exception:
            pass
    return -best_val if best_val < 1e9 else np.nan   # return LL (positive)

results = {}

for sA, sB, era in PAIRS_TO_TEST:
    t0 = time.time()
    print(f"\n--- {sA}-{sB} {era} ---", flush=True)
    yA = get_y(sA, era); yB = get_y(sB, era)
    resA = fits[(sA, era)]; resB = fits[(sB, era)]

    nuA_hat = resA.x[4]; nuB_hat = resB.x[4]
    delta_hat = nuA_hat - nuB_hat
    ll_free = -resA.fun + (-resB.fun)

    print(f"  nu_{sA}={nuA_hat:.4f}, nu_{sB}={nuB_hat:.4f}, Delta_hat={delta_hat:.4f}", flush=True)
    print(f"  LL_free = {ll_free:.4f}", flush=True)

    # Grid over Delta: centre on delta_hat, extend +/-1.5
    delta_grid = np.linspace(delta_hat - 1.5, delta_hat + 1.5, 61)

    profile_lls = []
    for d in delta_grid:
        pll = profile_at_delta(d, resA, resB, yA, yB)
        profile_lls.append(pll)
        print(f"    delta={d:+.3f}  profile_LL={pll:.4f}  "
              f"LR={max(2*(ll_free-pll),0):.3f}", flush=True)

    profile_lls = np.array(profile_lls)
    lr_vals = np.maximum(2*(ll_free - profile_lls), 0)

    # Find 90% CI bounds by interpolation
    def ci_bound(direction):
        """Walk outward from delta_hat until LR crosses CRIT_90."""
        centre_idx = np.argmin(np.abs(delta_grid - delta_hat))
        indices = range(centre_idx, len(delta_grid)) if direction > 0 else range(centre_idx, -1, -1)
        for i in indices:
            if i + direction < 0 or i + direction >= len(delta_grid): break
            j = i + (1 if direction > 0 else -1)
            if lr_vals[i] <= CRIT_90 and lr_vals[j] > CRIT_90:
                # Linear interpolation
                frac = (CRIT_90 - lr_vals[i]) / (lr_vals[j] - lr_vals[i])
                return delta_grid[i] + frac * (delta_grid[j] - delta_grid[i])
        return np.nan

    ci_lo = ci_bound(-1)
    ci_hi = ci_bound(+1)

    # Verdict
    if np.isnan(ci_lo) or np.isnan(ci_hi):
        verdict = 'CI BOUNDARY — check grid'
    elif ci_hi < DELTA and ci_lo > -DELTA:
        verdict = 'EQUIVALENT'
    elif ci_lo > DELTA or ci_hi < -DELTA:
        verdict = 'DIFFERENT'
    else:
        verdict = 'INDETERMINATE'

    elapsed = time.time() - t0
    print(f"\n  RESULT: Delta_hat={delta_hat:+.4f}  90% CI=[{ci_lo:+.4f}, {ci_hi:+.4f}]", flush=True)
    print(f"  Margin: +/-{DELTA:.4f}  =>  {verdict}  ({elapsed:.0f}s)", flush=True)

    results[(sA, sB, era)] = {
        'nuA': nuA_hat, 'nuB': nuB_hat, 'delta_hat': delta_hat,
        'ci_lo': ci_lo, 'ci_hi': ci_hi, 'verdict': verdict,
        'delta_grid': delta_grid, 'lr_vals': lr_vals,
    }

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SUMMARY — Equivalence test results")
print(f"{'Pair':16s}  {'Era':8s}  {'Delta_hat':>10}  {'90% CI':>22}  {'Margin':>8}  Verdict")
print("-"*80)
for sA, sB, era in PAIRS_TO_TEST:
    r = results[(sA, sB, era)]
    print(f"{sA}-{sB:6s}  {era:8s}  {r['delta_hat']:>+10.4f}  "
          f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
          f"+/-{DELTA:.4f}  {r['verdict']}")

print(f"\nEquivalence margin DELTA = {DELTA:.4f} (10% ES change at nu_ref={nu_ref})")
print("90% CI = TOST-equivalent: EQUIVALENT iff CI entirely within (-DELTA, +DELTA)")

# ── Figure ────────────────────────────────────────────────────────────────────
import os; os.makedirs('figures', exist_ok=True)

fig, ax = plt.subplots(figsize=(10, 5))
colors = {'BTC-NVDA': '#333', 'BTC-AMD': '#888', 'BTC-QQQ': '#aaa'}
y_pos = {('BTC','NVDA','AI'): 4, ('BTC','NVDA','Crypto'): 3,
         ('BTC','AMD','Crypto'): 2, ('BTC','AMD','AI'): 1, ('BTC','QQQ','AI'): 0}
labels = {('BTC','NVDA','AI'): 'BTC–NVDA  AI  (headline)',
          ('BTC','NVDA','Crypto'): 'BTC–NVDA  Crypto',
          ('BTC','AMD','Crypto'): 'BTC–AMD   Crypto',
          ('BTC','AMD','AI'): 'BTC–AMD   AI',
          ('BTC','QQQ','AI'): 'BTC–QQQ   AI  (control)'}

ax.axvspan(-DELTA, DELTA, alpha=0.12, color='green', label=f'Equivalence margin ±{DELTA:.3f}')
ax.axvline(0, color='gray', lw=0.8, ls='--')

VERDICT_COLORS = {'EQUIVALENT': 'green', 'INDETERMINATE': 'orange',
                  'DIFFERENT': 'red', 'CI BOUNDARY — check grid': 'purple'}
for key, r in results.items():
    y = y_pos[key]
    col = VERDICT_COLORS.get(r['verdict'], 'black')
    ax.plot([r['ci_lo'], r['ci_hi']], [y, y], lw=3, color=col)
    ax.plot(r['delta_hat'], y, 'o', color=col, ms=7)
    ax.text(r['ci_hi'] + 0.02, y, r['verdict'], va='center', fontsize=9, color=col)

ax.set_yticks(list(y_pos.values()))
ax.set_yticklabels([labels[k] for k in PAIRS_TO_TEST])
ax.set_xlabel('Δν = ν_A − ν_B   (90% profile CI)')
ax.set_title('Equivalence test for tail-class pairs\n'
             'Green band = ES-calibrated equivalence margin')
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig('figures/equivalence_ci.png', dpi=150)
plt.close()
print("\nSaved figures/equivalence_ci.png")

print("\nALL DONE. Output: equivalence_test_output.txt | figures/equivalence_ci.png")
log.close()
