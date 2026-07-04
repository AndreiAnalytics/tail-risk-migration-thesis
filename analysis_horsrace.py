"""
Horse-race diagnostics: QQ/PIT, Hessian SEs, GAS-t+GPD EVT, VaR/ES backtests,
LR test BTC=NVDA (AI era).  Run standalone; results injected into notebook.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({'figure.dpi': 120, 'font.family': 'serif',
                     'axes.spines.top': False, 'axes.spines.right': False})
COLORS = {'BTC': '#F7931A', 'NVDA': '#76B900', 'AMD': '#ED1C24', 'QQQ': '#0066CC'}
ASSETS = ['BTC', 'NVDA', 'AMD', 'QQQ']
ERAS   = [('Crypto', '2018-01-01', '2021-12-31'),
          ('AI',     '2022-01-01', '2025-12-31')]

# ── Data ──────────────────────────────────────────────────────────────────────
raw = pd.read_csv(
    r'C:\Users\andre\Documents\Bachelor_Thesis\Data\Unified_Market_Data_BTC_2018_2025.csv')
raw['DateTime'] = pd.to_datetime(raw['DateTime'])
raw = raw.sort_values(['Symbol', 'DateTime']).reset_index(drop=True)
raw['Log_Return'] = raw.groupby('Symbol')['VWAP'].transform(
    lambda x: np.log(x / x.shift(1)))
df = raw.dropna(subset=['Log_Return']).copy()

def get_y(sym, era_start, era_end):
    mask = (df['Symbol'] == sym) & \
           (df['DateTime'] >= era_start) & (df['DateTime'] <= era_end)
    return df.loc[mask, 'Log_Return'].values * 100

# ══════════════════════════════════════════════════════════════════════════════
# §11  GAS-t PARAMETERS AND FILTERS
# ══════════════════════════════════════════════════════════════════════════════
# Known params: omega recovered via 1D profiling (see analysis notes)
GAS = {
    ('BTC',  'Crypto'): ( 0.005737, 0.9925, 0.1395, 2.1542),
    ('BTC',  'AI'):     (-0.001503, 0.9899, 0.1025, 2.2655),
    ('NVDA', 'Crypto'): (-0.003710, 0.9914, 0.0926, 2.3517),
    ('NVDA', 'AI'):     (-0.012082, 0.7210, 0.4394, 2.2973),
    ('AMD',  'Crypto'): ( 0.004267, 0.9878, 0.1088, 2.1900),
    ('AMD',  'AI'):     ( 0.272307, 0.5572, 0.5335, 2.1330),
    ('QQQ',  'Crypto'): (-0.014674, 0.9937, 0.0980, 2.6660),
    ('QQQ',  'AI'):     (-0.009638, 0.9956, 0.0705, 2.5720),
}
ERA_DATES = {'Crypto': ('2018-01-01', '2021-12-31'),
             'AI':     ('2022-01-01', '2025-12-31')}

def gas_t_negll(params, y):
    o, b, a, n = params
    if n <= 2.05 or abs(b) >= 0.9999 or a <= 0:
        return 1e10
    T = len(y); f = np.empty(T); s2 = np.empty(T)
    f[0]  = np.log(np.var(y)); s2[0] = np.exp(f[0])
    for t in range(1, T):
        u     = (n+1)*y[t-1]**2 / ((n-2)*s2[t-1] + y[t-1]**2) - 1
        f[t]  = o + b*f[t-1] + a*u
        s2[t] = np.clip(np.exp(f[t]), 1e-12, 1e6)
    ll = (gammaln((n+1)/2) - gammaln(n/2) - 0.5*np.log(np.pi*(n-2))
          - 0.5*f - 0.5*(n+1)*np.log(1 + y**2/((n-2)*s2)))
    return -np.sum(ll) if np.isfinite(ll.sum()) else 1e10

def gas_t_sigma(params, y):
    o, b, a, n = params
    T = len(y); f = np.empty(T); s2 = np.empty(T)
    f[0]  = np.log(np.var(y)); s2[0] = np.exp(f[0])
    for t in range(1, T):
        u     = (n+1)*y[t-1]**2 / ((n-2)*s2[t-1] + y[t-1]**2) - 1
        f[t]  = o + b*f[t-1] + a*u
        s2[t] = np.clip(np.exp(f[t]), 1e-12, 1e6)
    return np.sqrt(s2)

print("§11 — GAS-t filters")
sigma_paths = {}; z_resid = {}; ll_vals = {}
for sym in ASSETS:
    for era_name, era_s, era_e in ERAS:
        key = (sym, era_name)
        y   = get_y(sym, era_s, era_e)
        par = GAS[key]
        sig = gas_t_sigma(par, y)
        sigma_paths[key] = sig
        z_resid[key]     = y / sig
        ll_vals[key]     = -gas_t_negll(list(par), y)
        z = z_resid[key]
        print(f"  {sym:4s} {era_name:6s}  n={len(y):5d}  nu={par[3]:.4f}  "
              f"z-skew={pd.Series(z).skew():+.3f}  z-exkurt={pd.Series(z).kurt():.2f}")

# ══════════════════════════════════════════════════════════════════════════════
# §12  QQ PLOT OF FITTED GAS-t
# ══════════════════════════════════════════════════════════════════════════════
print("\n§12 — QQ plots and PIT diagnostics")

fig, axes = plt.subplots(4, 2, figsize=(12, 16))
fig.suptitle('GAS-$t$ fitted QQ: $z_t = y_t/\\hat\\sigma_t$ vs $t(\\hat\\nu)$ quantiles\n'
             '(good fit = points on diagonal; S-bend = mis-specified skew)',
             fontsize=11, fontweight='bold')

ks_results = {}
for i, sym in enumerate(ASSETS):
    for j, (era_name, *_) in enumerate(ERAS):
        ax  = axes[i][j]
        key = (sym, era_name)
        z   = z_resid[key]; nu = GAS[key][3]; n = len(z)
        probs = (np.arange(1, n+1) - 0.5) / n
        zs    = np.sort(z)
        theor = stats.t.ppf(probs, df=nu)
        # Clip for plot visibility (near-nu=2 tails blow up)
        clip  = np.quantile(np.abs(theor), 0.998)
        mask  = (np.abs(theor) < clip) & (np.abs(zs) < clip * 3)
        ax.scatter(theor[mask], zs[mask], s=0.4, alpha=0.35, color=COLORS[sym])
        lo = float(np.percentile(theor[mask], 0.5))
        hi = float(np.percentile(theor[mask], 99.5))
        ax.plot([lo, hi], [lo, hi], 'r-', linewidth=1.0)
        sk = float(pd.Series(z).skew()); ku = float(pd.Series(z).kurt())
        ks_stat, ks_p = stats.kstest(stats.t.cdf(z, df=nu), 'uniform')
        ks_results[key] = ks_p
        color_bg = '#fff5f5' if ks_p < 0.05 else 'white'
        ax.set_facecolor(color_bg)
        ax.text(0.05, 0.95,
                f'$\\hat\\nu={nu:.3f}$\nskew$_z$={sk:+.3f}\nexkurt$_z$={ku:.1f}\nKS p={ks_p:.3f}',
                transform=ax.transAxes, fontsize=7.5, va='top',
                bbox=dict(facecolor='white', alpha=0.85))
        ax.set_title(f'{sym} — {era_name} era', fontsize=9, color=COLORS[sym])
        ax.set_xlabel('$t(\\hat\\nu)$ quantile', fontsize=7)
        ax.set_ylabel('$z_t$ quantile', fontsize=7)

plt.tight_layout()
plt.savefig('figures/QQfit_GASt_all.png', bbox_inches='tight', dpi=150)
plt.close()
print("  Saved: figures/QQfit_GASt_all.png")

# PIT histograms
fig2, axes2 = plt.subplots(4, 2, figsize=(12, 14))
fig2.suptitle('PIT histograms — should be Uniform[0,1] if GAS-$t$ is correct\n'
              '(red = shading when KS test rejects uniformity at 5%)',
              fontsize=11, fontweight='bold')
for i, sym in enumerate(ASSETS):
    for j, (era_name, *_) in enumerate(ERAS):
        ax  = axes2[i][j]
        key = (sym, era_name)
        z   = z_resid[key]; nu = GAS[key][3]
        pit = stats.t.cdf(z, df=nu)
        ks_p = ks_results[key]
        ax.hist(pit, bins=30, density=True,
                color=COLORS[sym], alpha=0.7, edgecolor='white')
        ax.axhline(1.0, color='red', linewidth=1.2, linestyle='--')
        ax.set_xlim(0, 1); ax.set_ylim(0, 2.5)
        ax.set_title(f'{sym} {era_name}  KS p={ks_p:.3f}', fontsize=9,
                     color=COLORS[sym])
        ax.set_xlabel('PIT', fontsize=8)
        if ks_p < 0.05:
            ax.set_facecolor('#fff0f0')

plt.tight_layout()
plt.savefig('figures/PIT_GASt_all.png', bbox_inches='tight', dpi=150)
plt.close()
print("  Saved: figures/PIT_GASt_all.png")

# ══════════════════════════════════════════════════════════════════════════════
# §13  HESSIAN STANDARD ERRORS FOR ALL PARAMETERS (especially nu)
# ══════════════════════════════════════════════════════════════════════════════
print("\n§13 — Hessian SEs for nu")
print(f"{'Cell':16s}  {'nu':>7}  {'SE(nu)':>8}  {'95% Wald CI':>20}  note")
print("-" * 68)

hess_res = {}
for sym in ASSETS:
    for era_name, era_s, era_e in ERAS:
        key = (sym, era_name)
        y   = get_y(sym, era_s, era_e)
        par = np.array(GAS[key], dtype=float)
        try:
            from statsmodels.tools.numdiff import approx_hess
            H   = approx_hess(par, gas_t_negll, args=(y,))
            cov = np.linalg.inv(H)
            ses = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except Exception as exc:
            ses = np.full(4, np.nan)
        nu_h = par[3]; se_nu = ses[3]
        ci_lo = nu_h - 1.96 * se_nu; ci_hi = nu_h + 1.96 * se_nu
        hess_res[key] = dict(ses=ses, ci=(ci_lo, ci_hi))
        note = '(Wald unreliable near boundary)' if nu_h < 2.5 else ''
        print(f"{sym:4s} {era_name:6s}  {nu_h:7.4f}  {se_nu:8.4f}  "
              f"[{ci_lo:.4f}, {ci_hi:.4f}]  {note}")

# ══════════════════════════════════════════════════════════════════════════════
# §14  GAS-t + GPD TAIL  (EVT — different model family)
# ══════════════════════════════════════════════════════════════════════════════
print("\n§14 — GAS-t + GPD tail (EVT competitor, no refitting)")
print(f"{'Cell':16s}  {'GPD xi':>8}  {'GPD beta':>10}  {'t(nu) q1%':>12}  {'GPD q1%':>10}  diff")
print("-" * 70)

gpd_res = {}
for sym in ASSETS:
    for era_name, era_s, era_e in ERAS:
        key  = (sym, era_name)
        z    = z_resid[key]
        nu   = GAS[key][3]
        negz = -z   # left tail → right tail of -z
        TAIL = 0.10
        u    = np.quantile(negz, 1 - TAIL)
        exc  = negz[negz > u] - u

        # GPD MLE (fast: ~160 points)
        def gpd_nll(params):
            xi, bg = params
            if bg <= 0: return 1e10
            if abs(xi) < 1e-10:
                return -(-len(exc)*np.log(bg) - exc.sum()/bg)
            ug = 1 + xi*exc/bg
            if np.any(ug <= 0): return 1e10
            return np.log(bg) + (1/xi+1)*np.sum(np.log(ug))

        m = np.mean(exc); s2 = np.var(exc)
        xi0 = 0.5*(1 - m**2/s2); b0 = m*(1+xi0)
        r_gpd = minimize(gpd_nll, [xi0, max(b0, 0.01)], method='Nelder-Mead',
                         options={'maxiter': 5000, 'xatol': 1e-9, 'fatol': 1e-9})
        xi_h, bg_h = r_gpd.x
        Fu = 1 - len(exc)/len(z)

        # Compare 1% quantile: t(nu) vs GPD
        q_t   = -stats.t.ppf(0.01, df=nu)   # positive (left tail)
        p_exc = 0.01 / (1 - Fu)
        if abs(xi_h) < 1e-10:
            q_gpd = u + bg_h * np.log(p_exc)
        else:
            q_gpd = u + (bg_h / xi_h) * (p_exc**(-xi_h) - 1)

        gpd_res[key] = dict(xi=xi_h, bg=bg_h, u=u, Fu=Fu, q1_t=q_t, q1_gpd=q_gpd)
        diff = q_gpd - q_t
        tag  = 'GPD heavier' if diff > 0.05 else ('GPD lighter' if diff < -0.05 else 'similar')
        print(f"{sym:4s} {era_name:6s}  {xi_h:8.4f}  {bg_h:10.4f}  "
              f"{q_t:12.4f}  {q_gpd:10.4f}  {tag}")

# ══════════════════════════════════════════════════════════════════════════════
# §15  VAR / ES BACKTESTS
# ══════════════════════════════════════════════════════════════════════════════
def var_es_t(sigma, nu, p=0.05):
    q  = stats.t.ppf(p, df=nu)
    var = -sigma * q
    es  = sigma * (stats.t.pdf(q, df=nu) / p) * (nu + q**2) / (nu - 1)
    return var, es

def kupiec(viol, T, p):
    n1 = viol.sum(); n0 = T - n1; pi = n1/T
    if pi == 0 or pi == 1: return 0.0, 1.0, pi
    lr = -2*(n1*np.log(p)+n0*np.log(1-p)-n1*np.log(pi)-n0*np.log(1-pi))
    return float(lr), float(1 - stats.chi2.cdf(lr, 1)), float(pi)

def cc_test(viol):
    v   = viol.astype(int)
    n00 = ((v[:-1]==0)&(v[1:]==0)).sum(); n01 = ((v[:-1]==0)&(v[1:]==1)).sum()
    n10 = ((v[:-1]==1)&(v[1:]==0)).sum(); n11 = ((v[:-1]==1)&(v[1:]==1)).sum()
    T   = len(v); pi_u = (n01+n11)/T
    if pi_u == 0 or pi_u == 1: return 0.0, 1.0
    pi01 = n01/(n00+n01) if (n00+n01) > 0 else pi_u
    pi11 = n11/(n10+n11) if (n10+n11) > 0 else pi_u
    ll1  = (n00*np.log(1-pi01+1e-15)+n01*np.log(pi01+1e-15)+
            n10*np.log(1-pi11+1e-15)+n11*np.log(pi11+1e-15))
    ll0  = (n01+n11)*np.log(pi_u) + (T-n01-n11)*np.log(1-pi_u)
    lr   = -2*(ll0 - ll1)
    return float(lr), float(1 - stats.chi2.cdf(lr, 1))

def mf_test(y, var_a, es_a, n_boot=999, seed=42):
    rng = np.random.default_rng(seed)
    exc = y < -var_a
    if exc.sum() < 5: return np.nan, np.nan
    xi  = y[exc] / es_a[exc] + 1
    t0  = xi.mean() / (xi.std(ddof=1) / np.sqrt(exc.sum()))
    bt  = np.array([rng.choice(xi, exc.sum(), replace=True).mean() /
                    (rng.choice(xi, exc.sum(), replace=True).std(ddof=1)/np.sqrt(exc.sum()))
                    for _ in range(n_boot)])
    return float(t0), float((bt <= t0).mean())

print("\n§15 — VaR/ES backtests (GAS-t model)")
print(f"{'Asset':4s} {'Era':6s} {'Lv':3s}  {'Hit%':>6} {'Exp%':>5}  "
      f"{'Kup_p':>7}  {'CC_p':>7}  {'MF_t':>7}  {'MF_p':>6}  verdict")
print("-" * 80)

bt_rows = []
for sym in ASSETS:
    for era_name, era_s, era_e in ERAS:
        key = (sym, era_name)
        y   = get_y(sym, era_s, era_e)
        sig = sigma_paths[key]; nu = GAS[key][3]; T = len(y)
        for p_lev in [0.05, 0.01]:
            var, es = var_es_t(sig, nu, p_lev)
            viol    = y < -var
            lr_uc, p_uc, hit = kupiec(viol, T, p_lev)
            lr_cc, p_cc      = cc_test(viol)
            t_mf, p_mf       = (mf_test(y, var, es) if p_lev==0.05
                                 else (np.nan, np.nan))
            verdict = ('FAIL(Kup)' if p_uc < 0.05 else '') + \
                      (' FAIL(CC)' if p_cc < 0.05 else '') + \
                      (' FAIL(MF)' if (not np.isnan(p_mf) and p_mf < 0.05) else '')
            verdict = verdict.strip() if verdict.strip() else 'PASS'
            row = dict(Asset=sym, Era=era_name, Level=f'{int(p_lev*100)}%',
                       Hit=round(hit*100, 3), Exp=round(p_lev*100, 1),
                       Kup_p=round(p_uc, 4), CC_p=round(p_cc, 4),
                       MF_t=round(t_mf, 3) if not np.isnan(t_mf) else np.nan,
                       MF_p=round(p_mf, 4) if not np.isnan(p_mf) else np.nan,
                       verdict=verdict)
            bt_rows.append(row)
            print(f"{sym:4s} {era_name:6s} {int(p_lev*100):2d}%  "
                  f"{hit*100:6.3f} {p_lev*100:5.1f}  "
                  f"{p_uc:7.4f}  {p_cc:7.4f}  "
                  f"{t_mf:7.3f}  {p_mf:6.4f}  {verdict}"
                  if not np.isnan(t_mf) else
                  f"{sym:4s} {era_name:6s} {int(p_lev*100):2d}%  "
                  f"{hit*100:6.3f} {p_lev*100:5.1f}  "
                  f"{p_uc:7.4f}  {p_cc:7.4f}  {'---':>7}  {'---':>6}  {verdict}")

bt_df = pd.DataFrame(bt_rows)

# ══════════════════════════════════════════════════════════════════════════════
# §16  LIKELIHOOD RATIO TEST:  H0: nu_BTC = nu_NVDA  (AI era)
#       Also: H0: nu_BTC = nu_QQQ  (should reject — benchmark)
# ══════════════════════════════════════════════════════════════════════════════
print("\n§16 — LR test: H0: nu_BTC = nu_NVDA (AI era, 1 df)")

ai_s, ai_e = ERA_DATES['AI']
y_btc  = get_y('BTC',  ai_s, ai_e)
y_nvda = get_y('NVDA', ai_s, ai_e)
y_qqq  = get_y('QQQ',  ai_s, ai_e)

# Individual LLs at the known optima
ll_btc  = ll_vals[('BTC',  'AI')]
ll_nvda = ll_vals[('NVDA', 'AI')]
ll_qqq  = ll_vals[('QQQ',  'AI')]

def restricted_nll(params, yA, yB):
    o_a, b_a, a_a, o_b, b_b, a_b, nu = params
    if nu <= 2.05 or abs(b_a) >= 0.9999 or a_a <= 0 or abs(b_b) >= 0.9999 or a_b <= 0:
        return 1e10
    return gas_t_negll([o_a, b_a, a_a, nu], yA) + gas_t_negll([o_b, b_b, a_b, nu], yB)

def run_lr_test(sym_a, sym_b, ya, yb, ll_a, ll_b, label):
    pa = GAS[(sym_a, 'AI')]; pb = GAS[(sym_b, 'AI')]
    nu0 = (pa[3] + pb[3]) / 2
    init = [pa[0], pa[1], pa[2], pb[0], pb[1], pb[2], nu0]
    r = minimize(restricted_nll, init, args=(ya, yb), method='Nelder-Mead',
                 options={'maxiter': 40000, 'xatol': 1e-7, 'fatol': 1e-7})
    ll_rest = -(r.fun)
    ll_free = ll_a + ll_b
    lr = 2 * (ll_free - ll_rest)
    lr = max(lr, 0.0)   # numerical safety
    pval = 1 - stats.chi2.cdf(lr, df=1)
    nu_shared = r.x[6]
    print(f"  {label}")
    print(f"    LL(free)={ll_free:.2f}  LL(restricted,nu={nu_shared:.4f})={ll_rest:.2f}")
    print(f"    LR={lr:.4f}  chi2(1) p={pval:.4f}  "
          f"-> {'H0 NOT rejected -- same tail class' if pval>=0.05 else 'H0 REJECTED -- different tail classes'}")
    return dict(pair=label, LR=round(lr,4), p=round(pval,4),
                nu_shared=round(nu_shared,4), conclusion='same' if pval>=0.05 else 'different')

print("  Fitting restricted model (warm start from individual optima)...")
lr_bn = run_lr_test('BTC', 'NVDA', y_btc, y_nvda, ll_btc, ll_nvda, 'BTC vs NVDA (key test)')
print()
lr_bq = run_lr_test('BTC', 'QQQ',  y_btc, y_qqq,  ll_btc, ll_qqq,  'BTC vs QQQ  (benchmark, should reject)')

# ══════════════════════════════════════════════════════════════════════════════
# MASTER SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("MASTER SUMMARY TABLE")
print("=" * 90)
print(f"{'Asset':4s} {'Era':6s}  {'nu':>7}  {'SE(nu)':>8}  {'95% CI':>20}  "
      f"{'KS-PIT':>7}  {'Kup5%':>7}  {'CC5%':>7}  {'MF5%':>6}  {'GPD diff':>9}")
print("-" * 90)

for sym in ASSETS:
    for era_name, *_ in ERAS:
        key  = (sym, era_name)
        nu   = GAS[key][3]
        hr   = hess_res[key]
        se   = hr['ses'][3]; ci = hr['ci']
        ks_p = ks_results[key]
        bt5  = bt_df[(bt_df['Asset']==sym)&(bt_df['Era']==era_name)&(bt_df['Level']=='5%')]
        kp   = bt5['Kup_p'].iloc[0] if len(bt5) else np.nan
        cp   = bt5['CC_p'].iloc[0]  if len(bt5) else np.nan
        mp   = bt5['MF_p'].iloc[0]  if len(bt5) else np.nan
        gdiff = gpd_res[key]['q1_gpd'] - gpd_res[key]['q1_t']
        print(f"{sym:4s} {era_name:6s}  {nu:7.4f}  {se:8.4f}  [{ci[0]:.3f},{ci[1]:.3f}]  "
              f"{ks_p:7.4f}  {kp:7.4f}  {cp:7.4f}  {mp:6.4f}  {gdiff:+9.4f}")
print("=" * 90)
print(f"\nLR test BTC=NVDA (AI era): LR={lr_bn['LR']:.4f}  p={lr_bn['p']:.4f}  "
      f"→ {lr_bn['conclusion']} tail class")
print(f"LR test BTC=QQQ  (AI era): LR={lr_bq['LR']:.4f}  p={lr_bq['p']:.4f}  "
      f"→ {lr_bq['conclusion']} tail class (benchmark)")
print("\nAll figures saved to figures/")
