import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimation import WEBB, Runner, fit
ROOT = Path(__file__).resolve().parents[1]
DATA, RES, TAB = (ROOT / 'data', ROOT / 'output' / 'results', ROOT / 'output' / 'tables')
RES.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
B_PAIRS, B_WILD = (1000, 4999)

def build_variables(C):
    D = pd.DataFrame({'company': C.insurer, 'fy': C.fy, 'quarter': C.quarter, 'required_pct': C.required_rural_share})
    D['rural'], D['total'] = (C.rural_policies.astype(float), C.total_policies.astype(float))
    D['rural_q'] = 100 * D.rural / D.total
    D['cum_pct'] = 100 * C.rural_policies_before.astype(float) / C.total_policies_before.astype(float).where(C.total_policies_before.astype(float) > 0)
    D['pos'] = D.cum_pct - D.required_pct
    D['behind'] = np.where(D.pos.notna(), (D.pos < 0).astype(float), np.nan)
    D['shortfall'] = np.where(D.pos.notna(), np.clip(-D.pos, 0, None), np.nan)
    D['behind_q4'] = D.behind * (D.quarter == 4)
    D['behind_q23'] = D.behind * (D.quarter < 4)
    urb = D.total - D.rural
    ok = (D.rural > 0) & (urb > 0)
    for nm, r_, t_ in (('prem', C.rural_premium, C.total_premium), ('sa', C.rural_sum_assured, C.total_sum_assured)):
        good = ok & (r_ >= 0) & (t_ > r_)
        D[f'rural_{nm}_pp'] = np.where(good, r_ / D.rural, np.nan)
        D[f'urban_{nm}_pp'] = np.where(good, (t_ - r_) / urb, np.nan)
        ratio = D[f'rural_{nm}_pp'] / D[f'urban_{nm}_pp']
        ratio = ratio.where(~((ratio > 20) | (ratio < 0.002)))
        D[f'{nm}_ratio'] = ratio
        D[f'log_{nm}_ratio'] = np.log(ratio.where(ratio > 0))
        D[f'rural_{nm}_share'] = np.where(t_ > 0, 100 * r_ / t_, np.nan)
        D[f'rural_{nm}_total'], D[f'all_{nm}_total'] = (r_, t_)
    D['wedge_prem'] = D.rural_q - D.rural_prem_share
    D['wedge_sa'] = D.rural_q - D.rural_sa_share
    tot = C.policies_all_bands.astype(float)
    le10, sp, sp10 = (C.policies_upto_10k.astype(float), C.single_premium_policies.astype(float), C.single_premium_upto_10k.astype(float))
    D['sp_share'] = 100 * sp / tot
    D['le10k'] = 100 * le10 / tot
    D['sp_le10k_share'] = 100 * sp10 / tot
    D['rp_le10k_share'] = 100 * (le10 - sp10) / tot
    D['sp_of_le10k'] = 100 * sp10 / le10.where(le10 > 0)
    D['persist13'], D['persist13_premium'] = (C.persistency_13m, C.persistency_13m_premium)
    for d_ in (25, 37, 49, 61):
        D[f'persist{d_}'] = C[f'persistency_{d_}m']
    D['persist_rural_visible'] = np.where(C.persistency_13m.notna(), C.persistency_covers_rural.isin(['yes', 'not stated']).astype(float), np.nan)
    D['persist_lag0'] = np.where(C.persistency_13m.notna(), C.persistency_cohort.isin(['same quarter', 'not stated']).astype(float), np.nan)
    D['covid_sale_year'] = D.fy == 2020
    D['persist_primary'] = D.persist13.notna() & (D.persist_rural_visible == 1) & (D.persist_lag0 == 1) & ~D.covid_sale_year
    D['sh_agent'], D['sh_bank'] = (C.share_agents, C.share_banks)
    D['validated'] = C.annual_total_confirmed == 'yes'
    D['quota_in_force'] = D.fy <= 2024
    D['calq'] = D.fy.astype(str) + 'Q' + D.quarter.astype(str)
    D['qoy'] = D.quarter.astype(str)
    D['fyc'] = D.fy.astype(str)
    return D
Y0 = pd.read_csv(DATA / 'insurer_year.csv')
C0 = pd.read_csv(DATA / 'rural_quota_dataset.csv').merge(Y0[['insurer', 'fy', 'annual_total_confirmed']], on=['insurer', 'fy'], how='left')
D = build_variables(C0)
A = Y0.rename(columns={'insurer': 'company', 'required_rural_share': 'required_pct', 'rural_policies': 'rural', 'total_policies': 'total', 'micro_insurance_policies': 'micro_individual_policies', 'micro_insurance_premium': 'micro_individual_premium'})
A['status'] = np.where(A.annual_total_confirmed == 'yes', 'validated', 'review')
A['rural_share_pct'] = 100 * A.rural / A.total
A['anchor_source'] = A.confirmed_against.fillna('').replace({"insurer's channel form (L-38)": 'L38'})
_m = D[D.rural_prem_total.notna() & D.rural_sa_total.notna() & D.rural.notna()]
A = A.merge(_m.groupby(['company', 'fy']).agg(quarters=('quarter', 'nunique'), q_rural=('rural', 'sum'), q_total=('total', 'sum'), q_rural_premium=('rural_prem_total', 'sum'), q_total_premium=('all_prem_total', 'sum'), q_rural_sa=('rural_sa_total', 'sum'), q_total_sa=('all_sa_total', 'sum')).reset_index(), on=['company', 'fy'], how='left')
D.to_csv(RES / 'analysis_panel.csv', index=False)
A.to_csv(RES / 'analysis_insurer_year.csv', index=False)
S = D[D.quota_in_force & D.required_pct.notna()].copy()
NUM = {}

def num(name, value, fmt='{:.1f}'):
    assert name.isalpha(), name
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value

def pct(b):
    return 100 * (np.exp(b) - 1)

def star(p):
    return '' if not np.isfinite(p) else '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''

def cell(r, d=2, logpct=False):
    if r is None or 'coef' not in r or (not np.isfinite(r.get('coef', np.nan))):
        return ('', '')
    return (f'{r['coef']:.{d}f}{star(r['wild_p'])}', f'[{r['ci_lo']:.{d}f}, {r['ci_hi']:.{d}f}]')

def write_tex(name, body):
    (TAB / f'{name}.tex').write_text(body)
pos = S[S.behind.notna()]
grp = np.where(S.behind_q4 == 1, 'Behind, Jan--Mar', np.where((S.quarter == 4) & (S.behind == 0), 'On track, Jan--Mar', np.where(S.behind_q23 == 1, 'Behind, Jul--Dec', np.where(S.behind == 0, 'On track, Jul--Dec', 'Apr--Jun (no position)'))))
S['grp'] = grp
G = S[S.rural.notna()].groupby('grp').agg(n=('company', 'size'), insurers=('company', 'nunique'), rural_q=('rural_q', 'mean'), sp_share=('sp_share', 'mean'), sp_of_le10k=('sp_of_le10k', 'mean'), le10k=('le10k', 'mean'), prem_ratio=('prem_ratio', 'median'), sa_ratio=('sa_ratio', 'median'), rural_prem_pp=('rural_prem_pp', 'median'), rural_sa_pp=('rural_sa_pp', 'median'), persist13=('persist13', 'mean'))
order = ['Apr--Jun (no position)', 'On track, Jul--Dec', 'Behind, Jul--Dec', 'On track, Jan--Mar', 'Behind, Jan--Mar']
G = G.loc[[o for o in order if o in G.index]]
G.to_csv(RES / 'means_by_position.csv')
rows = [('Insurer-quarters', 'n', '{:.0f}'), ('Insurers', 'insurers', '{:.0f}'), ('Rural share of new policies (\\%)', 'rural_q', '{:.1f}'), ('Single-premium share (\\%)', 'sp_share', '{:.1f}'), ('Share of policies up to Rs 10,000 (\\%)', 'le10k', '{:.1f}'), ('Single-premium share among those (\\%)', 'sp_of_le10k', '{:.1f}'), ('Rural premium per policy, median (Rs)', 'rural_prem_pp', '{:,.0f}'), ('Rural sum assured per policy, median (Rs)', 'rural_sa_pp', '{:,.0f}'), ('Rural / urban premium per policy, median', 'prem_ratio', '{:.2f}'), ('Rural / urban sum assured per policy, median', 'sa_ratio', '{:.2f}'), ('13th-month persistency (\\%)', 'persist13', '{:.1f}')]
tex = '\\begin{tabular}{l' + 'c' * len(G) + '}\n\\toprule\n & ' + ' & '.join(G.index) + ' \\\\\n\\midrule\n'
for lab, c, f in rows:
    tex += lab + ' & ' + ' & '.join((f.format(v) if np.isfinite(v) else '--' for v in G[c])) + ' \\\\\n'
write_tex('tab_means_by_position', tex + '\\bottomrule\n\\end{tabular}\n')
VARS = [('rural_q', 'Rural share of new policies (\\%)'), ('required_pct', 'Required rural share (\\%)'), ('pos', 'Position before the quarter (pp)'), ('behind', 'Behind before the quarter (0/1)'), ('sp_share', 'Single-premium share (\\%)'), ('le10k', 'Policies up to Rs 10,000 (\\%)'), ('sp_of_le10k', 'Single-premium share among those (\\%)'), ('prem_ratio', 'Rural / urban premium per policy'), ('sa_ratio', 'Rural / urban sum assured per policy'), ('wedge_prem', 'Rural share of policies minus of premium (pp)'), ('persist13', '13th-month persistency (\\%)'), ('sh_agent', 'Individual-agent share (\\%)'), ('sh_bank', 'Bank share (\\%)')]
ss = []
tex = '\\begin{tabular}{lrrrrrrr}\n\\toprule\n & N & Insurers & Mean & SD & P10 & Median & P90 \\\\\n\\midrule\n'
for v, lab in VARS:
    x = S[v].dropna()
    r = dict(variable=v, n=len(x), insurers=S[S[v].notna()].company.nunique(), mean=x.mean(), sd=x.std(), p10=x.quantile(0.1), p50=x.median(), p90=x.quantile(0.9))
    ss.append(r)
    tex += f'{lab} & {r['n']} & {r['insurers']} & {r['mean']:.2f} & {r['sd']:.2f} & {r['p10']:.2f} & {r['p50']:.2f} & {r['p90']:.2f} \\\\\n'
write_tex('tab_summary', tex + '\\bottomrule\n\\end{tabular}\n')
pd.DataFrame(ss).to_csv(RES / 'summary_statistics.csv', index=False)
num('nInsurers', S[S.rural.notna()].company.nunique(), '{:.0f}')
num('nInsurerQuarters', S.rural.notna().sum(), '{:.0f}')
num('nWithPosition', pos.shape[0], '{:.0f}')
num('nBehind', (pos.behind == 1).sum(), '{:.0f}')
num('nBehindQfour', (pos.behind_q4 == 1).sum(), '{:.0f}')
num('nBehindQfourInsurers', pos[pos.behind_q4 == 1].company.nunique(), '{:.0f}')
num('fyFirst', S[S.rural.notna()].fy.min(), '{:.0f}')
gb, gn = (G.loc['Behind, Jan--Mar'], G.loc['On track, Jan--Mar'])
num('rawSpBehind', gb.sp_share)
num('rawSpOnTrack', gn.sp_share)
num('rawSpTenBehind', gb.sp_of_le10k)
num('rawSpTenOnTrack', gn.sp_of_le10k)
num('rawPremRatioBehind', gb.prem_ratio, '{:.2f}')
num('rawPremRatioOnTrack', gn.prem_ratio, '{:.2f}')
num('rawSaRatioBehind', gb.sa_ratio, '{:.2f}')
num('rawSaRatioOnTrack', gn.sa_ratio, '{:.2f}')
num('rawRuralBehind', gb.rural_q)
num('rawRuralOnTrack', gn.rural_q)
P = S[(S.quarter >= 2) & S.cum_pct.notna() & S.rural_q.notna()].rename(columns={'quarter': 'k'}).copy()
P['x'] = P.cum_pct - P.required_pct
P['y'] = P.rural_q - P.cum_pct
P = P[np.isfinite(P.x) & np.isfinite(P.y)].reset_index(drop=True)
rng = np.random.default_rng(20261117)

def c_design(d, c=0.0):
    X = pd.DataFrame(index=d.index)
    for k in (2, 3, 4):
        ik = (d.k == k).astype(float)
        X[f'a{k}'] = ik
        X[f'L{k}'] = np.minimum(d.x - c, 0) * ik
        X[f'R{k}'] = np.maximum(d.x - c, 0) * ik
    fe = pd.get_dummies(d[['company', 'fyc']].astype(str), drop_first=True).astype(float)
    return pd.concat([X, fe.set_index(d.index)], axis=1)

def c_est(d, c=0.0):
    X = c_design(d, c)
    b = pd.Series(np.linalg.lstsq(X.values, d.y.values, rcond=None)[0], index=X.columns)
    o = {f'L{k}': b[f'L{k}'] for k in (2, 3, 4)} | {f'R{k}': b[f'R{k}'] for k in (2, 3, 4)}
    o |= {f'kink{k}': b[f'L{k}'] - b[f'R{k}'] for k in (2, 3, 4)}
    o['d43'] = o['kink4'] - o['kink3']
    o['L4mL3'] = o['L4'] - o['L3']
    o['L4mL2'] = o['L4'] - o['L2']
    return o

def c_pairs(d):
    ids = d.company.unique()
    g = {i: d[d.company == i] for i in ids}
    out = []
    for _ in range(B_PAIRS):
        s = pd.concat([g[i].assign(company=f'{i}#{j}') for j, i in enumerate(rng.choice(ids, len(ids)))]).reset_index(drop=True)
        try:
            out.append(c_est(s))
        except Exception:
            pass
    return pd.DataFrame(out)

def c_wild(d, plus, minus):
    X = c_design(d)
    y = d.y.values
    cols = list(X.columns)
    r = np.zeros(len(cols))
    for c in plus:
        r[cols.index(c)] += 1
    for c in minus:
        r[cols.index(c)] -= 1
    XtXi = np.linalg.pinv(X.values.T @ X.values)
    b = XtXi @ X.values.T @ y
    stat = r @ b
    b0 = b - XtXi @ r * (r @ b) / (r @ XtXi @ r)
    f0 = X.values @ b0
    e0 = y - f0
    cl = pd.factorize(d.company)[0]
    Gc = cl.max() + 1
    Am = r @ XtXi @ X.values.T
    st = np.array([Am @ (f0 + e0 * rng.choice(WEBB, Gc)[cl]) for _ in range(B_WILD)])
    return float((np.abs(st) >= abs(stat)).mean())
cres = []
for nm, d in (('validated', P[P.validated]), ('all', P)):
    d = d.reset_index(drop=True)
    e = c_est(d)
    bs = c_pairs(d)
    r = dict(sample=nm, n=len(d), insurer_years=d[['company', 'fy']].drop_duplicates().shape[0], insurers=d.company.nunique(), **{f'behind_k{k}': int(((d.x < 0) & (d.k == k)).sum()) for k in (2, 3, 4)}, **e)
    for c in bs.columns:
        r[c + '_lo'], r[c + '_hi'] = (bs[c].quantile(0.025), bs[c].quantile(0.975))
    r['p_d43'] = c_wild(d, ['L4', 'R3'], ['R4', 'L3'])
    r['p_L4mL3'] = c_wild(d, ['L4'], ['L3'])
    r['p_L4'] = c_wild(d, ['L4'], [])
    plc = [c_est(d, c)['kink4'] for c in np.arange(-6, 7, 1.0) if c != 0]
    r['placebo_min'], r['placebo_max'] = (min(plc), max(plc))
    r['placebo_rank_p'] = (np.sum(np.array(plc) <= e['kink4']) + 1) / (len(plc) + 1)
    lo = sorted(((c_est(d[d.company != c].reset_index(drop=True))['L4'], c) for c in d.company.unique()))
    r['L4_loo_min'], r['L4_loo_min_drop'], r['L4_loo_max'], r['L4_loo_max_drop'] = (lo[0][0], lo[0][1], lo[-1][0], lo[-1][1])
    cres.append(r)
C = pd.DataFrame(cres)
C.to_csv(RES / 'catchup.csv', index=False)
P.to_csv(RES / 'catchup_panel.csv', index=False)
tex = '\\begin{tabular}{lcc}\n\\toprule\n & Validated insurer-years & All insurer-years \\\\\n\\midrule\n'
lab = {2: 'Jul--Sep', 3: 'Oct--Dec', 4: 'Jan--Mar'}
tex += '\\multicolumn{3}{l}{\\emph{Response per point below the requirement}} \\\\\n'
for k in (2, 3, 4):
    tex += f'\\quad {lab[k]} & ' + ' & '.join((f'{r[f'L{k}']:.2f}' for _, r in C.iterrows())) + ' \\\\\n'
    tex += ' & ' + ' & '.join((f'[{r[f'L{k}_lo']:.2f}, {r[f'L{k}_hi']:.2f}]' for _, r in C.iterrows())) + ' \\\\\n'
tex += '\\multicolumn{3}{l}{\\emph{Response per point above the requirement}} \\\\\n'
for k in (2, 3, 4):
    tex += f'\\quad {lab[k]} & ' + ' & '.join((f'{r[f'R{k}']:.2f}' for _, r in C.iterrows())) + ' \\\\\n'
    tex += ' & ' + ' & '.join((f'[{r[f'R{k}_lo']:.2f}, {r[f'R{k}_hi']:.2f}]' for _, r in C.iterrows())) + ' \\\\\n'
tex += '\\midrule\nJan--Mar minus Oct--Dec, below & ' + ' & '.join((f'{r.L4mL3:.2f}' for _, r in C.iterrows())) + ' \\\\\n'
tex += ' & ' + ' & '.join((f'[{r.L4mL3_lo:.2f}, {r.L4mL3_hi:.2f}]' for _, r in C.iterrows())) + ' \\\\\n'
tex += '\\quad wild bootstrap $p$ & ' + ' & '.join((f'{r.p_L4mL3:.3f}' for _, r in C.iterrows())) + ' \\\\\n'
tex += 'Kink, Jan--Mar minus Oct--Dec & ' + ' & '.join((f'{r.d43:.2f}' for _, r in C.iterrows())) + ' \\\\\n'
tex += ' & ' + ' & '.join((f'[{r.d43_lo:.2f}, {r.d43_hi:.2f}]' for _, r in C.iterrows())) + ' \\\\\n'
tex += '\\quad wild bootstrap $p$ & ' + ' & '.join((f'{r.p_d43:.3f}' for _, r in C.iterrows())) + ' \\\\\n\\midrule\n'
tex += 'Insurer-quarters & ' + ' & '.join((f'{r.n}' for _, r in C.iterrows())) + ' \\\\\n'
tex += 'Insurer-years & ' + ' & '.join((f'{r.insurer_years}' for _, r in C.iterrows())) + ' \\\\\n'
tex += 'Insurers & ' + ' & '.join((f'{r.insurers}' for _, r in C.iterrows())) + ' \\\\\n\\bottomrule\n\\end{tabular}\n'
write_tex('tab_catchup', tex)
c0 = C.iloc[0]
for k, nm in ((2, 'Two'), (3, 'Three'), (4, 'Four')):
    num(f'catchL{nm}', c0[f'L{k}'], '{:.2f}')
    num(f'catchL{nm}Lo', c0[f'L{k}_lo'], '{:.2f}')
    num(f'catchL{nm}Hi', c0[f'L{k}_hi'], '{:.2f}')
num('catchDiff', c0.L4mL3, '{:.2f}')
num('catchDiffP', c0.p_L4mL3, '{:.3f}')
num('catchKinkDiff', c0.d43, '{:.2f}')
num('catchKinkP', c0.p_d43, '{:.3f}')
num('catchN', c0.n, '{:.0f}')
num('catchIY', c0.insurer_years, '{:.0f}')
num('catchG', c0.insurers, '{:.0f}')
num('catchLooMin', c0.L4_loo_min, '{:.2f}')
num('catchLooMax', c0.L4_loo_max, '{:.2f}')
R = Runner(seed=20261117, B_pairs=B_PAIRS, B_wild=B_WILD)
COMP = [('sp_share', 'Single-premium share'), ('le10k', 'Policies up to Rs 10,000'), ('sp_le10k_share', '\\quad of which single premium'), ('rp_le10k_share', '\\quad of which regular premium'), ('sp_of_le10k', 'Single-premium share among policies up to Rs 10,000')]
DEPTH = [('log_prem_ratio', 'Log rural / urban premium per policy'), ('log_sa_ratio', 'Log rural / urban sum assured per policy'), ('wedge_prem', 'Rural share of policies minus rural share of premium'), ('wedge_sa', 'Rural share of policies minus rural share of sum assured')]
main = {}
for fe in ('qoy', 'calq'):
    for y, yl in COMP + DEPTH:
        main[y, fe, 'q4'] = R.run(f'{y} ~ behind x Jan-Mar [{fe}]', S, y, ['behind_q4', 'behind_q23'], 0, fe, block='main', spec='behind_q4', sample='all')
        main[y, fe, 'q23'] = R.run(f'{y} ~ behind x Jul-Dec [{fe}]', S, y, ['behind_q23', 'behind_q4'], 0, fe, loo=False, block='main', spec='behind_q23', sample='all')
rob = {}
KEY = ['sp_share', 'sp_le10k_share', 'log_prem_ratio', 'log_sa_ratio']
for y in KEY:
    for fe in ('qoy', 'calq'):
        rob[y, fe, 'validated'] = R.run(f'{y} validated [{fe}]', S[S.validated], y, ['behind_q4', 'behind_q23'], 0, fe, loo=False, block='robust', spec='behind_q4', sample='validated')
    rob[y, 'qoy', 'shortfall'] = R.run(f'{y} ~ shortfall x Jan-Mar', S.assign(sq4=S.shortfall * (S.quarter == 4), sq23=S.shortfall * (S.quarter < 4)), y, ['sq4', 'sq23'], 0, 'qoy', loo=False, block='robust', spec='shortfall_q4', sample='all')
    rob[y, 'qoy', 'rural_q'] = R.run(f'{y} ~ rural share of quarter', S, y, ['rural_q'], 0, 'qoy', loo=False, block='robust', spec='rural_q', sample='all')
    rob[y, 'qoy', 'noLIC'] = R.run(f'{y} without LIC', S[S.company != 'LIC'], y, ['behind_q4', 'behind_q23'], 0, 'qoy', loo=False, block='robust', spec='behind_q4', sample='without LIC')

def two_fe_table(name, outs, d=2):
    tex = '\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{2}{c}{Quarter-of-year effects} & \\multicolumn{2}{c}{Calendar-quarter effects} & & \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n & Behind $\\times$ & Behind $\\times$ & Behind $\\times$ & Behind $\\times$ & & \\\\\n & Jan--Mar & Jul--Dec & Jan--Mar & Jul--Dec & $N$ & Insurers \\\\\n\\midrule\n'
    for y, yl in outs:
        a, b_, c, e = (main[y, 'qoy', 'q4'], main[y, 'qoy', 'q23'], main[y, 'calq', 'q4'], main[y, 'calq', 'q23'])
        cs = [cell(z, d) for z in (a, b_, c, e)]
        tex += f'{yl} & ' + ' & '.join((z[0] for z in cs)) + f' & {a['n']} & {a['insurers']} \\\\\n'
        tex += ' & ' + ' & '.join((z[1] for z in cs)) + ' & & \\\\\n'
    write_tex(name, tex + '\\bottomrule\n\\end{tabular}\n')
two_fe_table('tab_composition', COMP, 1)
two_fe_table('tab_depth', DEPTH, 2)
for y, nm in (('sp_share', 'sp'), ('sp_le10k_share', 'spTen'), ('rp_le10k_share', 'rpTen'), ('sp_of_le10k', 'spOfTen'), ('le10k', 'leTen'), ('wedge_prem', 'wedgePrem'), ('wedge_sa', 'wedgeSa')):
    for fe, f in (('qoy', 'A'), ('calq', 'B')):
        r = main[y, fe, 'q4']
        num(f'{nm}{f}', r['coef'])
        num(f'{nm}{f}Lo', r['ci_lo'])
        num(f'{nm}{f}Hi', r['ci_hi'])
        num(f'{nm}{f}P', r['wild_p'], '{:.3f}')
    r = main[y, 'qoy', 'q4']
    num(f'{nm}N', r['n'], '{:.0f}')
    num(f'{nm}G', r['insurers'], '{:.0f}')
    num(f'{nm}LooMin', r['loo_min'])
    num(f'{nm}LooMax', r['loo_max'])
    r = main[y, 'qoy', 'q23']
    num(f'{nm}Early', r['coef'])
    num(f'{nm}EarlyP', r['wild_p'], '{:.3f}')
for y, nm in (('log_prem_ratio', 'prem'), ('log_sa_ratio', 'sa')):
    for fe, f in (('qoy', 'A'), ('calq', 'B')):
        r = main[y, fe, 'q4']
        num(f'{nm}{f}', r['coef'], '{:.2f}')
        num(f'{nm}{f}Lo', r['ci_lo'], '{:.2f}')
        num(f'{nm}{f}Hi', r['ci_hi'], '{:.2f}')
        num(f'{nm}{f}P', r['wild_p'], '{:.3f}')
        num(f'{nm}{f}Pct', -pct(r['coef']), '{:.0f}')
    r = main[y, 'qoy', 'q4']
    num(f'{nm}N', r['n'], '{:.0f}')
    num(f'{nm}G', r['insurers'], '{:.0f}')
    num(f'{nm}LooMin', r['loo_min'], '{:.2f}')
    num(f'{nm}LooMax', r['loo_max'], '{:.2f}')
    num(f'{nm}LooMinPct', -pct(r['loo_max']), '{:.0f}')
    num(f'{nm}LooMaxPct', -pct(r['loo_min']), '{:.0f}')
Pp = S[S.persist13.notna() & S.rural.notna()].copy()
prev = S[['company', 'fy', 'quarter', 'persist13']].assign(fy=lambda z: z.fy + 1).rename(columns={'persist13': 'persist13_prev_cohort'})
Pp = Pp.merge(prev, on=['company', 'fy', 'quarter'], how='left')
prim = Pp[Pp.persist_primary]
allin = Pp[~Pp.covid_sale_year]
XQ = ['behind_q4', 'behind_q23']
pers = [('Primary sample', prim, 'persist13'), ('All series (adds rural-excluding and shifted cohorts)', allin, 'persist13'), ('Primary, validated insurer-years', prim[prim.validated], 'persist13'), ('Primary, COVID sale year included', Pp[(Pp.persist_rural_visible == 1) & (Pp.persist_lag0 == 1)], 'persist13'), ('Premium-weighted persistency', prim, 'persist13_premium'), ('Placebo: cohort sold one year earlier', prim, 'persist13_prev_cohort')]
pr = {}
for lab_, smp, y in pers:
    for fe in ('qoy', 'calq'):
        pr[lab_, fe] = R.run(f'{y} | {lab_} [{fe}]', smp, y, XQ, 0, fe, loo=lab_ == 'Primary sample', block='persistency', spec='behind_q4', sample=lab_)
dur = {}
for d_ in (13, 25, 37, 49, 61):
    for nm, smp in (('primary', prim), ('all', allin)):
        dur[d_, nm] = R.run(f'persist{d_} [{nm}]', smp, f'persist{d_}', XQ, 0, 'qoy', loo=False, min_n=30, block='durations', spec='behind_q4', sample=nm)
tex = '\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{Quarter-of-year effects} & \\multicolumn{2}{c}{Calendar-quarter effects} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n & Behind $\\times$ Jan--Mar & $N$ / insurers & Behind $\\times$ Jan--Mar & $N$ / insurers \\\\\n\\midrule\n'
for lab_, smp, y in pers:
    a, b_ = (pr[lab_, 'qoy'], pr[lab_, 'calq'])
    ca, cb_ = (cell(a, 1), cell(b_, 1))
    tex += f'{lab_} & {ca[0]} & {a['n']} / {a['insurers']} & {cb_[0]} & {b_['n']} / {b_['insurers']} \\\\\n & {ca[1]} & & {cb_[1]} & \\\\\n'
tex += '\\midrule\n\\multicolumn{5}{l}{\\emph{Same cohort at later durations, primary sample}} \\\\\n'
for d_ in (25, 37, 49, 61):
    a = dur[d_, 'primary']
    ca = cell(a, 1)
    tex += f'\\quad {d_}{('st' if d_ == 61 else 'th')} month & {ca[0]} & {a['n']} / {a['insurers']} & & \\\\\n & {ca[1]} & & & \\\\\n'
write_tex('tab_persistency', tex + '\\bottomrule\n\\end{tabular}\n')
r = pr['Primary sample', 'qoy']
num('persA', r['coef'])
num('persALo', r['ci_lo'])
num('persAHi', r['ci_hi'])
num('persAP', r['wild_p'], '{:.3f}')
num('persN', r['n'], '{:.0f}')
num('persG', r['insurers'], '{:.0f}')
num('persTreated', r['treated_obs'], '{:.0f}')
num('persLooMin', r['loo_min'])
num('persLooMax', r['loo_max'])
num('persTreatedInsurers', prim[prim.behind_q4 == 1].dropna(subset=['persist13']).company.nunique(), '{:.0f}')
r = pr['Primary sample', 'calq']
num('persB', r['coef'])
num('persBP', r['wild_p'], '{:.3f}')
r = pr['All series (adds rural-excluding and shifted cohorts)', 'qoy']
num('persAllA', r['coef'])
num('persAllAP', r['wild_p'], '{:.3f}')
r = pr['All series (adds rural-excluding and shifted cohorts)', 'calq']
num('persAllB', r['coef'])
num('persAllBP', r['wild_p'], '{:.3f}')
r = pr['Premium-weighted persistency', 'qoy']
num('persPrem', r['coef'])
num('persPremP', r['wild_p'], '{:.3f}')
r = pr['Placebo: cohort sold one year earlier', 'qoy']
if 'coef' in r:
    num('persPrev', r['coef'])
    num('persPrevP', r['wild_p'], '{:.3f}')
num('persMean', prim.persist13.mean())
S6 = S[S.fy.between(2011, 2024)].copy()
S6['persist13_primary'] = S6.persist13.where(~S6.covid_sale_year & (S6.persist_rural_visible == 1))
var = S6.groupby('company').required_pct.nunique()
ramp = sorted(var[var > 1].index)
STEP = [('rural_q', 'Rural share of new policies (pp)'), ('sp_share', 'Single-premium share (pp)'), ('sp_of_le10k', 'Single-premium share among policies up to Rs 10,000 (pp)'), ('le10k', 'Policies up to Rs 10,000 (pp)'), ('log_prem_ratio', 'Log rural / urban premium per policy'), ('log_sa_ratio', 'Log rural / urban sum assured per policy'), ('rural_prem_share', 'Rural share of premium (pp)'), ('persist13_primary', '13th-month persistency (pp)')]
st = {}
for y, yl in STEP:
    st[y, 'calq'] = R.run(f'{y} ~ required [calq]', S6, y, ['required_pct'], 0, 'calq', block='steps', spec='required', sample='all')
    st[y, 'fyc'] = R.run(f'{y} ~ required [year]', S6, y, ['required_pct'], 0, 'fyc', loo=False, block='steps', spec='required', sample='all')
    st[y, 'noLIC'] = R.run(f'{y} ~ required, without LIC', S6[S6.company != 'LIC'], y, ['required_pct'], 0, 'calq', loo=False, block='steps', spec='required', sample='without LIC')
tex = '\\begin{tabular}{lccccc}\n\\toprule\n & Calendar-quarter & Year & Without & & \\\\\n & effects & effects & LIC & $N$ & Insurers \\\\\n\\midrule\n'
for y, yl in STEP:
    cs = [cell(st[y, k], 2) for k in ('calq', 'fyc', 'noLIC')]
    tex += f'{yl} & ' + ' & '.join((z[0] for z in cs)) + f' & {st[y, 'calq']['n']} & {st[y, 'calq']['insurers']} \\\\\n & ' + ' & '.join((z[1] for z in cs)) + ' & & \\\\\n'
write_tex('tab_steps', tex + '\\bottomrule\n\\end{tabular}\n')
for y, nm in (('rural_q', 'stepRural'), ('sp_share', 'stepSp'), ('log_prem_ratio', 'stepPrem'), ('log_sa_ratio', 'stepSa'), ('persist13_primary', 'stepPers'), ('le10k', 'stepTen')):
    r = st[y, 'calq']
    num(nm, r['coef'], '{:.2f}')
    num(nm + 'Lo', r['ci_lo'], '{:.2f}')
    num(nm + 'Hi', r['ci_hi'], '{:.2f}')
    num(nm + 'P', r['wild_p'], '{:.3f}')
    num(nm + 'LooMin', r['loo_min'], '{:.2f}')
    num(nm + 'LooMax', r['loo_max'], '{:.2f}')
num('stepPremPct', -pct(st['log_prem_ratio', 'calq']['coef']), '{:.0f}')
num('stepSaPct', -pct(st['log_sa_ratio', 'calq']['coef']), '{:.0f}')
num('stepN', len(S6), '{:.0f}')
num('stepBelowTwenty', (S6.required_pct < 20).sum(), '{:.0f}')
num('stepRampInsurers', len(ramp), '{:.0f}')
steps_desc = pd.DataFrame([dict(company=c, required_min=S6[S6.company == c].required_pct.min(), required_max=S6[S6.company == c].required_pct.max(), fys=S6[S6.company == c].fy.nunique()) for c in ramp])
steps_desc.to_csv(RES / 'requirement_ramp_insurers.csv', index=False)
M = A[(A.status == 'validated') & A.fy.between(2016, 2024) & A.required_pct.notna()].copy()
M['micro'] = M.micro_individual_policies.fillna(0)
M['micro_reported'] = M.micro_individual_policies.notna()
M['micro_pct_of_rural'] = 100 * M.micro / M.rural.where(M.rural > 0)
M['without_micro_pct'] = 100 * (M.rural - M.micro).clip(lower=0) / M.total
M['meets'] = M.rural_share_pct >= M.required_pct
M['meets_without_micro'] = M.without_micro_pct >= M.required_pct
M['premium_per_micro_policy'] = M.micro_individual_premium / M.micro.where(M.micro > 0)
M['identical_counts'] = (M.micro == M.rural) & (M.rural > 0)
M.to_csv(RES / 'micro_dependence.csv', index=False)
dep = M[M.meets & ~M.meets_without_micro].sort_values(['company', 'fy'])
tex = '\\begin{tabular}{llrrrrr}\n\\toprule\n & & Required & Rural share & Rural share & Micro policies & Premium per \\\\\nInsurer & FY & share (\\%) & reported (\\%) & without micro (\\%) & (thousand) & micro policy (Rs) \\\\\n\\midrule\n'
for _, r in dep.iterrows():
    tex += f'{r.company} & {int(r.fy)} & {r.required_pct:.0f} & {r.rural_share_pct:.1f} & {r.without_micro_pct:.1f} & {r.micro / 1000.0:,.1f} & {r.premium_per_micro_policy:,.0f} \\\\\n'
write_tex('tab_micro', tex + '\\bottomrule\n\\end{tabular}\n')
num('microIY', len(M), '{:.0f}')
num('microInsurers', M.company.nunique(), '{:.0f}')
num('microDep', len(dep), '{:.0f}')
num('microDepInsurers', dep.company.nunique(), '{:.0f}')
num('microMeets', M.meets.sum(), '{:.0f}')
num('microMedianPrem', dep.premium_per_micro_policy.median(), '{:.0f}')
num('microIdentical', M.identical_counts.sum(), '{:.0f}')
Y = A[(A.status == 'validated') & (A.fy <= 2024) & (A.quarters == 4)].copy()
Y['policy_share'] = 100 * Y.q_rural / Y.q_total
Y['premium_share'] = 100 * Y.q_rural_premium / Y.q_total_premium.where(Y.q_total_premium > 0)
Y['sa_share'] = 100 * Y.q_rural_sa / Y.q_total_sa.where(Y.q_total_sa > 0)
Y = Y[Y.premium_share.between(0, 100) & ((Y.policy_share - Y.rural_share_pct).abs() <= 0.5)]
Y.to_csv(RES / 'counted_vs_covered.csv', index=False)
num('cvcIY', len(Y), '{:.0f}')
num('cvcInsurers', Y.company.nunique(), '{:.0f}')
num('cvcPolicies', 100 * Y.q_rural.sum() / Y.q_total.sum())
num('cvcPremium', 100 * Y.q_rural_premium.sum() / Y.q_total_premium.sum())
num('cvcSa', 100 * Y.q_rural_sa.sum() / Y.q_total_sa.sum())
num('cvcMedPolicies', Y.policy_share.median())
num('cvcMedPremium', Y.premium_share.median())
num('cvcMedSa', Y.sa_share.median())
v = A[(A.status == 'validated') & A.fy.between(2019, 2024) & A.required_pct.notna()].copy()
v['dist'] = v.rural_share_pct - v.required_pct
yb = D[D.fy.between(2019, 2024) & (D.quarter == 4)].groupby('company').behind.apply(lambda z: int((z == 1).sum())).rename('years_behind_after_dec')
g = v.groupby('company').agg(n_years=('fy', 'size'), median_dist=('dist', 'median')).join(yb).fillna({'years_behind_after_dec': 0})
g = g[g.n_years >= 3]
g['constrained'] = ((g.median_dist <= 3) | (g.years_behind_after_dec >= 2)).astype(int)
g.to_csv(RES / 'change2024_groups.csv')
E = D[D.fy.between(2019, 2026)].merge(g[['constrained']].reset_index(), on='company', how='inner')
E['post'] = (E.fy >= 2025).astype(float)
E['post_c'] = E.post * E.constrained
O9 = [('rural_q', 'Rural share of new policies (pp)'), ('le10k', 'Policies up to Rs 10,000 (pp)'), ('sp_share', 'Single-premium share (pp)'), ('sp_of_le10k', 'Single-premium share among policies up to Rs 10,000 (pp)'), ('log_prem_ratio', 'Log rural / urban premium per policy'), ('log_sa_ratio', 'Log rural / urban sum assured per policy')]
raw = E.groupby(['constrained', 'post'])[[o[0] for o in O9]].mean()
raw.to_csv(RES / 'change2024_means.csv')
tex = '\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{2}{c}{Constrained} & \\multicolumn{2}{c}{Unconstrained} & Difference in & \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n & Before & After & Before & After & differences & $N$ / insurers \\\\\n\\midrule\n'
for y, yl in O9:
    r = R.run(f'{y} ~ post x constrained', E, y, ['post_c'], 0, 'calq', min_n=30, min_g=5, block='change2024', spec='post_c', sample='FY2019-26')
    c_ = cell(r, 2)
    tex += f'{yl} & {raw.loc[(1, 0.0), y]:.2f} & {raw.loc[(1, 1.0), y]:.2f} & {raw.loc[(0, 0.0), y]:.2f} & {raw.loc[(0, 1.0), y]:.2f} & {c_[0]} & {r['n']} / {r['insurers']} \\\\\n & & & & & {c_[1]} & \\\\\n'
write_tex('tab_change2024', tex + '\\bottomrule\n\\end{tabular}\n')
num('chgConstrained', ', '.join(sorted(g[g.constrained == 1].index)), '{}')
num('chgUnconstrained', ', '.join(sorted(g[g.constrained == 0].index)), '{}')
num('chgInsurers', E.company.nunique(), '{:.0f}')
tex = '\\begin{tabular}{lcccc}\n\\toprule\n & Single-premium & Single premium, & Log premium & Log sum assured \\\\\n & share & up to Rs 10,000 & ratio & ratio \\\\\n\\midrule\n'
RL = [('Baseline (quarter-of-year effects)', lambda y: main[y, 'qoy', 'q4']), ('Calendar-quarter effects', lambda y: main[y, 'calq', 'q4']), ('Validated insurer-years only', lambda y: rob[y, 'qoy', 'validated']), ('Without LIC', lambda y: rob[y, 'qoy', 'noLIC']), ('Shortfall (pp) $\\times$ Jan--Mar', lambda y: rob[y, 'qoy', 'shortfall']), ('Rural share of the quarter (per pp)', lambda y: rob[y, 'qoy', 'rural_q'])]
for lab_, f in RL:
    cs = [cell(f(y), 1 if y.startswith('sp') else 2) for y in KEY]
    if 'per pp' in lab_ or 'Shortfall' in lab_:
        cs = [cell(f(y), 2 if y.startswith('sp') else 3) for y in KEY]
    tex += f'{lab_} & ' + ' & '.join((z[0] for z in cs)) + ' \\\\\n & ' + ' & '.join((z[1] for z in cs)) + ' \\\\\n'
tex += 'Leave one insurer out: range & ' + ' & '.join((f'{main[y, 'qoy', 'q4']['loo_min']:.{(1 if y.startswith('sp') else 2)}f} to {main[y, 'qoy', 'q4']['loo_max']:.{(1 if y.startswith('sp') else 2)}f}' for y in KEY)) + ' \\\\\n'
write_tex('tab_robustness', tex + '\\bottomrule\n\\end{tabular}\n')
av = A[(A.status == 'validated') & A.fy.between(2011, 2024) & A.required_pct.notna()].copy()
av['dist'] = av.rural_share_pct - av.required_pct
num('distIY', len(av), '{:.0f}')
num('distInsurers', av.company.nunique(), '{:.0f}')
num('distBelow', (av.dist < 0).sum(), '{:.0f}')
num('distNear', av.dist.between(0, 3).sum(), '{:.0f}')
num('distNearPct', 100 * av.dist.between(0, 3).mean(), '{:.0f}')
num('distMedian', av.dist.median())
ay = A[A.fy.between(2011, 2024)]
num('annValidated', (ay.status == 'validated').sum(), '{:.0f}')
num('annReview', (ay.status != 'validated').sum(), '{:.0f}')
num('annAnchorIrdai', ay[ay.status == 'validated'].anchor_source.fillna('').str.startswith('IRDAI').sum(), '{:.0f}')
num('annAnchorChannel', (ay[ay.status == 'validated'].anchor_source == 'L38').sum(), '{:.0f}')
num('nSp', S.sp_share.notna().sum(), '{:.0f}')
num('nPremRatio', S.log_prem_ratio.notna().sum(), '{:.0f}')
num('nSaRatio', S.log_sa_ratio.notna().sum(), '{:.0f}')
num('nPersist', (S.persist13.notna() & S.rural.notna()).sum(), '{:.0f}')
num('nPersistPrimary', (S.persist_primary & S.rural.notna()).sum(), '{:.0f}')
hd = S[S.company == 'HDFC Life']
hq = hd[(hd.fy == 2015) & (hd.quarter >= 2) | hd.fy.isin([2016, 2017])]
num('hdfcQuarters', len(hq), '{:.0f}')
num('hdfcPremMin', hq.rural_prem_pp.min(), '{:.0f}')
num('hdfcPremMax', hq.rural_prem_pp.max(), '{:.0f}')
num('hdfcSaMin', hq.rural_sa_pp.min(), '{:,.0f}')
num('hdfcSaMax', hq.rural_sa_pp.max(), '{:,.0f}')
num('hdfcUrbanPrem', hq.urban_prem_pp.median(), '{:,.0f}')
for fy_, nm in ((2016, 'Sixteen'), (2017, 'Seventeen')):
    r_ = A[(A.company == 'HDFC Life') & (A.fy == fy_)].iloc[0]
    num(f'hdfcRural{nm}', r_.rural, '{:,.0f}')
    num(f'hdfcMicro{nm}', r_.micro_individual_policies, '{:,.0f}')
    num(f'hdfcMicroPrem{nm}', r_.micro_individual_premium / r_.micro_individual_policies, '{:.0f}')
    num(f'hdfcShare{nm}', r_.rural_share_pct)
num('hdfcMicroEighteen', A[(A.company == 'HDFC Life') & (A.fy == 2018)].micro_individual_policies.iloc[0], '{:,.0f}')
assert A[(A.company == 'HDFC Life') & (A.fy >= 2019) & (A.fy <= 2024)].micro_individual_policies.fillna(0).sum() == 0
z = hd[(hd.fy >= 2019) & hd.rural_prem_pp.notna()]
num('hdfcPremLater', z.rural_prem_pp.min(), '{:,.0f}')
fq = S[S.rural.notna()].groupby(['company', 'fy']).filter(lambda z: z.quarter.nunique() == 4)
sh4 = fq[fq.quarter == 4].groupby(['company', 'fy']).total.sum() / fq.groupby(['company', 'fy']).total.sum()
num('qFourShare', 100 * sh4.median(), '{:.0f}')
num('qFourShareIY', len(sh4), '{:.0f}')
bank = S[S.sh_bank.notna()].groupby('company').sh_bank.mean()
bq = S[(S.quarter == 4) & S.behind.notna() & S.company.isin(bank[bank >= 50].index)]
num('bankLed', (bank >= 50).sum(), '{:.0f}')
num('bankLedQfour', len(bq), '{:.0f}')
num('bankLedBehind', (bq.behind == 1).sum(), '{:.0f}')
num('bankLedNames', ', '.join(sorted(bank[bank >= 50].index)), '{}')
cov = S[S.rural.notna()].groupby('company').agg(quarters=('fy', 'size'), first=('fy', 'min'), last=('fy', 'max'), req_min=('required_pct', 'min'), req_max=('required_pct', 'max'), behind_q4=('behind_q4', lambda z: int((z == 1).sum())), sp=('sp_share', 'count'), money=('log_prem_ratio', 'count'), pers=('persist_primary', 'sum')).reset_index()
cov.to_csv(RES / 'coverage_by_insurer.csv', index=False)
tex = '\\begin{tabular}{lcccccccc}\n\\toprule\n & & & Required & Behind, & Single- & Premium & Persistency \\\\\nInsurer & Quarters & Years & share (\\%) & Jan--Mar & premium share & ratio & (primary) \\\\\n\\midrule\n'
for _, r_ in cov.iterrows():
    rq = f'{r_.req_min:g}' if r_.req_min == r_.req_max else f'{r_.req_min:g}--{r_.req_max:g}'
    tex += f'{r_.company} & {r_.quarters} & {int(r_['first'])}--{int(r_['last'])} & {rq} & {r_.behind_q4} & {r_.sp} & {r_.money} & {int(r_.pers)} \\\\\n'
tex += f'\\midrule\nAll & {cov.quarters.sum()} & & & {cov.behind_q4.sum()} & {cov.sp.sum()} & {cov.money.sum()} & {int(cov.pers.sum())} \\\\\n'
write_tex('tab_coverage', tex.replace('lcccccccc', 'lccccccc') + '\\bottomrule\n\\end{tabular}\n')
Z = S[S.rural.notna()].copy()
Z['urban'] = Z.total - Z.rural
Z['log_rural'] = np.log(Z.rural.where(Z.rural > 0))
Z['log_urban'] = np.log(Z.urban.where(Z.urban > 0))
Z['log_total'] = np.log(Z.total.where(Z.total > 0))
fz = Z.groupby(['company', 'fy']).filter(lambda z: z.quarter.nunique() == 4)
sh = fz.groupby(['company', 'fy']).apply(lambda z: pd.Series(dict(q4_total=100 * z[z.quarter == 4].total.sum() / z.total.sum(), q4_rural=100 * z[z.quarter == 4].rural.sum() / z.rural.sum() if z.rural.sum() > 0 else np.nan, q4_urban=100 * z[z.quarter == 4].urban.sum() / z.urban.sum() if z.urban.sum() > 0 else np.nan, behind=z[z.quarter == 4].behind.iloc[0]))).reset_index()
sh = sh[sh.behind.notna()]
shm = sh.groupby('behind')[['q4_total', 'q4_rural', 'q4_urban']].median()
sh.to_csv(RES / 'seasonality_q4_shares.csv', index=False)
num('seasIY', len(sh), '{:.0f}')
num('seasIYBehind', int((sh.behind == 1).sum()), '{:.0f}')
num('seasTotOn', shm.loc[0.0, 'q4_total'])
num('seasTotBehind', shm.loc[1.0, 'q4_total'])
num('seasRurOn', shm.loc[0.0, 'q4_rural'])
num('seasRurBehind', shm.loc[1.0, 'q4_rural'])
num('seasUrbOn', shm.loc[0.0, 'q4_urban'])
num('seasUrbBehind', shm.loc[1.0, 'q4_urban'])
vol = {}
for y in ('log_rural', 'log_urban', 'log_total'):
    for fe in ('qoy', 'calq'):
        vol[y, fe] = R.run(f'{y} ~ behind x Jan-Mar [{fe}]', Z, y, ['behind_q4', 'behind_q23'], 0, fe, loo=False, block='seasonality', spec='volumes', sample='all')
Q4 = Z[(Z.quarter == 4) & Z.behind.notna()]
q4r = {}
for y in ('rural_q', 'sp_share', 'sp_le10k_share', 'rp_le10k_share', 'log_prem_ratio', 'log_sa_ratio', 'wedge_prem'):
    q4r[y] = R.run(f'{y} ~ behind, Jan-Mar only [year]', Q4, y, ['behind'], 0, 'fyc', min_n=30, block='seasonality', spec='q4_only', sample='Jan-Mar')
ev = Z.groupby('company').behind_q4.max()
NB = Z[Z.company.isin(ev[ev != 1].index)].copy()
NB['q4'] = (NB.quarter == 4).astype(float)
nbr = {}
for y in ('rural_q', 'sp_share', 'log_prem_ratio', 'log_sa_ratio'):
    nbr[y] = R.run(f'{y} ~ Jan-Mar, never-behind insurers [year]', NB, y, ['q4'], 0, 'fyc', loo=False, block='seasonality', spec='never_behind', sample='never behind')
num('seasNB', NB.company.nunique(), '{:.0f}')
tex = '\\begin{tabular}{lccc}\n\\toprule\n & (1) Behind $\\times$ Jan--Mar, & (2) Jan--Mar only: & (3) Never-behind insurers: \\\\\n & all quarters & behind vs on track & Jan--Mar vs other quarters \\\\\n\\midrule\n'
rows = [('Log rural policies', vol['log_rural', 'qoy'], None, None), ('Log urban policies', vol['log_urban', 'qoy'], None, None), ('Log all policies', vol['log_total', 'qoy'], None, None), ('Rural share of policies (pp)', R.run('rural_q ~ behind x Jan-Mar [qoy]', Z, 'rural_q', ['behind_q4', 'behind_q23'], 0, 'qoy', loo=False, block='seasonality', spec='behind_q4', sample='all'), q4r['rural_q'], nbr['rural_q']), ('Single-premium share (pp)', main['sp_share', 'qoy', 'q4'], q4r['sp_share'], nbr['sp_share']), ('Single premium up to Rs 10,000 (pp)', main['sp_le10k_share', 'qoy', 'q4'], q4r['sp_le10k_share'], None), ('Regular premium up to Rs 10,000 (pp)', main['rp_le10k_share', 'qoy', 'q4'], q4r['rp_le10k_share'], None), ('Log rural / urban premium per policy', main['log_prem_ratio', 'qoy', 'q4'], q4r['log_prem_ratio'], nbr['log_prem_ratio']), ('Log rural / urban sum assured per policy', main['log_sa_ratio', 'qoy', 'q4'], q4r['log_sa_ratio'], nbr['log_sa_ratio'])]
for lab, a1, a2, a3 in rows:
    cs = [cell(z, 2) if z is not None else ('', '') for z in (a1, a2, a3)]
    tex += f'{lab} & ' + ' & '.join((c[0] for c in cs)) + ' \\\\\n & ' + ' & '.join((c[1] for c in cs)) + ' \\\\\n'
ns = [vol['log_rural', 'qoy'], q4r['rural_q'], nbr['rural_q']]
tex += '\\midrule\nInsurer-quarters (rural share row) & ' + ' & '.join((f'{z['n']}' for z in ns)) + ' \\\\\nInsurers & ' + ' & '.join((f'{z['insurers']}' for z in ns)) + ' \\\\\n'
write_tex('tab_seasonality', tex + '\\bottomrule\n\\end{tabular}\n')
for k, r_ in (('seasLogRural', vol['log_rural', 'qoy']), ('seasLogUrban', vol['log_urban', 'qoy']), ('seasLogTotal', vol['log_total', 'qoy'])):
    num(k, r_['coef'], '{:.2f}')
    num(k + 'P', r_['wild_p'], '{:.3f}')
num('seasLogRuralPct', 100 * (np.exp(vol['log_rural', 'qoy']['coef']) - 1), '{:.0f}')
for y, k in (('rural_q', 'QfRural'), ('sp_share', 'QfSp'), ('sp_le10k_share', 'QfSpTen'), ('rp_le10k_share', 'QfRpTen'), ('log_prem_ratio', 'QfPrem'), ('log_sa_ratio', 'QfSa'), ('wedge_prem', 'QfWedge')):
    r_ = q4r[y]
    num(k, r_['coef'], '{:.2f}')
    num(k + 'P', r_['wild_p'], '{:.3f}')
    num(k + 'N', r_['n'], '{:.0f}')
    num(k + 'G', r_['insurers'], '{:.0f}')
num('QfPremPct', -pct(q4r['log_prem_ratio']['coef']), '{:.0f}')
num('QfSaPct', -pct(q4r['log_sa_ratio']['coef']), '{:.0f}')
for y, k in (('rural_q', 'NbRural'), ('sp_share', 'NbSp'), ('log_prem_ratio', 'NbPrem'), ('log_sa_ratio', 'NbSa')):
    r_ = nbr[y]
    num(k, r_['coef'], '{:.2f}')
    num(k + 'P', r_['wild_p'], '{:.3f}')
R.frame().to_csv(RES / 'estimates.csv', index=False)
(ROOT / 'output' / 'numbers.tex').write_text(''.join((f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in sorted(NUM.items()))))
pd.Series(NUM).rename('value').to_csv(RES / 'numbers.csv', header=True)
