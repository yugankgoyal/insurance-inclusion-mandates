from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
DATA, RES, F = (ROOT / 'data', ROOT / 'output' / 'results', ROOT / 'output' / 'figures')
F.mkdir(parents=True, exist_ok=True)
BLUE, GREY, LGREY, INK = ('#2a78d6', '#898781', '#c3c2b7', '#0b0b0b')
plt.rcParams.update({'font.family': 'Helvetica', 'font.size': 9, 'axes.edgecolor': GREY, 'axes.linewidth': 0.6, 'xtick.color': GREY, 'ytick.color': GREY, 'text.color': INK, 'axes.labelcolor': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
D = pd.read_csv(RES / 'analysis_panel.csv', low_memory=False)
A = pd.read_csv(RES / 'analysis_insurer_year.csv')
E = pd.read_csv(RES / 'estimates.csv')
VALS = []

def rec(fig, item, value, lo=np.nan, hi=np.nan):
    VALS.append(dict(figure=fig, item=item, value=value, lo=lo, hi=hi))

def save(fig, name):
    fig.savefig(F / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(F / f'{name}.png', dpi=600, bbox_inches='tight')
    plt.close(fig)
a = A[(A.status == 'validated') & A.fy.between(2011, 2024) & A.required_pct.notna()].copy()
a['dist'] = a.rural_share_pct - a.required_pct
fig, ax = plt.subplots(figsize=(4.6, 2.9))
bins = np.arange(-10, 41, 1)
h, _ = np.histogram(a.dist.clip(-10, 40), bins)
ax.bar(bins[:-1] + 0.5, h, width=0.86, color=[GREY if b < 0 else BLUE for b in bins[:-1]])
ax.axvline(0, color=INK, lw=0.8)
ax.set_xlabel('Annual rural share minus required share (percentage points)')
ax.set_ylabel('Insurer-years')
for b_, n_ in zip(bins[:-1], h):
    rec('1 distance', f'[{b_}, {b_ + 1})', n_)
rec('1 distance', 'insurer-years', len(a))
rec('1 distance', 'within 0 to 3 pp above', int(a.dist.between(0, 3).sum()))
rec('1 distance', 'below', int((a.dist < 0).sum()))
save(fig, 'fig_distance')
P = pd.read_csv(RES / 'catchup_panel.csv')
P = P[P.validated]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
bins = np.arange(-15, 31, 3)
for ax, k, t in zip(axs, (2, 3, 4), ('Jul–Sep', 'Oct–Dec', 'Jan–Mar')):
    s = P[(P.k == k) & P.x.between(-15, 30)]
    g = s.assign(b=pd.cut(s.x, bins)).groupby('b', observed=True).agg(x=('x', 'mean'), y=('y', 'mean'), n=('y', 'size'))
    ax.axhline(0, color=LGREY, lw=0.7)
    ax.axvline(0, color=INK, lw=0.8)
    ax.scatter(s.x, s.y, s=5, color=LGREY, lw=0)
    ax.scatter(g.x, g.y, s=24, color=np.where(g.x < 0, BLUE, GREY), edgecolor='white', lw=0.5, zorder=3)
    ax.text(0.03, 0.95, t, transform=ax.transAxes, va='top', fontsize=9)
    ax.set_xlim(-16, 31)
    ax.set_ylim(-40, 60)
    for _, r in g.iterrows():
        rec('2 catch-up', f'Q{k} bin mean x={r.x:.1f}', r.y, r.n)
axs[0].set_ylabel('Rural share in the quarter minus\nshare so far in the year (pp)')
axs[1].set_xlabel('Rural share so far in the year minus required share (pp)')
fig.tight_layout()
save(fig, 'fig_catchup')

def est(label):
    r = E[E.label == label]
    assert len(r) == 1, label
    return r.iloc[0]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={'wspace': 0.42})
a_, b_ = (est('sp_le10k_share ~ behind x Jan-Mar [qoy]'), est('rp_le10k_share ~ behind x Jan-Mar [qoy]'))
ax = axs[0]
ax.bar([0, 1], [a_.coef, b_.coef], width=0.5, color=[BLUE, LGREY])
ax.vlines([0, 1], [a_.ci_lo, b_.ci_lo], [a_.ci_hi, b_.ci_hi], color=INK, lw=0.9)
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xticks([0, 1])
ax.set_xticklabels(['Single premium', 'Regular premium'])
ax.tick_params(length=0)
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel('Policies up to Rs 10,000: change in share\nof new policies when behind, Jan–Mar (pp)')
rec('3 composition', 'single premium <= 10k', a_.coef, a_.ci_lo, a_.ci_hi)
rec('3 composition', 'regular premium <= 10k', b_.coef, b_.ci_lo, b_.ci_hi)
S = D[D.quota_in_force.astype(bool) & D.required_pct.notna() & (D.quarter == 4) & D.behind.notna()]
g = S.groupby(S.behind == 1)[['prem_ratio', 'sa_ratio']].median() * 100
ax = axs[1]
w = 0.32
x = np.arange(2)
o, bh = ([g.loc[False, 'prem_ratio'], g.loc[False, 'sa_ratio']], [g.loc[True, 'prem_ratio'], g.loc[True, 'sa_ratio']])
ax.bar(x - w / 2 - 0.01, o, w, color=LGREY, label='On track')
ax.bar(x + w / 2 + 0.01, bh, w, color=BLUE, label='Behind')
for xi, v_ in zip(list(x - w / 2) + list(x + w / 2), o + bh):
    ax.annotate(f'{v_:.0f}', (xi, v_), xytext=(0, 3), textcoords='offset points', ha='center')
ax.set_xticks(x)
ax.set_xticklabels(['Premium', 'Sum assured'])
ax.tick_params(length=0)
ax.set_ylim(0, max(o) * 1.38)
ax.set_ylabel('Rural policy as % of urban policy,\nJan–Mar (median)')
ax.legend(frameon=False, loc='upper left', ncol=2)
for l_, v_ in zip(['premium on track', 'sum assured on track', 'premium behind', 'sum assured behind'], o + bh):
    rec('3 depth', l_, v_)
save(fig, 'fig_composition_depth')
h = D[(D.company == 'HDFC Life') & D.rural_prem_pp.gt(0)].copy()
h['t'] = h.fy + (h.quarter - 1) / 4
fig, ax = plt.subplots(figsize=(5.2, 2.9))
ax.plot(h.t, h.rural_prem_pp, color=BLUE, lw=1.4, marker='o', ms=2.5)
ax.set_yscale('log')
ax.set_yticks([200, 1000, 10000, 100000])
ax.set_yticklabels(['200', '1,000', '10,000', '100,000'])
ax.minorticks_off()
ax.axhline(200, color=LGREY, lw=0.6, zorder=0)
ax.axvline(2025, color=LGREY, lw=0.6, ls='--', zorder=0)
ax.set_ylabel('Premium per rural policy (Rs, log scale)')
ax.set_xlabel('Financial year')
for _, r in h.iterrows():
    rec('4 HDFC', f'FY{int(r.fy)} Q{int(r.quarter)}', r.rural_prem_pp)
save(fig, 'fig_hdfc')
M = pd.read_csv(RES / 'micro_dependence.csv')
f = M[M.meets & ~M.meets_without_micro].copy()
f['lab'] = f.company.str.replace(' Life', '').str.replace(' Sun', '') + ' ' + f.fy.astype(int).astype(str)
f = f.sort_values('without_micro_pct').reset_index(drop=True)
fig, ax = plt.subplots(figsize=(4.6, 0.2 * len(f) + 0.9))
y = np.arange(len(f))
ax.hlines(y, f.without_micro_pct, f.rural_share_pct, color=LGREY, lw=1.5, zorder=1)
ax.scatter(f.rural_share_pct, y, s=20, color=BLUE, zorder=3, label='Reported')
ax.scatter(f.without_micro_pct, y, s=20, color=GREY, zorder=3, label='Without micro-insurance')
ax.scatter(f.required_pct, y, marker='|', s=55, color=INK, zorder=2, label='Required')
ax.set_yticks(y)
ax.set_yticklabels(f.lab, fontsize=7.5)
ax.tick_params(axis='y', length=0)
ax.set_xlabel('Rural share of new individual policies (%)')
ax.legend(frameon=False, loc='upper left', fontsize=7.5)
for _, r in f.iterrows():
    rec('5 micro', r.lab, r.without_micro_pct, r.required_pct, r.rural_share_pct)
save(fig, 'fig_micro')
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw={'wspace': 0.45})
pc = lambda z: 100 * (np.exp(z) - 1)
r1, r2 = (est('rural_q ~ required [calq]'), est('sp_share ~ required [calq]'))
ax = axs[0]
ax.bar([0, 1], [r1.coef, r2.coef], width=0.5, color=BLUE)
ax.vlines([0, 1], [r1.ci_lo, r2.ci_lo], [r1.ci_hi, r2.ci_hi], color=INK, lw=0.9)
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xticks([0, 1])
ax.set_xticklabels(['Rural share', 'Single-premium\nshare'])
ax.tick_params(length=0)
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel('Percentage points per point\nof required share')
r3, r4 = (est('log_prem_ratio ~ required [calq]'), est('log_sa_ratio ~ required [calq]'))
ax = axs[1]
ax.bar([0, 1], [pc(r3.coef), pc(r4.coef)], width=0.5, color=BLUE)
ax.vlines([0, 1], [pc(r3.ci_lo), pc(r4.ci_lo)], [pc(r3.ci_hi), pc(r4.ci_hi)], color=INK, lw=0.9)
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xticks([0, 1])
ax.set_xticklabels(['Premium', 'Sum assured'])
ax.tick_params(length=0)
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel('Rural relative to urban, per policy:\n% change per point of required share')
for l_, r in (('rural share', r1), ('single-premium share', r2), ('log premium ratio', r3), ('log sum-assured ratio', r4)):
    rec('6 steps', l_, r.coef, r.ci_lo, r.ci_hi)
save(fig, 'fig_steps')
pd.DataFrame(VALS).to_csv(RES / 'figure_values.csv', index=False)
