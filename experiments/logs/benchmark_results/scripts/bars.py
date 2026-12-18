import csv, os, collections
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = '<REPO>/tmp/eval_results'; OUT = '<REPO>/tmp/bar_charts'
os.makedirs(OUT, exist_ok=True)
rd = lambda p: list(csv.DictReader(open(f'{R}/{p}', encoding='utf-8')))
src = {'half': rd('eval_horizon_half.csv'),
       'orig': [x for x in rd('eval_all.csv') if not (x['algo'] == 'PPO' and x['grid'] == '25' and x['source'] == 'S10')],
       'dbl': rd('eval_horizon2x_7_14_20_25.csv') + rd('eval_horizon2x_40_50.csv') + rd('eval_horizon2x_ppo20.csv')}
HZ = {'7': 500, '14': 2000, '20': 4000, '25': 6500, '40': 10000, '50': 10000}
TITLE = {'half': 'Horizon ½× (setengah)', 'orig': 'Horizon 1× (asli)', 'dbl': 'Horizon 2× (dua kali lipat)'}
ALGOS = ['PPO', 'TRPO', 'A2C', 'DQN']; COL = {'PPO': '#257de0', 'TRPO': '#f47230', 'A2C': '#f2a600', 'DQN': '#00b894'}
data = {}
for h, rows in src.items():
    for x in rows:
        ck = '10m' if x['ckpt'] in ('10m', 'last') else x['ckpt']
        data.setdefault((h, ck, x['grid'], x['algo']), []).append(float(x['final_dirt']) / float(x['initial_dirt']) * 100)
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': '#cccccc', 'axes.labelcolor': '#191919', 'xtick.color': '#444444', 'ytick.color': '#666666', 'text.color': '#191919'})
def draw(ax, h, ck, title=True):
    grids = ['7', '14', '20', '25', '40', '50'] if ck == '10m' else ['14', '20', '25', '40', '50']
    w = 0.19; x0 = np.arange(len(grids))
    for i, al in enumerate(ALGOS):
        m, s = [], []
        for g in grids:
            v = data.get((h, ck, g, al))
            m.append(np.mean(v) if v else np.nan); s.append(np.std(v) if v else 0)
        m, s = np.array(m), np.array(s)
        lo = np.minimum(s, m)  # tidak turun di bawah 0
        ax.bar(x0 + (i - 1.5) * w, m, w * .9, color=COL[al], label=al, yerr=[lo, s], error_kw=dict(ecolor='#333333', lw=1, capsize=2, capthick=1))
    ax.set_xticks(x0); ax.set_xticklabels([f'{g}×{g}\n({HZ[g] * {"half": .5, "orig": 1, "dbl": 2}[h]:,.0f} langkah)'.replace(',', '.') for g in grids], fontsize=9)
    ax.set_ylim(0, 110); ax.set_ylabel('Sisa dirt (%)'); ax.grid(axis='y', color='#eeeeee'); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.set_title(TITLE[h], loc='left', fontweight='bold', fontsize=12)
CK = {'10m': '10 juta', '20m': '20 juta', '30m': '30 juta', '40m': '40 juta'}
for ck in CK:
    f, axs = plt.subplots(3, 1, figsize=(10, 12), dpi=130, sharey=True)
    for ax, h in zip(axs, ('half', 'orig', 'dbl')): draw(ax, h, ck)
    axs[0].legend(ncol=4, frameon=False, loc='upper left', bbox_to_anchor=(0, 1.0), fontsize=10)
    f.suptitle(f'Sisa dirt per grid — bobot {CK[ck]} timestep' + (' (7×7: model akhir 10 juta)' if ck == '10m' else ''), x=0.01, ha='left', fontweight='bold', fontsize=14)
    f.text(.01, .005, 'Batang = rata-rata 10 seed; garis = ±1 standar deviasi antar seed. Lebih rendah = lebih bersih.', fontsize=8.5, color='#666666')
    f.tight_layout(rect=(0, .02, 1, .97)); f.savefig(f'{OUT}/bar_sisa_dirt_{ck}.png'); plt.close(f)
f, axs = plt.subplots(4, 3, figsize=(24, 18), dpi=80, sharey=True)
for r, ck in enumerate(CK):
    for c, h in enumerate(('half', 'orig', 'dbl')):
        draw(axs[r, c], h, ck); axs[r, c].set_title(f'{CK[ck]} — {TITLE[h]}', loc='left', fontweight='bold', fontsize=12)
axs[0, 0].legend(ncol=4, frameon=False, fontsize=10)
f.tight_layout(); f.savefig(f'{OUT}/bar_sisa_dirt_semua.png'); print(sorted(os.listdir(OUT)))
