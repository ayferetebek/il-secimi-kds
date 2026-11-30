"""Şekil 1: sınıflandırılmış koroplet harita (TR ve EN). Altlık: Natural Earth 10m admin-1 (react-turkey-map geoCities)."""
import os
# Works both with data/, results/, scripts/ folders and with all files in one folder
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE) if os.path.basename(_HERE) == 'scripts' else _HERE
DATA = os.path.join(ROOT, 'data') if os.path.isdir(os.path.join(ROOT, 'data')) else ROOT
RES = os.path.join(ROOT, 'results') if os.path.isdir(os.path.join(ROOT, 'results')) else ROOT

import json, re, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Patch
from matplotlib.path import Path

O = RES + '/'
paths = json.load(open(os.path.join(DATA, 'turkiye_il_paths.json')))
res = pd.read_csv(O + 'topsis_sonuclar.csv')
m = pd.read_csv(O + 'karar_matrisi_2024.csv')
res['plate'] = m.kod  # placeholder, replaced below

# eşleştirme il adı -> plaka (paths.json 'city')
def norm(s):
    return s.replace('İ', 'I').replace('ı', 'i').replace('ş', 's').replace('Ş', 'S').replace('ğ', 'g').replace('ü', 'u') \
            .replace('Ü', 'U').replace('ö', 'o').replace('Ö', 'O').replace('ç', 'c').replace('Ç', 'C').replace('â', 'a').lower()
city2plate = {norm(v['city']): k for k, v in paths.items()}
res['plate'] = [city2plate[norm(i)] for i in res.il]
C = res['C_Dengeli (CRITIC)'].values
rank = res['sira_Dengeli (CRITIC)'].values

# 5 sınıf, eşit sayılı (beşte birlikler)
q = np.quantile(C, [0, .2, .4, .6, .8, 1])
cls = np.clip(np.searchsorted(q, C, side='right') - 1, 0, 4)
COL = ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e']

def parse(d):
    verts, codes = [], []
    for sub in re.findall(r'M[^Z]+Z', d):
        pts = [tuple(map(float, p.split(','))) for p in sub[1:-1].split('L')]
        verts += pts + [pts[0]]; codes += [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1) + [Path.CLOSEPOLY]
    return Path(verts, codes)

for lang in ['tr', 'en']:
    fig, ax = plt.subplots(figsize=(10, 5.0), dpi=220)
    for i, r in res.iterrows():
        p = paths[r.plate]
        ax.add_patch(PathPatch(parse(p['d']), facecolor=COL[cls[i]], edgecolor='white', lw=0.5))
    # ilk 5 il etiketi
    for i in np.argsort(rank)[:5]:
        r = res.iloc[i]; cx, cy = {'Antalya': (300, 352)}.get(r.il, paths[r.plate]['c'])
        name = r.il if lang == 'tr' else r.il.replace('İstanbul', 'İstanbul')
        POS = {'İstanbul': (190, 14), 'Kocaeli': (310, 48), 'Ankara': (450, 258), 'Eskişehir': (205, 262), 'Antalya': (300, 432)}
        ax.annotate(f"{rank[i]}. {name}", xy=(cx, cy), xytext=POS[r.il], textcoords='data',
                    ha='center', va='center', fontsize=10, fontweight='bold', color='#111',
                    arrowprops=dict(arrowstyle='-', color='#222', lw=0.7, shrinkA=0, shrinkB=1),
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#555', lw=0.5))
        ax.plot(cx, cy, 'o', ms=2.5, color='#111')
    ax.set_xlim(0, 1000); ax.set_ylim(448, 0); ax.set_aspect('equal'); ax.axis('off')
    fmt = (lambda v: f"{v:.4f}".replace('.', ',')) if lang == 'tr' else (lambda v: f"{v:.4f}")
    lo = [C[cls == k].min() for k in range(5)]; hi = [C[cls == k].max() for k in range(5)]
    labels = [f"{fmt(lo[k])} – {fmt(hi[k])}" for k in range(5)]
    title = 'TOPSIS skoru (C), beşte birlik sınıfları' if lang == 'tr' else 'TOPSIS score (C), quintile classes'
    handles = [Patch(facecolor=COL[k], edgecolor='#888', lw=0.4, label=labels[k]) for k in range(5)]
    leg = ax.legend(handles=handles, title=title, loc='upper left', bbox_to_anchor=(0.0, 0.0), ncol=5,
                    fontsize=10, title_fontsize=10.5, frameon=False, handlelength=1.6, columnspacing=1.2)
    leg._legend_box.align = 'left'
    out = O + ('sekil1_harita_v2.png' if lang == 'tr' else 'figure1_map_en_v2.png')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.05, facecolor='white'); plt.close(fig)
    print(out)
print('breaks', np.round(q, 3), 'counts', np.bincount(cls))
