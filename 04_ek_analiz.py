"""Hakem notlarına yanıt olarak ek analizler (02_analiz.py fonksiyonlarını yeniden kullanır)."""
import os
# Works both with data/, results/, scripts/ folders and with all files in one folder
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE) if os.path.basename(_HERE) == 'scripts' else _HERE
DATA = os.path.join(ROOT, 'data') if os.path.isdir(os.path.join(ROOT, 'data')) else ROOT
RES = os.path.join(ROOT, 'results') if os.path.isdir(os.path.join(ROOT, 'results')) else ROOT

import pandas as pd, numpy as np, json
from scipy.stats import spearmanr, skew
O = RES + '/'
m = pd.read_csv(O + 'karar_matrisi_2024.csv')
res_prev = pd.read_csv(O + 'topsis_sonuclar.csv')
K = ['issizlik', 'gsyh_tl', 'kira_yuku', 'hekim_100k', 'unimezun', 'kultur_1000']
FAY = {'issizlik': False, 'gsyh_tl': True, 'kira_yuku': False, 'kira_m2': False,
       'hekim_100k': True, 'unimezun': True, 'kultur_1000': True}

def critic(X, keys):
    f = np.array([FAY[k] for k in keys])
    R = np.where(f, (X - X.min(0)) / (X.max(0) - X.min(0)), (X.max(0) - X) / (X.max(0) - X.min(0)))
    sd = R.std(0, ddof=1); c = np.corrcoef(R.T); C = sd * (1 - c).sum(0); return C / C.sum()

def entropi(X, keys):
    Z = X.copy()
    for j, k in enumerate(keys):
        Z[:, j] = X[:, j] / X[:, j].sum() if FAY[k] else (1 / X[:, j]) / (1 / X[:, j]).sum()
    n = len(Z); e = -(Z * np.log(Z)).sum(0) / np.log(n); d = 1 - e
    return d / d.sum()

def topsis(X, w, keys):
    f = np.array([FAY[k] for k in keys])
    R = X / np.sqrt((X ** 2).sum(0)); V = R * w
    b = np.where(f, V.max(0), V.min(0)); wo = np.where(f, V.min(0), V.max(0))
    dp = np.sqrt(((V - b) ** 2).sum(1)); dn = np.sqrt(((V - wo) ** 2).sum(1))
    return dn / (dp + dn)

def rank(c):
    return pd.Series(c).rank(ascending=False, method='min').astype(int).values

R = {}
X = m[K].values.astype(float)
w_cr = critic(X, K); c_base = topsis(X, w_cr, K); r_base = rank(c_base)
assert (r_base == res_prev['sira_Dengeli (CRITIC)'].values).all()
top10 = set(m.il[r_base <= 10])

# 1) Alternatif model: ham kira (maliyet) + gelir ayrı kriterler
K2 = ['issizlik', 'gsyh_tl', 'kira_m2', 'hekim_100k', 'unimezun', 'kultur_1000']
X2 = m[K2].values.astype(float)
w2 = critic(X2, K2); c2 = topsis(X2, w2, K2); r2 = rank(c2)
alt = pd.DataFrame({'il': m.il, 'r_rb': r_base, 'r_ham': r2})
R['ham_kira'] = {
    'agirlik': dict(zip(K2, np.round(w2, 4))),
    'rho': round(spearmanr(r_base, r2)[0], 3),
    'top10_ortak': len(top10 & set(m.il[r2 <= 10])),
    'top10_ham': list(alt.sort_values('r_ham').il.head(10)),
    'secili': alt[alt.il.isin(['Ankara', 'Eskişehir', 'İstanbul', 'Antalya', 'Kocaeli', 'Muğla', 'İzmir', 'Bolu'])].set_index('il').to_dict('index'),
    'corr_kira_m2_gsyh': round(np.corrcoef(m.kira_m2, m.gsyh_tl)[0, 1], 2),
}
# ham kira modelinde bütçe profili
wb = np.array([.25, .10, .40, .10, .05, .10])
rb_b = rank(topsis(X, wb, K)); rh_b = rank(topsis(X2, wb, K2))
R['ham_kira']['butce_ist'] = {'rb': int(rb_b[m.il == 'İstanbul'][0]), 'ham': int(rh_b[m.il == 'İstanbul'][0])}
R['ham_kira']['butce_rho'] = round(spearmanr(rb_b, rh_b)[0], 3)

# 2) Entropi tanısı: yöne göre düzeltilmiş değerlerin CV'si, çarpıklık; Hakkari hariç; winsorize
Xd = X.copy()
for j, k in enumerate(K):
    if not FAY[k]: Xd[:, j] = 1 / X[:, j]
cv = Xd.std(0, ddof=1) / Xd.mean(0)
R['entropi'] = {'cv': dict(zip(K, np.round(cv, 3))), 'skew_C6': round(skew(m.kultur_1000), 2),
                'w_full': dict(zip(K, np.round(entropi(X, K), 4)))}
mask_h = (m.il != 'Hakkari').values
R['entropi']['w_hakkari_haric'] = dict(zip(K, np.round(entropi(X[mask_h], K), 4)))
for q in [0.05, 0.10]:
    Xw = X.copy(); lo, hi = np.quantile(X[:, 5], [q, 1 - q]); Xw[:, 5] = np.clip(X[:, 5], lo, hi)
    R['entropi'][f'w_winsor_{int(q*100)}'] = dict(zip(K, np.round(entropi(Xw, K), 4)))
# alt 5 il çıkarılınca
low5 = m.sort_values('kultur_1000').il.head(5).tolist()
mask5 = ~m.il.isin(low5).values
R['entropi']['alt5'] = low5
R['entropi']['w_alt5_haric'] = dict(zip(K, np.round(entropi(X[mask5], K), 4)))
R['entropi']['kultur_alt5_deger'] = m.sort_values('kultur_1000').kultur_1000.head(5).round(1).tolist()

# 3) Net göç doğrulaması: deprem illeri hariç, referans sıralamalar
DEP = ['Adana', 'Adıyaman', 'Diyarbakır', 'Elazığ', 'Gaziantep', 'Hatay', 'Kahramanmaraş', 'Kilis', 'Malatya', 'Osmaniye', 'Şanlıurfa']
assert set(DEP) <= set(m.il)
md = ~m.il.isin(DEP).values
md2 = ~m.il.isin(DEP + ['Mersin']).values
g = m.net_goc.values
def sp(a, b, msk=None):
    if msk is not None: a, b = a[msk], b[msk]
    r, p = spearmanr(a, b); return {'rho': round(r, 3), 'p': float(p), 'n': int(len(a))}
eq = topsis(X, np.repeat(1 / 6, 6), K)
R['goc'] = {
    'critic_tum': sp(c_base, g), 'critic_deprem_haric': sp(c_base, g, md), 'critic_deprem_mersin_haric': sp(c_base, g, md2),
    'gsyh_tum': sp(m.gsyh_tl.values, g), 'gsyh_deprem_haric': sp(m.gsyh_tl.values, g, md),
    'esit_tum': sp(eq, g), 'esit_deprem_haric': sp(eq, g, md),
    'issizlik_tum': sp(-m.issizlik.values, g), 'kira_yuku_tum': sp(-m.kira_yuku.values, g),
}
# GSYH sıralaması ile model sıralamasının kendi aralarındaki uyum
R['goc']['critic_vs_gsyh_rho'] = round(spearmanr(c_base, m.gsyh_tl)[0], 3)
for s in ['Kariyer odaklı', 'Bütçe odaklı', 'Yaşam kalitesi odaklı', 'Akademik-sosyal odaklı']:
    R['goc']['profil_' + s] = sp(res_prev['C_' + s].values, g)
# Kısmi ilişki: GSYH etkisi çıkarıldıktan sonra (sıra kalıntıları)
def resid_rank(y, x):
    ry = pd.Series(y).rank().values; rx = pd.Series(x).rank().values
    b = np.polyfit(rx, ry, 1); return ry - np.polyval(b, rx)
pr = spearmanr(resid_rank(c_base, m.gsyh_tl.values), resid_rank(g, m.gsyh_tl.values))
R['goc']['kismi_gsyh_kontrol'] = {'rho': round(pr[0], 3), 'p': float(pr[1])}

# 4) İşsizlik tahmini temkinli 7 il hariç
mi = ~m.ihtiyat_2024.values
wi = critic(X[mi], K); ci = topsis(X[mi], wi, K)
ri_base = pd.Series(c_base[mi]).rank(ascending=False).values; ri = pd.Series(ci).rank(ascending=False).values
R['issizlik_ihtiyat'] = {'iller': m.il[~mi].tolist(), 'rho': round(spearmanr(ri_base, ri)[0], 4),
                         'top10_ortak': len(set(m.il.values[mi][ri <= 10]) & top10),
                         'agirlik': dict(zip(K, np.round(wi, 4)))}

# 5) Monte Carlo (Dirichlet α=1, yani ağırlık simpleksinde düzgün dağılım): rank-1 kabul edilebilirlik
rng = np.random.default_rng(42); N = 10000
cnt10 = np.zeros(len(m)); cnt1 = np.zeros(len(m)); cnt3 = np.zeros(len(m)); rs = np.zeros(len(m))
for _ in range(N):
    w = rng.dirichlet(np.ones(6)); r = pd.Series(topsis(X, w, K)).rank(ascending=False).values
    cnt10 += (r <= 10); cnt1 += (r == 1); cnt3 += (r <= 3); rs += r
mc = pd.DataFrame({'il': m.il, 'b1': cnt1 / N, 'top3': cnt3 / N, 'top10': cnt10 / N, 'ort_sira': rs / N})
assert np.allclose(mc.top10.values, res_prev.mc_ilk10_olasilik.values)
R['mc'] = {'alpha': 1, 'N': N, 'seed': 42,
           'b1': mc[mc.b1 > 0].sort_values('b1', ascending=False)[['il', 'b1']].round(4).values.tolist(),
           'top3': mc.sort_values('top3', ascending=False)[['il', 'top3']].head(6).round(4).values.tolist()}

# 6) Ham kira yerine 50-60 m² — sıralama değişmez (sabit çarpan) doğrulaması
c55 = topsis(np.column_stack([X[:, :2], X[:, 2] * 0.55, X[:, 3:]]), w_cr, K)
R['m2_olcek_ayni_sira'] = bool((rank(c55) == r_base).all())
R['kira_yuku_55m2'] = {'ort': round(m.kira_yuku.mean() * .55, 1), 'min': round(m.kira_yuku.min() * .55, 1), 'max': round(m.kira_yuku.max() * .55, 1)}

# 7) Tam 81 il tablosu
full = res_prev[['il', 'C_Dengeli (CRITIC)', 'sira_Dengeli (CRITIC)', 'sira_Kariyer odaklı', 'sira_Bütçe odaklı',
                 'sira_Yaşam kalitesi odaklı', 'sira_Akademik-sosyal odaklı', 'mc_ilk10_olasilik']].copy()
full['b1'] = mc.b1.values
full['kira_yuku'] = m.kira_yuku.values
full = full.sort_values('sira_Dengeli (CRITIC)')
full.to_csv(O + 'ek_tablo_81il.csv', index=False)
alt.to_csv(O + 'alt_model_ham_kira.csv', index=False)
mc.to_csv(O + 'monte_carlo.csv', index=False)

json.dump(R, open(O + 'ek_analiz.json', 'w'), ensure_ascii=False, indent=1, default=float)
print(json.dumps(R, ensure_ascii=False, indent=1, default=float))
