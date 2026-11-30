import os
# Works both with data/, results/, scripts/ folders and with all files in one folder
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE) if os.path.basename(_HERE) == 'scripts' else _HERE
DATA = os.path.join(ROOT, 'data') if os.path.isdir(os.path.join(ROOT, 'data')) else ROOT
RES = os.path.join(ROOT, 'results') if os.path.isdir(os.path.join(ROOT, 'results')) else ROOT
import pandas as pd, numpy as np, json
from scipy.stats import spearmanr, kendalltau
O=RES + '/'
m=pd.read_csv(O+'karar_matrisi_2024.csv')
K=['issizlik','gsyh_tl','kira_yuku','hekim_100k','unimezun','kultur_1000']
AD={'issizlik':'İşsizlik','gsyh_tl':'Kişi başı GSYH','kira_yuku':'Kira yükü','hekim_100k':'Hekim/100 bin','unimezun':'Üniv. mezunu','kultur_1000':'Kültür seyircisi'}
fayda={'issizlik':False,'gsyh_tl':True,'kira_yuku':False,'hekim_100k':True,'unimezun':True,'kultur_1000':True}
X=m[K].values.astype(float)
def entropi(X):
    # yön düzeltmesi: maliyet kriterleri için min/x
    Z=X.copy()
    for j,k in enumerate(K):
        Z[:,j]=X[:,j]/X[:,j].sum() if fayda[k] else (1/X[:,j])/(1/X[:,j]).sum()
    n=len(Z); e=-(Z*np.log(Z)).sum(0)/np.log(n); d=1-e
    return d/d.sum(), e
def critic(X):
    f=np.array([fayda[k] for k in K])
    R=np.where(f,(X-X.min(0))/(X.max(0)-X.min(0)),(X.max(0)-X)/(X.max(0)-X.min(0)))
    sd=R.std(0,ddof=1); c=np.corrcoef(R.T); C=sd*(1-c).sum(0); return C/C.sum()
def topsis(X,w):
    R=X/np.sqrt((X**2).sum(0)); V=R*w
    best=np.where([fayda[k] for k in K],V.max(0),V.min(0)); worst=np.where([fayda[k] for k in K],V.min(0),V.max(0))
    dp=np.sqrt(((V-best)**2).sum(1)); dn=np.sqrt(((V-worst)**2).sum(1))
    return dn/(dp+dn)
w_ent,e=entropi(X)
w_cr=critic(X)
res={'critic':dict(zip(K,w_cr.round(4))),'entropi':dict(zip(K,w_ent.round(4))),'e':dict(zip(K,e.round(4)))}
print('CRITIC:',res['critic']); print('Entropi:',res['entropi'])
# Senaryolar (yeni mezun profilleri) — kriter önem ağırlıkları
S={'Dengeli (CRITIC)':w_cr,
   'Entropi':w_ent,
   'Eşit ağırlık':np.repeat(1/6,6),
   'Kariyer odaklı':np.array([.35,.25,.10,.05,.15,.10]),
   'Bütçe odaklı':np.array([.25,.10,.40,.10,.05,.10]),
   'Yaşam kalitesi odaklı':np.array([.15,.10,.15,.25,.10,.25]),
   'Akademik-sosyal odaklı':np.array([.15,.10,.15,.05,.30,.25])}
out=m[['kod','il']+K+['net_goc','kira_imput']].copy()
for s,w in S.items():
    w=np.array(w)/np.sum(w); c=topsis(X,w); out['C_'+s]=c; out['sira_'+s]=pd.Series(c).rank(ascending=False,method='min').astype(int)
out.to_csv(O+'topsis_sonuclar.csv',index=False)
base='Dengeli (CRITIC)'
print(out.sort_values('sira_'+base)[['il','C_'+base,'sira_'+base]+['sira_'+s for s in S if s!=base]].head(15).to_string(index=False))
print(out.sort_values('sira_'+base)[['il','C_'+base,'sira_'+base]].tail(5).to_string(index=False))
# Senaryolar arası Spearman
sr={a:{b:round(spearmanr(out['sira_'+a],out['sira_'+b])[0],3) for b in S} for a in S}
print(pd.DataFrame(sr).to_string())
# Net göç doğrulaması
rho,p=spearmanr(out['C_'+base],out.net_goc); print('Net göç Spearman',round(rho,3),p)
res['netgoc']={'rho':rho,'p':p}
# 7 imput il çıkarılınca
mask=~out.kira_imput.values
w2=critic(X[mask]); c2=topsis(X[mask],w2)
r1=pd.Series(out['C_'+base].values[mask]).rank(ascending=False); r2=pd.Series(c2).rank(ascending=False)
res['imput_haric']={'rho':spearmanr(r1,r2)[0],'top10_ayni':len(set(np.argsort(-out['C_'+base].values[mask])[:10])&set(np.argsort(-c2)[:10]))}
print('İmput hariç',res['imput_haric'])
# Duyarlılık: her kriter ağırlığını ±%50 / ±%25 değiştir, diğerlerini orantılı ölçekle
sens=[]
top_base=list(out.sort_values('sira_'+base).il.head(10))
for j,k in enumerate(K):
    for f in [0.5,0.75,1.25,1.5,2.0]:
        w=w_cr.copy()
        new=w[j]*f; rest=(1-new)/(1-w[j]); w=w*rest; w[j]=new
        c=topsis(X,w); rk=pd.Series(c).rank(ascending=False)
        rho=spearmanr(rk,out['sira_'+base])[0]
        t10=list(out.il.values[np.argsort(-c)[:10]])
        sens.append({'kriter':AD[k],'carpan':f,'agirlik':round(new,4),'spearman':round(rho,4),'ilk10_ortak':len(set(t10)&set(top_base)),'birinci':out.il.values[np.argmax(c)]})
sens=pd.DataFrame(sens); sens.to_csv(O+'duyarlilik.csv',index=False); print(sens.to_string(index=False))
# Monte Carlo: Dirichlet rastgele ağırlıklar, il bazında ilk-10'a girme olasılığı
rng=np.random.default_rng(42); N=10000; cnt=np.zeros(len(out)); rk_sum=np.zeros(len(out))
for _ in range(N):
    w=rng.dirichlet(np.ones(6)); c=topsis(X,w); r=pd.Series(c).rank(ascending=False).values
    cnt+=(r<=10); rk_sum+=r
out['mc_ilk10_olasilik']=cnt/N; out['mc_ort_sira']=rk_sum/N
out.to_csv(O+'topsis_sonuclar.csv',index=False)
print(out.sort_values('mc_ilk10_olasilik',ascending=False)[['il','mc_ilk10_olasilik','mc_ort_sira','sira_'+base]].head(15).to_string(index=False))
res['senaryo_spearman']=sr; res['S']={k:list(np.round(np.array(v)/np.sum(v),4)) for k,v in S.items()}
json.dump(res,open(O+'ozet.json','w'),ensure_ascii=False,indent=1,default=float)
