import os
# Works both with data/, results/, scripts/ folders and with all files in one folder
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE) if os.path.basename(_HERE) == 'scripts' else _HERE
DATA = os.path.join(ROOT, 'data') if os.path.isdir(os.path.join(ROOT, 'data')) else ROOT
RES = os.path.join(ROOT, 'results') if os.path.isdir(os.path.join(ROOT, 'results')) else ROOT
import pandas as pd, numpy as np, unicodedata, re
D=DATA + '/'
def norm(s):
    s=s.replace('İ','I').replace('ı','i')
    s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().upper()
    return re.sub(r'[^A-Z]','',s)
a=pd.read_csv(D+'tuik_biruni_2023_2025.csv',decimal=',')
b=pd.read_csv(D+'tuik_biruni_ek_2023_2025.csv',decimal=',')
a.columns=['yil','kod','il','nufus','gsyh_tl','gsyh_usd','hekim','_','yatak','unimezun']
bc=list(b.columns)
ren={bc[0]:'yil',bc[1]:'kod',bc[2]:'il'}
for c in bc[3:]:
    if 'yaşam süresi' in c: ren[c]='yasam_suresi'
    elif 'yoğunluğu' in c: ren[c]='yogunluk'
    elif 'Uzman' in c: ren[c]='uzman'
    elif c.startswith('Tiyatro : Koltuk'): ren[c]='tiyatro_koltuk'
    elif c.startswith('Sinema : Koltuk'): ren[c]='sinema_koltuk'
    elif c.startswith('Sinema : Seyirci'): ren[c]='sinema_seyirci'
    elif c.startswith('Tiyatro : Seyirci'): ren[c]='tiyatro_seyirci'
    elif 'kütüphane' in c.lower(): ren[c]='kutuphane'
    elif 'Net Göç' in c: ren[c]='net_goc'
b=b.rename(columns=ren)
def num(df):
    for c in df.columns:
        if c not in ('kod','il') and not pd.api.types.is_numeric_dtype(df[c]):
            df[c]=pd.to_numeric(df[c].astype(str).str.replace(',','.',regex=False),errors='coerce')
    return df
a=num(a); b=num(b)
Y=2024
m=a[a.yil==Y].merge(b[b.yil==Y].drop(columns=['il']),on=['yil','kod'])
u=pd.read_csv(D+'tuik_il_issizlik_2022_2025.csv')
m=m.merge(u[['kod','issizlik_2024','ihtiyat_2024']],on='kod',how='left')
k=pd.read_csv(D+'tcmb_birim_kira_ceyreklik.csv')
k=k[k.Tarih.str.startswith(str(Y))]
kira={c.replace('TP_BK_',''):pd.to_numeric(k[c].astype(str).str.replace(',','.'),errors='coerce').mean() for c in k.columns[1:]}
m['kira_m2']=m.il.map(lambda s:kira.get(norm(s)))
m['kira_imput']=m.kira_m2.isna()
m['duzey2']=m.kod.str[:4]
reg=m.groupby('duzey2').kira_m2.transform('mean')
m.loc[m.kira_imput,'kira_m2']=reg[m.kira_imput]
m['kira_yuku']=m.kira_m2*100/(m.gsyh_tl/12)*100
m['hekim_100k']=m.hekim/m.nufus*1e5
m['kultur_1000']=(m.sinema_seyirci.fillna(0)+m.tiyatro_seyirci.fillna(0))/m.nufus*1e3
cols=['kod','il','nufus','issizlik_2024','gsyh_tl','kira_m2','kira_yuku','hekim_100k','unimezun','kultur_1000','net_goc','kira_imput','ihtiyat_2024']
m=m[cols].rename(columns={'issizlik_2024':'issizlik'}).sort_values('il').reset_index(drop=True)
m.to_csv(os.path.join(RES, 'karar_matrisi_2024.csv'),index=False)
print(m.isna().sum().to_dict()); print(len(m))
print(m[m.kira_imput][['il','duzey2' if 'duzey2' in m else 'kod','kira_m2']].to_string())
print(m.describe().T[['min','mean','max']].round(2).to_string())
