"""Hitung ulang metode laporan (RCA, density, paparan kolaborasi, LightGBM) dari GitHub Innovation Graph."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb, json
from sklearn.metrics import roc_auc_score, average_precision_score
kw=dict(keep_default_na=False)
L=pd.read_csv('languages.csv',**kw); L=L[(L.iso2_code!='EU')&L.language_type.isin(['programming','markup'])]
C=pd.read_csv('economy_collaborators.csv',**kw); C=C[(C.source!='EU')&(C.destination!='EU')&(C.source!=C.destination)]
print('baris bahasa',len(L),L.iso2_code.nunique(),L.language.nunique(),'kolab',len(C))
def nq(y): return 2 if y==2026 else 4
FEAT=['density','rca','momentum','diversity','log_size','ubiquity','log_world_share','global_trend','exposure_out','exposure_in']
X={y:(g.groupby(['iso2_code','language']).num_pushers.sum()/nq(y)).unstack(fill_value=0) for y,g in L.groupby('year')}
def rca(x): 
    s=x.sum(0)/x.values.sum(); return x.div(x.sum(1),axis=0)/s
R={y:rca(x) for y,x in X.items()}
def share(y,q):
    x=L[(L.year==y)&(L.quarter==q)].pivot_table(index='iso2_code',columns='language',values='num_pushers',aggfunc='sum',fill_value=0)
    return x
def feats(t):
    x,r=X[t],R[t]; M=(r>=1).astype(float); u=M.sum(0)
    rep=(x>0).sum(0)>=10; ls=x.columns[rep]
    m=M[ls].values; co=m.T@m; uu=m.sum(0); phi=co/np.maximum(np.maximum.outer(uu,uu),1); np.fill_diagonal(phi,0)
    den=pd.DataFrame(m@phi/np.maximum(phi.sum(0),1e-9),index=x.index,columns=ls)
    a,b=share(t,1),share(t,nq(t)); 
    a=a.reindex(index=x.index,columns=x.columns,fill_value=0);b=b.reindex(index=x.index,columns=x.columns,fill_value=0)
    e=1e-4
    sa=a.div(a.sum(1).replace(0,np.nan),axis=0).fillna(0); sb=b.div(b.sum(1).replace(0,np.nan),axis=0).fillna(0)
    mom=np.log((b+1).div(b.sum(1)+1,axis=0)/(a+1).div(a.sum(1)+1,axis=0)); e2=1e-6
    gt=np.log((b.sum()/b.values.sum()+e2)/(a.sum()/a.values.sum()+e2))
    w=C[C.year==t].groupby(['source','destination']).weight.sum().unstack(fill_value=0).reindex(index=x.index,columns=x.index,fill_value=0).values.astype(float)
    ub=u/len(x); s=x.sum(0)/x.values.sum()
    o,i=w.sum(1,keepdims=True),w.sum(0)[:,None]
    Mv=M.values
    eo=np.where(o>0,w@Mv/np.maximum(o,1e-9),ub.values); ei=np.where(i>0,w.T@Mv/np.maximum(i,1e-9),ub.values)
    d=pd.DataFrame({'rca':r[ls].stack(),'density':den.stack(),'momentum':mom[ls].stack(),
      'exposure_out':pd.DataFrame(eo,x.index,x.columns)[ls].stack(),'exposure_in':pd.DataFrame(ei,x.index,x.columns)[ls].stack()})
    d.index.names=['eco','lang']; d=d.reset_index()
    d['diversity']=d.eco.map(M.sum(1)); d['log_size']=np.log(d.eco.map(x.sum(1))); d['ubiquity']=d.lang.map(ub)
    d['log_world_share']=np.log(d.lang.map(s)); d['global_trend']=d.lang.map(gt); d['t']=t
    d['ok']=d.eco.map(x.sum(1))*d.lang.map(s)>=100
    return d[(d.rca<1)&d.ok]
F={t:feats(t) for t in range(2020,2026)}
P=[]
for t in range(2020,2025):
    d=F[t].copy(); r2=R[t+2].stack(); d['y']=[int(r2.get((a,b),0)>=1) for a,b in zip(d.eco,d.lang)]
    P.append(d); print(t,'->',t+2,d.eco.nunique(),d.lang.nunique(),len(d),d.y.sum())
P=pd.concat(P); print('panel',len(P),P.y.sum())
def fit(tr,seed): return lgb.LGBMClassifier(n_estimators=400,learning_rate=.03,num_leaves=15,min_child_samples=40,subsample=.8,colsample_bytree=.8,random_state=seed,verbose=-1).fit(tr[FEAT],tr.y)
te=[]
for t in (2022,2023,2024):
    tr=P[P.t<=t-2]; d=P[P.t==t].copy(); d['p']=fit(tr,42).predict_proba(d[FEAT])[:,1]; te.append(d)
    print('fold',t,round(roc_auc_score(d.y,d.p),3),round(average_precision_score(d.y,d.p),3))
T=pd.concat(te)
def p5(c):
    v=[g.nlargest(5,c).y.sum()/5 for _,g in T.groupby(['t','eco']) if g.y.sum()]; return float(np.mean(v))
ev={k:dict(roc=roc_auc_score(T.y,T[c]),pr=average_precision_score(T.y,T[c]),p5=p5(c)) for k,c in dict(LGBM='p',Density='density',Tren='global_trend').items()}
print(len(T),T.y.sum(),json.dumps(ev,indent=0))
G=F[2025].copy(); ms=[fit(P,s) for s in range(42,47)]; G['p']=np.mean([m.predict_proba(G[FEAT])[:,1] for m in ms],0)
sh=np.mean([np.abs(m.predict_proba(P[FEAT],pred_contrib=True)[:,:-1]).mean(0) for m in ms],0)
ev['shap']=dict(zip(FEAT,map(float,sh)))
print('ekonomi prakiraan',G.eco.nunique()); g=G[G.eco=='ID'].nlargest(10,'p')[['lang','p','rca','density','exposure_in']]; print(g.round(3).to_string())
print(G[(G.eco=='ID')&G.lang.isin(['Python','Julia','Cuda','R','MATLAB','Jupyter Notebook'])][['lang','p','rca','density']].round(3).to_string())
print('spesialis ID',int((R[2025].loc['ID']>=1).sum()),int((R[2020].loc['ID']>=1).sum())); print(pd.Series(ev['shap']).sort_values(ascending=False).round(3).to_dict())
G.to_csv('forecast_2027.csv',index=False)
pd.concat([r.stack().rename('rca').reset_index().assign(year=y) for y,r in R.items()]).rename(columns={'iso2_code':'eco','language':'lang'}).query('rca>0').to_csv('rca_history.csv',index=False)
C[C.year==2025].groupby(['source','destination']).weight.sum().reset_index().to_csv('collab_2025.csv',index=False)
D=pd.read_csv('developers.csv',**kw); D[D.iso2_code!='EU'].to_csv('dev.csv',index=False)
json.dump(ev,open('eval.json','w'))
