"""Train only from validated, labelled public data. All models use identical holdout rows."""
import io, math, urllib.request, threading
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.inspection import permutation_importance
from config import MODULES
DATA=Path(__file__).resolve().parent/'data'
ALGORITHMS={'rf':'Random Forest','lr':'Logistic Regression','svm':'Support Vector Machine'}
CACHE={}; LOCK=threading.RLock()

def clean_frame(key, raw):
    cfg=MODULES[key]; cols=[f['key'] for f in cfg['features']]
    if not set(cols+[cfg['target']]).issubset(raw.columns): raise ValueError('Dataset schema does not match the expected public dataset.')
    x=raw[cols].copy(); y=raw[cfg['target']].astype(str).str.strip().str.lower()
    if key=='heart':
        z=pd.to_numeric(y,errors='coerce'); y=z.where(z.isin(range(5))).map(lambda v: int(v>0) if pd.notna(v) else np.nan)
    elif key=='liver': y=y.map({'1':1,'1.0':1,'2':0,'2.0':0})
    elif key=='kidney': y=y.map({'ckd':1,'notckd':0})
    elif key=='diabetes': y=y.map({'positive':1,'negative':0})
    else: y=y.map({'1':1,'1.0':1,'0':0,'0.0':0})
    for f in cfg['features']:
        k=f['key']
        if f['type']=='number': x[k]=pd.to_numeric(x[k],errors='coerce').replace([np.inf,-np.inf],np.nan)
        else:
            allowed={str(v).lower():v for v in f['options']}
            x[k]=x[k].map(lambda v: allowed.get(str(v).strip().lower().removesuffix('.0'),np.nan))
    d=x.assign(_label=y).dropna(subset=['_label']); d=d.loc[~d[cols].isna().all(axis=1)]
    # Remove conflicting duplicate feature vectors, then identical records, before splitting.
    conflict=d.groupby(cols,dropna=False)['_label'].transform('nunique')>1
    d=d.loc[~conflict].drop_duplicates(subset=cols).reset_index(drop=True)
    if len(d)<60 or d['_label'].value_counts().min()<10 or d['_label'].nunique()!=2 or d[cols].isna().all().any(): raise ValueError('Not enough usable examples of both classes.')
    return d[cols],d['_label'].astype(int),len(raw)

def load_raw(key, directory=DATA):
    path=Path(directory)/f'{key}.csv'
    if not path.exists():
        if key=='breast': raise ValueError('Bundled breast cancer dataset missing. Extract the complete ZIP again.')
        try:
            req=urllib.request.Request(MODULES[key]['download'],headers={'User-Agent':'MedInsight-AI educational project'})
            with urllib.request.urlopen(req,timeout=30) as r: content=r.read(2_000_001)
            if len(content)>2_000_000: raise ValueError('Dataset exceeds size limit.')
            raw=pd.read_csv(io.BytesIO(content),na_values=['?','\t?'])
            clean_frame(key,raw) # validate before writing
            path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix('.tmp'); temp.write_bytes(content); temp.replace(path)
            return raw
        except Exception as e: raise ValueError(f'Dataset download failed ({type(e).__name__}). Check internet, or download data.csv from the dataset URL and save it as data/{key}.csv. No substitute data is used.') from e
    return pd.read_csv(path,na_values=['?','\t?'])

def make_pipeline(key, algorithm):
    fs=MODULES[key]['features']; nums=[f['key'] for f in fs if f['type']=='number']; cats=[f['key'] for f in fs if f['type']=='category']
    transforms=[('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums)]
    if cats: transforms.append(('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cats))
    estimators={'rf':RandomForestClassifier(n_estimators=120,random_state=42,n_jobs=1,class_weight='balanced'), 'lr':LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42),'svm':SVC(probability=True,class_weight='balanced',random_state=42)}
    return Pipeline([('preprocess',ColumnTransformer(transforms)),('classifier',estimators[algorithm])])

def train(key,raw):
    X,y,original=clean_frame(key,raw); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
    reference={}
    for f in MODULES[key]['features']:
        k=f['key']; s=Xtr[k].dropna(); reference[k]=float(s.median()) if f['type']=='number' else str(s.mode().iloc[0])
    results={}; models={}
    for a in ALGORITHMS:
        p=make_pipeline(key,a); p.fit(Xtr,ytr); pred=p.predict(Xte); score=p.predict_proba(Xte)[:,1]
        fpr,tpr,_=roc_curve(yte,score)
        perm=permutation_importance(p,Xte,yte,scoring='roc_auc',n_repeats=5,random_state=42,n_jobs=1)
        results[a]={'accuracy':float(accuracy_score(yte,pred)),'precision':float(precision_score(yte,pred,zero_division=0)),'recall':float(recall_score(yte,pred,zero_division=0)),'f1':float(f1_score(yte,pred,zero_division=0)),'auc':float(roc_auc_score(yte,score)),'matrix':confusion_matrix(yte,pred,labels=[0,1]).tolist(),'roc':[[float(x),float(y)] for x,y in zip(fpr,tpr)],'importance':[{'feature':f['label'],'value':float(v)} for f,v in sorted(zip(MODULES[key]['features'],perm.importances_mean),key=lambda q:-q[1])]}
        models[a]=p
    samples=[]
    for label in (0,1):
        eligible=Xte.loc[yte==label].dropna()
        if not eligible.empty:
            row=eligible.iloc[0]; samples.append({'label':label,'values':{f['key']:float(row[f['key']]) if f['type']=='number' else str(row[f['key']]) for f in MODULES[key]['features']}})
    fields=[]
    for f in MODULES[key]['features']:
        field=f.copy(); k=f['key']
        if f['type']=='number': field.update(min=float(Xtr[k].min()),max=float(Xtr[k].max()))
        fields.append(field)
    return {'models':models,'reference':reference,'meta':{'module':key,'name':MODULES[key]['name'],'rows':original,'usable':len(X),'train':len(Xtr),'test':len(Xte),'positive_train':int(ytr.sum()),'positive_test':int(yte.sum()),'features':fields,'samples':samples,'metrics':results,'source':MODULES[key]['source'],'description':MODULES[key]['description'],'positive':MODULES[key]['positive'],'negative':MODULES[key]['negative']}}

def get_model(key):
    if key not in MODULES: raise ValueError('Unknown disease module.')
    with LOCK:
        if key not in CACHE: CACHE[key]=train(key,load_raw(key))
        return CACHE[key]

def validate(key,values):
    if not isinstance(values,dict): raise ValueError('Input must be a mapping.')
    features=MODULES[key]['features']; out={}
    if set(values)!=set(f['key'] for f in features): raise ValueError('Provide exactly the required inputs.')
    for f in features:
        k=f['key']; v=values[k]
        if f['type']=='category':
            if not isinstance(v,str) or v not in f['options']: raise ValueError('Invalid category: '+f['label'])
            out[k]=v
        else:
            try: v=float(v)
            except (TypeError,ValueError): raise ValueError('Enter a number for '+f['label'])
            if not math.isfinite(v) or v<0 or v>1e7: raise ValueError('Invalid numeric value: '+f['label'])
            out[k]=v
    return out

def exact_shapley(model,values,reference):
    """Exact fixed-reference Shapley attribution (not population SHAP). 2^8 coalitions."""
    keys=list(values); n=len(keys); count=1<<n
    frame=pd.DataFrame([{k:values[k] if mask&(1<<j) else reference[k] for j,k in enumerate(keys)} for mask in range(count)],columns=keys)
    p=model.predict_proba(frame)[:,1]; phi=[]
    for j,k in enumerate(keys):
        s=0.
        for mask in range(count):
            if mask&(1<<j): continue
            size=mask.bit_count(); weight=1/(n*math.comb(n-1,size)); s+=weight*(p[mask|(1<<j)]-p[mask])
        phi.append({'key':k,'value':float(s)})
    return float(p[0]),float(p[-1]),sorted(phi,key=lambda q:-abs(q['value']))

def predict(key,algorithm,values,bundle=None):
    if algorithm not in ALGORITHMS: raise ValueError('Unknown algorithm.')
    values=validate(key,values); b=bundle or get_model(key); model=b['models'][algorithm]
    # Preserve training column order.
    values={f['key']:values[f['key']] for f in MODULES[key]['features']}
    base,score,explanations=exact_shapley(model,values,b['reference']); cls=int(model.predict(pd.DataFrame([values]))[0])
    labels={f['key']:f['label'] for f in MODULES[key]['features']}
    for e in explanations: e['feature']=labels[e['key']]
    warnings=[f['label'] for f in b['meta']['features'] if f['type']=='number' and not f['min']<=values[f['key']]<=f['max']]
    return {'module':key,'name':MODULES[key]['name'],'algorithm':algorithm,'algorithm_name':ALGORITHMS[algorithm],'class':cls,'score':score,'reference_score':base,'explanation':explanations,'outside_training_range':warnings,'values':values,'metrics':b['meta']['metrics'][algorithm],'source':MODULES[key]['source']}
