"""Reproduce frozen configs and test a training-range guard; post-hoc, not a new blind test."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from src.data import read_dataset
from src.protocol import holdout_indices,make_cv
from src.evaluation import metrics
from members.member_a import train_ridge,train_random_forest
from members.member_b import train_elasticnet,train_lightgbm
from src.demo_interval import fit_demo

class TrainingRangeGuard(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None):
        n=X.select_dtypes(include=np.number); self.lower_=n.min(); self.upper_=n.max(); return self
    def transform(self,X):
        z=X.copy(); cols=self.lower_.index; z[cols]=z[cols].clip(self.lower_,self.upper_,axis=1); return z

def evaluate(model,X,y,d,t):
    folds=[]
    for a,b in make_cv().split(d):
        m=clone(model).fit(X.iloc[d[a]],y.iloc[d[a]])
        folds.append(metrics(y.iloc[d[b]],m.predict(X.iloc[d[b]])))
    m=clone(model).fit(X.iloc[d],y.iloc[d]); return {'cv':folds,'cv_mean':{k:float(np.mean([f[k] for f in folds])) for k in folds[0]},'test':metrics(y.iloc[t],m.predict(X.iloc[t]))}

def main():
    X,y=read_dataset();d,t=holdout_indices(len(y)); out={'note':'Post-hoc reproduction of stored configs; guard is an exploratory sensitivity check, not retuned or an independent test.','models':{}}
    path=ROOT/'results/audit/model_audit.json';path.parent.mkdir(parents=True,exist_ok=True)
    for name,mod,rel in [('ridge',train_ridge,'member_a/ridge_metrics.json'),('elasticnet',train_elasticnet,'member_b/elasticnet_metrics.json'),('lightgbm',train_lightgbm,'member_b/lightgbm_metrics.json'),('random_forest',train_random_forest,'member_a/random_forest_metrics.json')]:
        old=json.loads((ROOT/'results'/rel).read_text()); p=old['best_params'].copy(); log=p.pop('target_transform')=='log1p'; extra={k:p.pop(k) for k in ('max_iter',) if k in p}; m=mod.make_model(log=log,**p); m.set_params(**{'regressor__estimator__'+k:v for k,v in extra.items()})
        if name=='lightgbm':m.set_params(regressor__estimator__n_jobs=2)
        r=evaluate(m,X,y,d,t); r['stored_test']={k:old['test_'+k] for k in ['mae','rmse','r2','mape_pct']};out['models'][name]=r
        if name in ('ridge','elasticnet'):
            g=clone(m); pre=g.regressor.named_steps['preprocess'];pre.steps.insert(1,('training_range_guard',TrainingRangeGuard()));r['range_guard']=evaluate(g,X,y,d,t)
        print(name,r['test'],r['cv_mean'], 'guard',r.get('range_guard',{}).get('cv_mean'),flush=True)
    _,out['demo'],_=fit_demo(X,y)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(out,indent=2),encoding='utf8')
    temporary.replace(path)
if __name__=='__main__':main()
