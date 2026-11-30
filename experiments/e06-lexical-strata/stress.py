"""Five product-group folds: every rare positive is held out once.

Auxiliary stress check after main split diagnostics. Five separately trained
models cost up to 5*64 labels; do not call their aggregate a 64-label deployment.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from fit import draw,load
from metrics import hashed,summary
from prepare import snapshot,sha


def run(root):
    out=root/'stress';out.mkdir(exist_ok=False);snapshot(out);rows=[]
    for m in json.loads((root/'queries.json').read_text()):
        a,X=load(root,m);extra=dict(np.load(root/'tricks'/f"Q{m['qid']:03d}.npz"))
        X=np.column_stack([X]+[rankdata(v)/len(v)for k,v in extra.items()if not k.startswith('augmented')])
        folds=np.array([hashed('stress:20261130:'+g)%5 for g in a['groups']]);baseline=extra['query_direction']
        for fold in range(5):
            pool=np.flatnonzero(folds!=fold);test=folds==fold;idx=draw(pool,baseline,64,20261130+m['qid']+fold,'rank_cover')
            status='trained'
            if len(set(a['y'][idx]))<2:pred=baseline;status='fallback_one_class'
            else:
                model=LogisticRegression(C=10,max_iter=600,class_weight='balanced').fit(X[idx],a['y'][idx]);pred=model.predict_proba(X)[:,1]
            for name,scores in [('query_direction',baseline),('augmented_lr_64',pred)]:
                rows.append({'qid':m['qid'],'fold':fold,'method':name,'status':status,'training_labels':64 if name.endswith('64')else 0,
                             'training_positive':int(a['y'][idx].sum()),'test':summary(a['y'][test],scores[test],a['ids'][test])})
    (out/'analysis.json').write_text(json.dumps(rows,indent=2))
    (out/'manifest.json').write_text(json.dumps({'folds':5,'group':'parent_asin','seed':20261130,
        'note':'Auxiliary exploratory group CV. Every record appears in test once. Five independent profile budgets; no fresh dataset.',
        'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.root)
