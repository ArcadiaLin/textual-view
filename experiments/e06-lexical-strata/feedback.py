"""Relevance feedback, positive/negative neighbours, and adaptive label acquisition.

All labels queried from train groups; fixed test groups never guide acquisition.
This is an additional exploratory round after first diagnostics, not fresh testing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix,load_npz
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from features import wordgrams
from fit import draw,load
from metrics import order,summary
from prepare import snapshot,sha


def predict_models(X,word,y,idx,baseline):
    if len(set(y[idx]))<2:return baseline.copy(),baseline.copy(),False
    preds=[]
    for matrix in [X,word]:
        model=LogisticRegression(C=10,max_iter=600,class_weight='balanced').fit(matrix[idx],y[idx])
        preds.append(model.predict_proba(matrix)[:,1])
    return *preds,True


def acquire(pool,X,word,y,baseline,budget,seed):
    rng=np.random.default_rng(seed);idx=draw(pool,baseline,16,seed,'rank_cover').tolist();trace=[]
    while len(idx)<budget:
        a,b,trained=predict_models(X,word,y,np.array(idx),baseline)
        remaining=np.setdiff1d(pool,idx)
        if trained:
            utility=abs(a-b)+(1-abs(a-.5)*2)+(1-abs(b-.5)*2)
        else:utility=baseline
        count=min(12,budget-len(idx));explore=max(1,count//4)
        random=rng.choice(remaining,explore,replace=False)
        remaining=np.setdiff1d(remaining,random)
        target=remaining[np.argsort(-utility[remaining],kind='stable')[:count-explore]]
        chosen=np.concatenate([random,target]);idx.extend(chosen.tolist())
        trace.append({'selected':chosen.tolist(),'trained_before':trained,'selected_positive':int(y[chosen].sum())})
    return np.array(idx),trace


def run(root):
    out=root/'feedback';out.mkdir(exist_ok=False);snapshot(out);reports=[]
    for meta in json.loads((root/'queries.json').read_text()):
        qid=meta['qid'];a,X=load(root,meta);y=a['y'];mask=a['split']=='test';pool=np.flatnonzero(a['split']=='train')
        extra=dict(np.load(root/'tricks'/f'Q{qid:03d}.npz'))
        names=[k for k in extra if not k.startswith('augmented')]
        from scipy.stats import rankdata
        X=np.column_stack([X]+[rankdata(extra[k])/len(y)for k in names])
        baseline=extra['query_direction'];word=load_npz(root/meta['view']/'word_tfidf.npz')
        vocab=json.loads((root/meta['view']/'vocabulary.json').read_text());lookup={w:i for i,w in enumerate(vocab)}
        query=np.zeros(len(vocab))
        for token in wordgrams(meta['anchor']):
            if token in lookup:query[lookup[token]]+=1
        query/=max(np.linalg.norm(query),1e-12)
        all_scores={};trace_rows=[]
        for seed in [20261130,20261131,20261132]:
            for strategy in ['uniform','rank_cover','adaptive']:
                if strategy=='adaptive':idx,trace=acquire(pool,X,word,y,baseline,64,seed+qid)
                else:idx=draw(pool,baseline,64,seed+qid,strategy);trace=[]
                pf,pw,trained=predict_models(X,word,y,idx,baseline)
                pos=idx[y[idx]==1];neg=idx[y[idx]==0]
                if len(pos):
                    positive=np.asarray(word[pos].mean(axis=0)).ravel();negative=np.asarray(word[neg].mean(axis=0)).ravel()if len(neg)else np.zeros(word.shape[1])
                    vector=query+positive-.25*negative;vector/=max(np.linalg.norm(vector),1e-12)
                    feedback=np.asarray(word@vector).ravel()
                    nearest=word@word[pos].T;nearest=nearest.toarray().max(axis=1)
                    if len(neg):nearest-=(word@word[neg].T).toarray().max(axis=1)
                else:feedback=nearest=baseline.copy()
                methods={'feature_lr':pf,'word_lr':pw,'rocchio':feedback,'nearest_difference':nearest,'ensemble':(pf+pw)/2}
                trace_rows.append({'seed':seed,'strategy':strategy,'selected':idx.tolist(),'positive':int(y[idx].sum()),'steps':trace})
                for method,score in methods.items():
                    name=f'{method}_{strategy}_s{seed}';all_scores[name]=score
                    reports.append({'qid':qid,'method':name,'query_split':meta['query_split'],'training_labels':len(idx),'training_positive':int(y[idx].sum()),
                                    'status':'trained'if trained else 'fallback_one_class',
                                    'test':summary(y[mask],score[mask],a['ids'][mask])})
        np.savez_compressed(out/f'Q{qid:03d}.npz',**all_scores)
        (out/f'Q{qid:03d}_trace.json').write_text(json.dumps(trace_rows,indent=2))
        print(json.dumps({'qid':qid,'phase':'feedback'}),flush=True)
    (out/'analysis.json').write_text(json.dumps(reports,indent=2))
    (out/'manifest.json').write_text(json.dumps({'budget':64,'initial':16,'batch':12,'uniform_exploration_fraction':.25,
        'rocchio_alpha':1,'rocchio_beta':.25,'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        'round':'exploratory expansion on reused holdout; three seeds; training groups only; no calibrated probabilities'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.root)
