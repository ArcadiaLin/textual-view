"""Small-label, record-group-held-out fitting. Test labels never select parameters."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import load_npz
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier,export_text
from threadpoolctl import threadpool_limits

from metrics import order,summary
from prepare import snapshot,sha


def load(root,meta):
    arrays=dict(np.load(root/f"Q{meta['qid']:03d}"/'features.npz'))
    X=np.column_stack([rankdata(arrays['X'][:,j],method='average')/len(arrays['X'])for j in range(arrays['X'].shape[1])])
    absence=any(t in meta['query'].lower()for t in ['do not mention','does not say','does not clearly say','do not provide'])
    # Query-derived interactions, no labels. Keep absent-evidence events distinct.
    X=np.column_stack([X,X[:,:18]*int(absence)])
    return arrays,X


def draw(pool,scores,budget,seed,strategy):
    rng=np.random.default_rng(seed);budget=min(budget,len(pool))
    if strategy=='uniform':
        return rng.choice(pool,budget,replace=False)
    ranked=pool[np.argsort(-scores[pool],kind='stable')]
    boundaries=[0,max(1,int(len(pool)*.01)),max(2,int(len(pool)*.1)),int(len(pool)*.5),len(pool)]
    chosen=[]
    for i in range(4):
        candidates=ranked[boundaries[i]:boundaries[i+1]]
        k=min(len(candidates),budget//4)
        chosen.extend(rng.choice(candidates,k,replace=False).tolist())
    rest=np.setdiff1d(pool,chosen)
    if len(chosen)<budget:
        chosen.extend(rng.choice(rest,budget-len(chosen),replace=False).tolist())
    return np.array(chosen)


def run(root):
    out=root/'fit';out.mkdir(exist_ok=False);snapshot(out)
    metas=json.loads((root/'queries.json').read_text());records=[];models={};tuning=[]
    data={m['qid']:load(root,m)for m in metas}
    # Tune only on dev queries and validation RECORDS; each query has equal metric weight.
    bm_names=[name for name in metas[0]['features']if name.startswith('bm25_')]
    for name in bm_names:
        vals=[]
        for m in metas:
            if m['query_split']!='development':continue
            a,_=data[m['qid']];mask=a['split']=='validation';s=a['X'][:,m['features'].index(name)]
            r=summary(a['y'][mask],s[mask],a['ids'][mask])
            if r['auc']is not None:vals.append(r['auc'])
        tuning.append({'method':name,'macro_validation_auc':float(np.mean(vals)),'queries':len(vals)})
    chosen=max(tuning,key=lambda r:r['macro_validation_auc'])['method']
    # Generic transferable mix, informative negative result if query axes don't transfer.
    global_trials=[]
    for C in [.1,1.,10.]:
        xs=[];ys=[];weights=[]
        for m in metas:
            if m['query_split']!='development':continue
            a,X=data[m['qid']];pool=np.flatnonzero(a['split']=='train')
            idx=np.random.default_rng(20261130+m['qid']).choice(pool,min(len(pool),512),replace=False)
            xs.append(X[idx]);ys.append(a['y'][idx]);weights.extend([1/len(idx)]*len(idx))
        model=LogisticRegression(C=C,max_iter=500).fit(np.vstack(xs),np.concatenate(ys),sample_weight=np.array(weights)*len(weights))
        vals=[]
        for m in metas:
            if m['query_split']!='development':continue
            a,X=data[m['qid']];mask=a['split']=='validation'
            r=summary(a['y'][mask],model.predict_proba(X[mask])[:,1],a['ids'][mask])
            if r['auc']is not None:vals.append(r['auc'])
        global_trials.append({'C':C,'auc':float(np.mean(vals)),'model':model,'training_labels':len(weights)})
    best=max(global_trials,key=lambda r:r['auc'])
    config={'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},'input_sha256':sha(root/'manifest.json'),
            'bm25_trials':tuning,'chosen_bm25':chosen,'generic_trials':[{k:v for k,v in r.items()if k!='model'}for r in global_trials],
            'chosen_C':best['C'],'budgets':[32,128],'seeds':[20261130,20261131,20261132],
            'local_C':10,'local_tree_depth':3,'local_tree_min_leaf':3,
            'note':'balanced local classifiers are ranking signals, not calibrated probabilities; generic tuning labels are separate upstream cost'}
    (out/'manifest.json').write_text(json.dumps(config,indent=2))
    for m in metas:
        before=time.perf_counter();qid=m['qid'];a,X=data[qid];y=a['y'];mask=a['split']=='test';pool=np.flatnonzero(a['split']=='train')
        baseline=a['X'][:,m['features'].index(chosen)]
        raw_scores={'bm25_tuned':baseline,'generic_mix':best['model'].predict_proba(X)[:,1]}
        word=load_npz(root/m['view']/'word_tfidf.npz');vocab=json.loads((root/m['view']/'vocabulary.json').read_text())
        annotations={}
        for budget in [32,128]:
            for seed in [20261130,20261131,20261132]:
                for strategy in ['uniform','rank_cover']:
                    idx=draw(pool,baseline,budget,seed+qid,strategy)
                    for method in ['feature_lr','word_lr','feature_tree']:
                        name=f'{method}_b{budget}_{strategy}_s{seed}'
                        status='trained'
                        if len(set(y[idx]))<2:
                            scores=baseline.copy();status='fallback_one_class'
                        else:
                            matrix=word if method=='word_lr'else X
                            model=DecisionTreeClassifier(max_depth=3,min_samples_leaf=3,class_weight='balanced',random_state=seed)if method=='feature_tree'else LogisticRegression(C=10,max_iter=600,class_weight='balanced')
                            model.fit(matrix[idx],y[idx]);scores=model.predict_proba(matrix)[:,1]
                            if seed==20261130 and strategy=='uniform'and budget==128:
                                if method=='word_lr':
                                    coef=model.coef_[0];top=np.argsort(coef)
                                    annotations[name]={'positive_terms':[(vocab[i],float(coef[i]))for i in top[-15:][::-1]],
                                                       'negative_terms':[(vocab[i],float(coef[i]))for i in top[:15]]}
                                elif method=='feature_tree':
                                    annotations[name]={'tree':export_text(model)}
                        raw_scores[name]=scores
                        records.append({'qid':qid,'method':name,'query_split':m['query_split'],'status':status,
                                        'training_labels':len(idx),'training_positive':int(y[idx].sum()),
                                        'training_prompt_tokens_historical':int(a['prompt_tokens'][idx].sum()),
                                        'training_completion_tokens_historical':int(a['completion_tokens'][idx].sum()),
                                        'test':summary(y[mask],scores[mask],a['ids'][mask])})
        for method in ['bm25_tuned','generic_mix']:
            records.append({'qid':qid,'method':method,'query_split':m['query_split'],'training_labels':0,
                            'status':'global_parameters','test':summary(y[mask],raw_scores[method][mask],a['ids'][mask])})
        # More-label upper reference on same record-group split; training cost shown explicitly.
        if len(set(y[pool]))==2:
            model=LogisticRegression(C=10,max_iter=600,class_weight='balanced').fit(word[pool],y[pool])
            scores=model.predict_proba(word)[:,1];raw_scores['word_lr_fulltrain']=scores
            records.append({'qid':qid,'method':'word_lr_fulltrain','query_split':m['query_split'],'training_labels':len(pool),
                            'status':'trained','test':summary(y[mask],scores[mask],a['ids'][mask])})
        np.savez_compressed(out/f'Q{qid:03d}.npz',**raw_scores)
        (out/f'Q{qid:03d}_models.json').write_text(json.dumps(annotations,ensure_ascii=False,indent=2))
        print(json.dumps({'qid':qid,'seconds':round(time.perf_counter()-before,2)}),flush=True)
    (out/'analysis.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.root)
