"""Fixed-score strata and independent-main-stage cardinality replay.

No observed label is discarded as zero. All candidate regions remain represented.
Strict routing bounds use independent WITH-replacement audit draws and simultaneous
Clopper-Pearson intervals; estimator experiments use SRS without replacement.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import beta
from sklearn.isotonic import IsotonicRegression

from metrics import buckets
from prepare import snapshot,sha


def allocate(populations,budget,weights=None,minimum=2):
    populations=np.asarray(populations,dtype=int);budget=min(budget,int(populations.sum()))
    n=np.minimum(populations,minimum)
    if n.sum()>budget:
        raise ValueError('Merge strata or increase budget; do not silently omit regions')
    weights=populations.astype(float)if weights is None else np.asarray(weights,dtype=float)
    while n.sum()<budget:
        available=n<populations
        priority=np.where(available,weights/(n+1),-1.)
        n[np.argmax(priority)]+=1
    return n


def srs(groups,allocation,rng):
    return [rng.choice(group,int(n),replace=False)for group,n in zip(groups,allocation)]


def stratified_total(y,groups,samples):
    return float(sum(len(g)*np.mean(y[s])for g,s in zip(groups,samples)))


def cp(k,n,alpha):
    return (float(beta.ppf(alpha/2,k,n-k+1))if k else 0.,
            float(beta.ppf(1-alpha/2,k+1,n-k))if k<n else 1.)


def certified_routes(y,groups,budget,seed,recall=.95,precision=.95,delta=.05):
    rng=np.random.default_rng(seed);pop=np.array([len(g)for g in groups]);allocation=allocate(pop,budget)
    bounds=[];audited=set()
    for h,(g,n)in enumerate(zip(groups,allocation)):
        # With replacement is deliberate: exact binomial confidence for a fixed population rate.
        idx=rng.choice(g,int(n),replace=True);audited.update(idx.tolist());k=int(y[idx].sum());lo,hi=cp(k,int(n),delta/len(groups))
        bounds.append({'bucket':h,'n':len(g),'draws':int(n),'sample_positive':k,'lower':lo,'upper':hi})
    lower_total=sum(b['n']*b['lower']for b in bounds)
    reject=[];upper_missed=0
    for b in sorted(bounds,key=lambda b:b['upper']):
        candidate=b['n']*b['upper']
        if upper_missed+candidate<=(1-recall)*lower_total:
            reject.append(b['bucket']);upper_missed+=candidate
    accept=[b['bucket']for b in bounds if b['lower']>=precision and b['bucket']not in reject]
    rejected=np.concatenate([groups[h]for h in reject])if reject else np.array([],dtype=int)
    accepted=np.concatenate([groups[h]for h in accept])if accept else np.array([],dtype=int)
    finished=set(rejected.tolist())|set(accepted.tolist())|audited
    # Everything unresolved is oracle-verified, auditing is execution work and is reused.
    additional=len(y)-len(finished);logical_unique=len(audited)+additional
    return {'budget_draws':int(allocation.sum()),'audit_unique':len(audited),'lower_total':lower_total,
            'accepted':len(accepted),'rejected':len(rejected),'additional_oracle':additional,
            'total_unique_oracle':logical_unique,'saved_vs_full':len(y)-logical_unique,
            'missed_positive':int(y[rejected].sum()),'accepted_false_positive':int((1-y[accepted]).sum()),
            'actual_recall':1-float(y[rejected].sum()/y.sum())if y.sum()else None,
            'simultaneous_intervals':bounds,'assumptions':'fixed-score buckets; fixed budget; stable reference labels; fresh binomial audit; conservative bucket-wise bounds'}


def run(root,repetitions=200):
    out=root/'sampling';out.mkdir(exist_ok=False);snapshot(out);results=[];routes=[];start=time.perf_counter()
    metas=json.loads((root/'queries.json').read_text())
    for meta in metas:
        qid=meta['qid'];a=dict(np.load(root/f'Q{qid:03d}'/'features.npz'));mask=a['split']=='test';y=a['y'][mask];n=len(y);truth=int(y.sum())
        raw={name:a['X'][mask,meta['features'].index(name)]for name in ['bm25_k1.2_b0.5','anchor_bm25_k1.2','char_anchor','length_log']}
        extra=dict(np.load(root/'tricks'/f'Q{qid:03d}.npz'))
        for name in ['query_direction','group_coverage','local_window','augmented_lr_b32_s20261130','augmented_lr_b128_s20261130']:
            raw[name]=extra[name][mask]
        for budget in [32,64,128]:
            draws=[]
            for rep in range(repetitions):
                rng=np.random.default_rng(20261130+qid*100000+rep)
                idx=rng.choice(n,min(budget,n),replace=False);draws.append(n*float(y[idx].mean()))
            error=np.array(draws)-truth
            results.append({'qid':qid,'method':'uniform','budget':budget,'n':n,'truth':truth,'rmse':float(np.sqrt(np.mean(error**2))),
                            'bias':float(error.mean()),'zero_estimates':int((np.array(draws)==0).sum()),'repetitions':repetitions,'profile_labels':0})
        for name,scores in raw.items():
            h,_=buckets(y,scores);groups=[np.flatnonzero(h==i)for i in sorted(set(h))];pop=np.array([len(g)for g in groups])
            for budget in [32,64,128]:
                for strategy in ['proportional','equal','two_stage','isotonic_difference']:
                    estimates=[];unique=[]
                    for rep in range(repetitions):
                        rng=np.random.default_rng(20261130+qid*100000+rep)
                        if strategy in ['proportional','equal']:
                            allocation=allocate(pop,budget,None if strategy=='proportional'else np.ones(len(pop)))
                            samples=srs(groups,allocation,rng);estimate=stratified_total(y,groups,samples);used=np.concatenate(samples)
                        else:
                            pilot_allocation=allocate(pop,budget//2,np.ones(len(pop)))
                            pilot=srs(groups,pilot_allocation,rng);p=np.array([(y[s].sum()+.5)/(len(s)+1)for s in pilot])
                            if strategy=='two_stage':
                                weights=pop*np.sqrt(p*(1-p));main_allocation=allocate(pop,budget-int(pilot_allocation.sum()),weights)
                                samples=srs(groups,main_allocation,rng);estimate=stratified_total(y,groups,samples)
                            else:
                                train=np.concatenate(pilot)
                                model=IsotonicRegression(out_of_bounds='clip').fit(scores[train],y[train])
                                predictor=model.predict(scores)
                                main_allocation=allocate(pop,budget-int(pilot_allocation.sum()),None)
                                samples=srs(groups,main_allocation,rng)
                                estimate=float(predictor.sum()+sum(len(g)*np.mean(y[s]-predictor[s])for g,s in zip(groups,samples)))
                            used=np.concatenate(pilot+samples)
                        estimates.append(estimate);unique.append(len(set(used.tolist())))
                    error=np.array(estimates)-truth
                    profile=32 if '_b32_'in name else 128 if '_b128_'in name else 0
                    results.append({'qid':qid,'method':name,'strategy':strategy,'budget':budget,'n':n,'truth':truth,
                        'rmse':float(np.sqrt(np.mean(error**2))),'bias':float(error.mean()),'zero_estimates':int((np.array(estimates)==0).sum()),
                        'repetitions':repetitions,'profile_labels':profile,'mean_unique_audit_labels':float(np.mean(unique)),'buckets':len(groups)})
            for budget in [32,128,512]:
                routes.append({'qid':qid,'method':name,'profile_labels':32 if '_b32_'in name else 128 if '_b128_'in name else 0,
                               **certified_routes(y,groups,min(budget,n),20261130+qid)})
        print(json.dumps({'qid':qid,'elapsed_seconds':round(time.perf_counter()-start,1)}),flush=True)
    (out/'analysis.json').write_text(json.dumps(results,indent=2));(out/'routes.json').write_text(json.dumps(routes,indent=2))
    (out/'manifest.json').write_text(json.dumps({'repetitions':repetitions,'seed':20261130,'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        'seconds':time.perf_counter()-start,'estimator':'independent main sample; no oracle variance allocation; fixed-label Monte Carlo',
        'quality':'test record population, profile labels came from separate train groups; routing labels reused in final verification'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--repetitions',type=int,default=200);a=p.parse_args();run(a.root,a.repetitions)
