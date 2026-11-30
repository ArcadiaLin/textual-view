"""Correct progressive routing: audit labels are final facts, route ONLY unknowns.

Supersedes sampling/routes.json for execution metrics. Original whole-bucket
routing remains preserved, including its overly coarse treatment of known rows.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from metrics import buckets
from sampling import allocate,cp
from prepare import snapshot,sha


def route(y,groups,budget,seed,recall=.95,precision=.95,delta=.05):
    rng=np.random.default_rng(seed);pop=np.array([len(g)for g in groups]);allocation=allocate(pop,budget)
    states=[];known=set()
    for h,(g,n)in enumerate(zip(groups,allocation)):
        draws=rng.choice(g,int(n),replace=True);observed=set(draws.tolist());known|=observed
        unique_positive=int(y[list(observed)].sum());unknown=np.array([i for i in g if i not in observed],dtype=int)
        lo,hi=cp(int(y[draws].sum()),int(n),delta/len(groups))
        lower=max(len(g)*lo,unique_positive);upper=min(len(g)*hi,unique_positive+len(unknown))
        states.append({'bucket':h,'n':len(g),'draws':int(n),'known_positive':unique_positive,'unknown':unknown,
                       'lower_total':lower,'upper_total':upper,'upper_unknown_positive':max(0,upper-unique_positive),
                       'lower_unknown_positive':max(0,lower-unique_positive)})
    lower_total=sum(s['lower_total']for s in states);reject=[];missed_upper=0
    for s in sorted(states,key=lambda s:s['upper_unknown_positive']/max(len(s['unknown']),1)):
        if missed_upper+s['upper_unknown_positive']<=(1-recall)*lower_total:
            reject.append(s['bucket']);missed_upper+=s['upper_unknown_positive']
    accept=[s['bucket']for s in states if s['bucket']not in reject and len(s['unknown'])and s['lower_unknown_positive']/len(s['unknown'])>=precision]
    rejected=set(i for h in reject for i in states[h]['unknown'].tolist());accepted=set(i for h in accept for i in states[h]['unknown'].tolist())
    assert not known&rejected and not known&accepted
    remaining=set(range(len(y)))-known-rejected-accepted
    positives=sorted(i for i in known|remaining if y[i])
    output=set(positives)|accepted
    missed=int(y[list(rejected)].sum())if rejected else 0
    fp=int((1-y[list(accepted)]).sum())if accepted else 0
    return {'budget_draws':int(allocation.sum()),'audit_unique':len(known),'n':len(y),'positive':int(y.sum()),'lower_total':lower_total,
            'accepted_unknown':len(accepted),'rejected_unknown':len(rejected),'additional_oracle':len(remaining),
            'total_unique_oracle':len(known)+len(remaining),'saved_vs_full':len(accepted)+len(rejected),
            'missed_positive':missed,'accepted_false_positive':fp,
            'actual_recall':1-missed/y.sum()if y.sum()else None,'actual_precision':(len(output)-fp)/len(output)if output else None,
            'known_positives_preserved':True,'simultaneous_intervals':[{k:v for k,v in s.items()if k!='unknown'}for s in states]}


def run(root):
    out=root/'routing-reuse';out.mkdir(exist_ok=False);snapshot(out);rows=[]
    for m in json.loads((root/'queries.json').read_text()):
        qid=m['qid'];a=dict(np.load(root/f'Q{qid:03d}'/'features.npz'));mask=a['split']=='test';y=a['y'][mask]
        scores={k:a['X'][mask,m['features'].index(k)]for k in ['bm25_k1.2_b0.5','anchor_bm25_k1.2','char_anchor','length_log']}
        extra=dict(np.load(root/'tricks'/f'Q{qid:03d}.npz'))
        scores.update({k:extra[k][mask]for k in ['query_direction','group_coverage','local_window','augmented_lr_b32_s20261130','augmented_lr_b128_s20261130']})
        for name,s in scores.items():
            h,_=buckets(y,s);groups=[np.flatnonzero(h==i)for i in sorted(set(h))]
            for budget in [32,128,512]:
                rows.append({'qid':qid,'method':name,'profile_labels':32 if '_b32_'in name else 128 if '_b128_'in name else 0,
                             **route(y,groups,min(budget,len(y)),20261130+qid)})
    (out/'analysis.json').write_text(json.dumps(rows,indent=2))
    (out/'manifest.json').write_text(json.dumps({'supersedes':'sampling/routes.json (whole-bucket routing)',
        'precision':.95,'recall':.95,'failure_probability':.05,'audit':'with replacement; unique labels reused',
        'validity':'per fixed configuration/query relative to fixed reference; no joint coverage across all settings',
        'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')}},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
