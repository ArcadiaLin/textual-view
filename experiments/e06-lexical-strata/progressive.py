"""Progressive verification with fixed initial population-mass confidence bounds.

Later labels may be acquired in ANY score order: they update logical count bounds,
not a fresh IID interval. Thus no optional-stopping shortcut is taken. Known
positives provide precision slack; finding positives also reduces unresolved
positive-mass upper bounds. No known fact is subsequently discarded.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from metrics import buckets
from sampling import allocate,cp
from prepare import snapshot,sha


def execute(y,scores,budget,seed,strategy,recall=.95,precision=.95):
    rng=np.random.default_rng(seed);h,_=buckets(y,scores);groups=[np.flatnonzero(h==i)for i in sorted(set(h))]
    allocation=allocate([len(g)for g in groups],budget);known=set();states=[]
    for group,n in zip(groups,allocation):
        draws=rng.choice(group,int(n),replace=True);seen=set(draws.tolist());known|=seen
        lo,hi=cp(int(y[draws].sum()),int(n),.05/len(groups))
        states.append({'members':set(group.tolist()),'lo':len(group)*lo,'hi':len(group)*hi,'closed':False})
    initial=len(known);accepted=set();rejected=set();miss_upper=fp_upper=0.;trace=[]
    tie=rng.random(len(y));priority=rng.permutation(len(y))if strategy=='random'else np.lexsort((tie,-scores if strategy=='positive_first'else scores))
    cursor=0
    while True:
        positive_known=sum(int(y[i])for i in known)
        stats=[]
        for i,s in enumerate(states):
            seen=s['members']&known;k=sum(int(y[j])for j in seen);u=s['members']-known
            lo=max(s['lo'],k);hi=min(s['hi'],k+len(u))
            stats.append({'i':i,'unknown':u,'lo_total':lo,'hi_unknown_positive':max(0,hi-k),
                          'hi_unknown_false':max(0,len(u)-max(0,lo-k))})
        lower_total=sum(s['lo_total']for s in stats)
        for s in sorted(stats,key=lambda s:s['hi_unknown_positive']/max(len(s['unknown']),1)):
            i=s['i']
            if states[i]['closed']:continue
            if miss_upper+s['hi_unknown_positive']<=(1-recall)*lower_total:
                rejected|=s['unknown'];miss_upper+=s['hi_unknown_positive'];states[i]['closed']=True
        for s in sorted(stats,key=lambda s:s['hi_unknown_false']/max(len(s['unknown']),1)):
            i=s['i']
            if states[i]['closed']:continue
            # Final output contains these unverified accepts PLUS all known positives.
            if fp_upper+s['hi_unknown_false']<=(1-precision)*(positive_known+len(accepted)+len(s['unknown'])):
                accepted|=s['unknown'];fp_upper+=s['hi_unknown_false'];states[i]['closed']=True
        finished=known|accepted|rejected
        if len(finished)==len(y):break
        batch=[]
        while len(batch)<16 and cursor<len(priority):
            i=int(priority[cursor]);cursor+=1
            if i not in finished:batch.append(i)
        assert batch,'Unresolved rows must remain in the priority sequence'
        known.update(batch)
        if len(trace)<30:trace.append({'oracle_unique':len(known),'batch_positive':int(y[batch].sum()),'accepted':len(accepted),'rejected':len(rejected)})
    assert not known&accepted and not known&rejected
    missed=int(y[list(rejected)].sum())if rejected else 0;fp=int((1-y[list(accepted)]).sum())if accepted else 0
    output_positive=sum(int(y[i])for i in known)+len(accepted)
    return {'initial_audit_unique':initial,'oracle_unique':len(known),'saved':len(y)-len(known),
            'accepted':len(accepted),'rejected':len(rejected),'missed_positive':missed,'false_positive':fp,
            'recall':1-missed/y.sum()if y.sum()else None,'precision':1-fp/output_positive if output_positive else None,
            'trace':trace,'known_facts_preserved':True}


def run(root):
    out=root/'progressive';out.mkdir(exist_ok=False);snapshot(out);rows=[]
    for m in json.loads((root/'queries.json').read_text()):
        qid=m['qid'];a=dict(np.load(root/f'Q{qid:03d}'/'features.npz'));mask=a['split']=='test';y=a['y'][mask]
        extras=dict(np.load(root/'tricks'/f'Q{qid:03d}.npz'))
        methods={'char_anchor':a['X'][mask,m['features'].index('char_anchor')],
                 'query_direction':extras['query_direction'][mask],'augmented32':extras['augmented_lr_b32_s20261130'][mask]}
        for method,s in methods.items():
            for budget in [32,128]:
                for strategy in ['positive_first','negative_first','random']:
                    rows.append({'qid':qid,'method':method,'budget':budget,'strategy':strategy,'n':len(y),'profile_labels':32 if method=='augmented32'else 0,
                                 **execute(y,s,budget,20261130+qid,strategy)})
        print(json.dumps({'qid':qid,'phase':'progressive'}),flush=True)
    (out/'analysis.json').write_text(json.dumps(rows,indent=2))
    (out/'manifest.json').write_text(json.dumps({'batch':16,'precision':.95,'recall':.95,'initial_delta':.05,
        'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        'bounds':'Initial simultaneous fixed-population CP bounds; later adaptive labels update count constraints only. Guarantee is per fixed query/configuration.',
        'round':'additional exploratory controller, not an optimal policy'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
