"""Entity-weighted bootstrap; shared entities are resampled together."""
import numpy as np


def paired_intervals(groups, gold, baseline, candidate, seed=20261130, repetitions=2000, alpha=.05/22):
    entities=sorted({g for gs in groups for g in gs})
    index={g:i for i,g in enumerate(entities)}
    bindings=[tuple(index[g] for g in gs) for gs in groups]
    bound=np.full((len(bindings),max(map(len,bindings))),-1,dtype=int)
    for i,ids in enumerate(bindings):bound[i,:len(ids)]=ids
    y=np.asarray(gold);b=np.asarray(baseline);c=np.asarray(candidate)
    scenarios=[(1,1),(1,5),(5,1)]
    diffs=[]
    for fp,fn in scenarios:
        bl=(fp*((b==1)&(y==0))+fn*((b==0)&(y==1)))/max(fp,fn)
        cl=(fp*((c==1)&(y==0))+fn*((c==0)&(y==1)))/max(fp,fn)
        diffs.append(cl-bl)
    rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(repetitions):
        count=rng.multinomial(len(entities),np.full(len(entities),1/len(entities)))
        # Filter identities have one binding, self-join pairs two, retaining dependence.
        w=np.prod(np.append(count,1)[bound],axis=1,dtype=float)
        if w.sum()>0:
            samples.append([float(np.dot(w,d)/w.sum()) for d in diffs])
    arr=np.asarray(samples)
    return {'groups':len(entities),'valid_bootstrap_samples':len(arr),'intervals':[{'weights':[fp,fn],'point':float(d.mean()),'descriptive_95':[float(v) for v in np.quantile(arr[:,j],[.025,.975])],'one_sided_family_upper':float(np.quantile(arr[:,j],1-alpha))} for j,((fp,fn),d) in enumerate(zip(scenarios,diffs))], 'meets_entity_count_floor':len(entities)>=20,'scope':'entity bootstrap conditional on fitted policy; model fitting and CAL uncertainty not included; this is not a noninferiority certificate'}
