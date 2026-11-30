"""Small adapter to SemStats' weighted-group interface; upstream stays untouched.

Input scores can come from BM25, TF-IDF, rules or a fitted proxy. Scores define
partitions ONLY. No region is declared false, and scores are not probabilities.
"""
import numpy as np
from metrics import buckets
from sampling import allocate


def make_plan(scores,budget,seed=20261130):
    scores=np.asarray(scores,dtype=float)
    if not len(scores)or not np.isfinite(scores).all():
        raise ValueError('Nonempty finite score vector required')
    labels,_=buckets(np.zeros(len(scores),dtype=int),scores)
    members=[np.flatnonzero(labels==h)for h in sorted(set(labels))]
    # If budget cannot cover every stratum, coarsen instead of dropping a region.
    if budget<2*len(members):
        members=[np.arange(len(scores))]
    allocations=allocate([len(g)for g in members],budget)
    rng=np.random.default_rng(seed);groups=[]
    for members_h,n in zip(members,allocations):
        sampled=rng.choice(members_h,int(n),replace=False)
        groups.append({'rows':sampled.tolist(),'w':[len(members_h)/int(n)]*int(n),
                       'population':len(members_h),'members':members_h.tolist()})
    assert sum(g['population']for g in groups)==len(scores)
    return groups,set(range(len(scores)))


def estimate(groups,verdicts):
    """Equivalent to upstream sample.extrapolate(groups, contributions)."""
    return sum(sum(w*verdicts[row]for row,w in zip(g['rows'],g['w']))for g in groups)
