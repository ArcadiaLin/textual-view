"""Tie-aware ranking diagnostics; empirical cutoffs are NOT deployed guarantees."""
import hashlib
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

FRACTIONS=[.01,.05,.1,.2,.5,.8,.9]


def hashed(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:16],16)


def order(scores,ids,seed=20261130):
    tie=np.array([hashed(f'{seed}:{x}')for x in ids],dtype=np.uint64)
    return np.lexsort((tie,-np.asarray(scores)))


def summary(y,scores,ids):
    y=np.asarray(y,dtype=int);scores=np.asarray(scores,dtype=float)
    n=len(y);pos=int(y.sum());idx=order(scores,ids)
    cumulative=np.cumsum(y[idx]);curves={}
    for f in FRACTIONS:
        k=max(1,int(np.ceil(f*n)));boundary=scores[idx[k-1]]
        greater=scores>boundary;equal=scores==boundary
        expected=float(y[greater].sum()+((k-greater.sum())/equal.sum())*y[equal].sum())
        curves[str(f)]={'retained':k,'recall':float(cumulative[k-1]/pos)if pos else None,
                        'tie_expected_recall':expected/pos if pos else None,'positive_kept':int(cumulative[k-1]),
                        'precision':float(cumulative[k-1]/k),'cutoff':float(boundary),'boundary_tie_population':int(equal.sum())}
    needed={str(target):float((np.searchsorted(cumulative,target*pos)+1)/n)if pos else None for target in [.95,.99]}
    return {'n':n,'positive':pos,'prevalence':pos/n,'auc':float(roc_auc_score(y,scores))if 0<pos<n else None,
            'ap':float(average_precision_score(y,scores))if pos else None,'curves':curves,'oracle_retention':needed,
            'zero_population':int((scores==0).sum()),'zero_positives':int(y[scores==0].sum()),'unique_scores':len(np.unique(scores))}


def buckets(y,scores):
    """Zero is an atomic bucket; quantile cuts on nonzero score VALUES preserve ties."""
    y=np.asarray(y);scores=np.asarray(scores)
    labels=np.full(len(y),-1)
    labels[scores==0]=0
    nonzero=scores[scores!=0]
    cuts=np.unique(np.quantile(nonzero,[.5,.8,.95,.99]))if len(nonzero)else np.array([])
    labels[scores!=0]=np.searchsorted(cuts,scores[scores!=0],side='left')+1
    rows=[]
    for h in sorted(set(labels)):
        mask=labels==h
        rows.append({'bucket':int(h),'n':int(mask.sum()),'positive':int(y[mask].sum()),
                     'rate':float(y[mask].mean()),'score_min':float(scores[mask].min()),'score_max':float(scores[mask].max())})
    return labels,rows
