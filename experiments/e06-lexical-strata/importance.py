"""Defensive rank-biased importance sampling; exact design variance is diagnostic.

Proposal uses scores only. Labels enter the estimator and retrospective variance,
never the proposal. Distinguish finite-Monte-Carlo zeros from true zero variance.
"""
import argparse
import json
from pathlib import Path
from scipy.stats import rankdata
import numpy as np
from metrics import hashed
from prepare import snapshot,sha


def run(root):
    out=root/'importance';out.mkdir(exist_ok=False);snapshot(out);rows=[]
    for m in json.loads((root/'queries.json').read_text()):
        qid=m['qid'];a=dict(np.load(root/f'Q{qid:03d}'/'features.npz'));mask=a['split']=='test';y=a['y'][mask].astype(float);n=len(y);truth=float(y.sum())
        extras=dict(np.load(root/'tricks'/f'Q{qid:03d}.npz'))
        methods={k:a['X'][mask,m['features'].index(k)]for k in ['bm25_k1.2_b0.5','anchor_bm25_k1.2','char_anchor','length_log']}
        methods.update({k:extras[k][mask]for k in ['query_direction','group_coverage','local_window','augmented_lr_b32_s20261130','augmented_lr_b128_s20261130']})
        for name,s in methods.items():
            ranks=rankdata(s,method='average')/n
            for power in [1,4,16]:
                tilted=ranks**power;proposal=.2/n+.8*tilted/tilted.sum()
                assert np.isclose(proposal.sum(),1)and min(proposal)>0
                for budget in [32,64,128]:
                    rng=np.random.default_rng(20261130+qid*10000+power*100+budget)
                    draws=rng.choice(n,(200,budget),replace=True,p=proposal)
                    estimates=np.mean(y[draws]/proposal[draws],axis=1)
                    variance=max(0.,float(np.sum(y/proposal)-truth**2)/budget)
                    uniform_variance=n*n*(1-budget/n)*float(np.var(y,ddof=1))/budget
                    rows.append({'qid':qid,'method':name,'power':power,'budget':budget,'truth':int(truth),'n':n,
                        'design_variance':variance,'uniform_srs_variance':uniform_variance,
                        'variance_ratio':variance/uniform_variance if uniform_variance>0 else None,
                        'mc_rmse':float(np.sqrt(np.mean((estimates-truth)**2))),'zero_estimates':int((estimates==0).sum()),
                        'max_inverse_probability':float(1/min(proposal)),'query_split':m['query_split'],
                        'profile_labels':32 if '_b32_'in name else 128 if '_b128_'in name else 0})
    (out/'analysis.json').write_text(json.dumps(rows,indent=2))
    (out/'manifest.json').write_text(json.dumps({'uniform_mixture':.2,'powers':[1,4,16],'repetitions':200,
        'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        'note':'Exact design variance uses full labels for evaluation ONLY. Proposal ignores labels. Profile cost is separate.'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
