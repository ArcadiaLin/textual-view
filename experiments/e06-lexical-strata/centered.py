"""Count the rare side, center importance weights, and expose SNIS bias.

Additional exploration motivated by observed HH variance on dense positives.
Pilot costs are included; no test-population labels enter proposals before drawn.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from prepare import snapshot,sha


def run(root):
    out=root/'centered';out.mkdir(exist_ok=False);snapshot(out);rows=[]
    for m in json.loads((root/'queries.json').read_text()):
        qid=m['qid'];a=dict(np.load(root/f'Q{qid:03d}'/'features.npz'));mask=a['split']=='test';y=a['y'][mask].astype(float);n=len(y);truth=y.sum()
        extras=dict(np.load(root/'tricks'/f'Q{qid:03d}.npz'))
        methods={k:a['X'][mask,m['features'].index(k)]for k in ['bm25_k1.2_b0.5','anchor_bm25_k1.2','char_anchor','length_log']}
        methods.update({k:extras[k][mask]for k in ['query_direction','augmented_lr_b32_s20261130']})
        for method,s in methods.items():
            rank=rankdata(s)/n
            for power in [1,4]:
                q=.2/n+.8*rank**power/np.sum(rank**power)
                reversed_rank=1-rank+1/n;qn=.2/n+.8*reversed_rank**power/np.sum(reversed_rank**power)
                for strategy in ['centered','rare_side','self_normalized']:
                    estimates=[];unique=[]
                    for rep in range(200):
                        rng=np.random.default_rng(20261130+qid*10000+rep)
                        if strategy=='self_normalized':
                            idx=rng.choice(n,64,replace=True,p=q);estimate=n*np.sum(y[idx]/q[idx])/np.sum(1/q[idx]);used=idx
                        else:
                            pilot=rng.choice(n,16,replace=False);mean=float(y[pilot].mean())
                            proposal=qn if strategy=='rare_side'and mean>.5 else q
                            idx=rng.choice(n,48,replace=True,p=proposal)
                            base=float(mean>.5)if strategy=='rare_side'else mean
                            estimate=n*base+float(np.mean((y[idx]-base)/proposal[idx]));used=np.concatenate([pilot,idx])
                        estimates.append(estimate);unique.append(len(set(used.tolist())))
                    error=np.array(estimates)-truth
                    rows.append({'qid':qid,'method':method,'power':power,'strategy':strategy,'budget':64,'truth':int(truth),'n':n,
                                 'query_split':m['query_split'],'rmse':float(np.sqrt(np.mean(error**2))),'bias':float(error.mean()),
                                 'mean_unique_labels':float(np.mean(unique)),'profile_labels':32 if '_b32_'in method else 0,
                                 'design_unbiased':strategy!='self_normalized','repetitions':200})
    (out/'analysis.json').write_text(json.dumps(rows,indent=2))
    (out/'manifest.json').write_text(json.dumps({'pilot':16,'main':48,'budget':64,'repetitions':200,'mixture':.2,
        'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        'quality':'fixed-score transductive population; independent main after pilot; SNIS is biased finite-sample; reused holdout exploration'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
