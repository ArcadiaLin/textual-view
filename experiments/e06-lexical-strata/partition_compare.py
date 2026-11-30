"""Calibration granularity control: one global bucket vs binary vs score strata.

Same progressive verifier and confidence targets; partition input is changed,
so acquisition follows that partition's fixed score order (an explicit tradeoff).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from progressive import execute
from prepare import snapshot,sha


def run(root):
    out=root/'partition-compare';out.mkdir(exist_ok=False);snapshot(out);rows=[]
    for m in json.loads((root/'queries.json').read_text()):
        qid=m['qid'];a=dict(np.load(root/f'Q{qid:03d}'/'features.npz'));mask=a['split']=='test';y=a['y'][mask]
        extra=dict(np.load(root/'tricks'/f'Q{qid:03d}.npz'));score=extra['query_direction'][mask]
        variants={'global':np.zeros(len(y)),'binary_top20':(score>=np.quantile(score,.8)).astype(float),'original_score':score}
        for name,s in variants.items():
            for budget in [32,128]:
                rows.append({'qid':qid,'partition':name,'budget':budget,'n':len(y),
                             **execute(y,s,budget,20261130+qid,'positive_first')})
    (out/'analysis.json').write_text(json.dumps(rows,indent=2))
    (out/'manifest.json').write_text(json.dumps({'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
        'targets':'precision .95, recall .95, fixed initial delta .05 per configuration',
        'note':'Global bucket is a required weak baseline; no lexical feature cost. Reused heldout record population.'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
