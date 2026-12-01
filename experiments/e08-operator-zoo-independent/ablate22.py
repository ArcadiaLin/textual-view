"""Matched single-proxy D control: same C, CAL rows, risk model and 9B budget."""
from pathlib import Path
import json

import joblib

import lab
from policy22 import plan


def main():
    if not lab.ISOLATED:return lab.sandbox([],script='ablate22.py')
    root=Path('/work')
    policy=json.loads((root/'policy22.json').read_text())
    estimator=joblib.load(root/f"lexical-C{policy['C']}.joblib")
    base={r['id']:r['verdict'] for r in lab.jsonl(root/'baseline.predictions.jsonl')}
    cal=[]
    for qid in lab.CFG['operator22']['development_queries']:
        ys={r['id']:r['label'] for r in lab.jsonl(f'/inputs/Q{qid:03d}-cal.labels.jsonl')}
        cal.extend(dict(r,y=ys[r['id']]) for r in lab.jsonl(f'/inputs/Q{qid:03d}-cal.jsonl'))
    lp=estimator.predict([r['prompt'] for r in cal])
    cells={}
    for r,l in zip(cal,lp):
        for key in [f"query:{r['qid']}:{int(l)}:0",f"joint:{int(l)}:0",f"lex:{int(l)}",'global']:cells.setdefault(key,[]).append(r)
    profile={}
    for key,rr in cells.items():
        n=len(rr);groups=len({g for r in rr for g in r['groups']})
        profile[key]={'n':n,'groups':groups,'eligible':groups>=30,'P_positive':(sum(r['y'] for r in rr)+1)/(n+2),'P_9B_error':(sum(base[r['id']]!=r['y'] for r in rr)+1)/(n+2)}
    lab.dump(root/'policy22-single.json',{'C':policy['C'],'profile':profile,'threshold':1.0,'fraction':.25,'proxy':'single lexical; dummy second-proxy feature is an explicit constant, no BGE call','learned_on':'same D-fit/CAL as joint policy','labels_required_at_runtime':False})
    # Exactly one matched full strategy control, leaving the configuration cap at 12.
    public=[];ys={}
    for qid in lab.CFG['operator22']['development_queries']:
        public.extend(lab.jsonl(f'/inputs/Q{qid:03d}-select.jsonl'))
        ys.update({r['id']:r['label'] for r in lab.jsonl(f'/inputs/Q{qid:03d}-select.labels.jsonl')})
    lp=estimator.predict([r['prompt'] for r in public])
    bge={r['id']:r for r in lab.jsonl(root/'bge22.scores.jsonl')}
    constant={r['id']:{'score':0.0} for r in public}
    cpu=plan(public,lp,constant,profile,1.0,.25)
    joint=plan(public,lp,bge,policy['profile'],policy['threshold'],.25)
    out={}
    for name,decisions in [('single_lexical',cpu),('lexical_BGE',joint)]:
        predicted=[base[r['id']] if d['route_9B'] else d['prediction'] for r,d in zip(public,decisions)]
        out[name]={'calls_9B':sum(d['route_9B'] for d in decisions),'FP':sum(p==1 and ys[r['id']]==0 for r,p in zip(public,predicted)),'FN':sum(p==0 and ys[r['id']]==1 for r,p in zip(public,predicted))}
    result={'stage':'D-only matched control quality replay, not timing','C':policy['C'],'fraction':.25,'same_training_calibration_rows':True,'results':out,'route_identity_mismatches':sum(a['route_9B']!=b['route_9B'] for a,b in zip(cpu,joint)),'select_BGE_positive_count':sum(bge[r['id']]['score']>=policy['threshold'] for r in public),'limits':['No cost-savings claim from replay.','A constant second-proxy output cannot demonstrate useful heterogeneous disagreement on SELECT.','CAL cells can still differ because the second proxy has one positive there; do not assume independent errors.']}
    lab.dump(root/'operator22-single-proxy-control.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
