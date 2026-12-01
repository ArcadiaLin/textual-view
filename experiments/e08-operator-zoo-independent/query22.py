"""Export label-free CAL policy, replay it with independent per-query budgets."""
from pathlib import Path
import json

import joblib

import lab
from policy22 import plan
from uncertainty import paired_intervals


def main():
    if not lab.ISOLATED:return lab.sandbox([],script='query22.py')
    root=Path('/work')
    old=json.loads((root/'operator22-cheap-D-report.json').read_text())
    policy={'C':old['C'],'threshold':old['chosen_BGE_threshold'],'profile':old['profile'],'fractions':lab.CFG['operator22']['review_fractions'],'scope':'each query independently','learned_on':'D-fit lexical training, D-cal threshold/profile fitting','labels_required_at_runtime':False,'model_name':lab.CFG['primary_model']['name'],'model_path':lab.CFG['primary_model']['path'],'structured_outputs':lab.CFG['development_format_refinement']['baseline_format'],'policy_code_sha256':lab.sha(lab.EXP/'policy22.py'),'source_protocol_sha256':lab.sha(lab.EXP/'protocol.json')}
    # Export before reading SELECT labels. Exported artifact contains no row labels.
    lab.dump(root/'policy22.json',policy)
    estimator=joblib.load(root/f"lexical-C{policy['C']}.joblib")
    rows=[]
    ys={}
    for q in lab.CFG['operator22']['development_queries']:
        rows.extend(lab.jsonl(f'/inputs/Q{q:03d}-select.jsonl'))
        ys.update({r['id']:r['label'] for r in lab.jsonl(f'/inputs/Q{q:03d}-select.labels.jsonl')})
    lexical=estimator.predict([r['prompt'] for r in rows])
    scores={r['id']:r for r in lab.jsonl(root/'bge22.scores.jsonl')}
    baseline={r['id']:r['verdict'] for r in lab.jsonl(root/'baseline.predictions.jsonl')}
    reports=[]
    for f in policy['fractions']:
        decisions=plan(rows,lexical,scores,policy['profile'],policy['threshold'],f)
        outputs=[baseline[r['id']] if d['route_9B'] else d['prediction'] for r,d in zip(rows,decisions)]
        each={}
        for qid in sorted({r['qid'] for r in rows}):
            ii=[i for i,r in enumerate(rows) if r['qid']==qid]
            y=[ys[rows[i]['id']] for i in ii]
            c=[outputs[i] for i in ii]
            b=[baseline[rows[i]['id']] for i in ii]
            each[str(qid)]={'n':len(ii),'calls':sum(decisions[i]['route_9B'] for i in ii),'FP':sum(v==1 and z==0 for v,z in zip(c,y)),'FN':sum(v==0 and z==1 for v,z in zip(c,y)),'uncertainty':paired_intervals([rows[i]['groups'] for i in ii],y,b,c)}
        reports.append({'fraction':f,'9B_calls':sum(d['route_9B'] for d in decisions),'constant_output':len(set(outputs))==1,'FP':sum(c==1 and ys[r['id']]==0 for r,c in zip(rows,outputs)),'FN':sum(c==0 and ys[r['id']]==1 for r,c in zip(rows,outputs)),'per_query':each,'uncertainty':paired_intervals([r['groups'] for r in rows],[ys[r['id']] for r in rows],[baseline[r['id']] for r in rows],outputs),'timing':'quality replay only; not a timing measurement'})
    lab.dump(root/'operator22-per-query-D-report.json',{'stage':'D-only','policy_sha256':lab.sha(root/'policy22.json'),'change':'Earlier pooled allocation retained as a diagnostic; deployable policy budgets each task separately. Same data, labels, weights, thresholds and cap.','regimes':reports})
    print(json.dumps({'policy_exported':True,'regimes':[{k:r[k] for k in ['fraction','9B_calls','FP','FN']} for r in reports]}))


if __name__=='__main__':main()
