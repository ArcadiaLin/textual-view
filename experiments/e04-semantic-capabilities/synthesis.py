"""Cross-experiment accounting and exploratory policy replay with explicit scope."""
import argparse
import collections
import json
from pathlib import Path

from analyze import read_run,usage
from api import sha
from metrics import summary,hard_summary


def main(root):
    base=json.loads((root/'analysis.json').read_text());follow=json.loads((root/'followups.json').read_text())
    tasks={t['task_id']:t for t in json.loads((root/'tasks.json').read_text())}
    _,rows,_=read_run(root,'decision-base');dm={r['metadata']['task_id']:r for r in rows.values()}
    offsets={(r['query_id'],r['mode']):r['minimum']for r in base['cost']['single_primitive_offset_checks']if r['constant']}
    def cost(key,mode='noul_aligned'):
        return usage(dm[key])['input']-offsets[tasks[key]['query_id'],mode]
    # One global native-confidence threshold chosen on development predicates only.
    gate=[]
    dev=[k for k,t in tasks.items()if t['split']=='development']
    verification=[k for k,t in tasks.items()if t['split']=='verification']
    def cp(k):return dm[k]['parsed']['binary_choice_forward']['opt_00']
    for target in [.01,.05,.1]:
        candidates=[]
        for theta in [.5,.6,.7,.8,.9,.95,.99]:
            accepted=[k for k in dev if max(cp(k),1-cp(k))>=theta]
            errors=sum((cp(k)>=.5)!=tasks[k]['label_qwen']for k in accepted)
            if accepted and errors/len(accepted)<=target:candidates.append(theta)
        chosen=min(candidates)if candidates else 1.01
        for split,keys in [('development',dev),('verification',verification)]:
            fallback=[k for k in keys if max(cp(k),1-cp(k))<chosen]
            fallback_set=set(fallback)
            pred=[dm[k]['parsed']['noul_aligned']if k in fallback_set else cp(k)for k in keys]
            baseline=sum(cost(k)for k in keys)
            total=sum(cost(k,'binary_choice_forward')for k in keys)+sum(cost(k)for k in fallback)
            gate.append({'target_development_empirical_error':target,'threshold':chosen,'split':split,
                         'fallback':len(fallback),'tasks':len(keys),'quality':summary(pred,[tasks[k]['label_qwen']for k in keys]),
                         'modeled_input':total,'noul_baseline_input':baseline,'input_saving':baseline-total,
                         'note':'post-hoc exploratory replay; thresholds use development only, but policy design followed initial observations; no population risk guarantee'})
    # Adaptive candidate enumeration: keep each selected identity and price each revisit.
    enums=[]
    states_path=root/'choice-enumeration/state.json'
    if states_path.exists():
        groups=json.loads(states_path.read_text());calls=collections.defaultdict(list)
        for folder in sorted((root/'choice-enumeration').glob('round-*')):
            _,good,_=read_run(folder.parent,folder.name)
            for row in good.values():calls[row['metadata']['group_id']].append(row)
        for q in [0,7,30,49]:
            gs=[g for g in groups if g['item']['metadata']['query_id']==q]
            keys=sorted({k for g in gs for k in g['selected']+list(g['item']['metadata']['mapping'].values())})
            selected={k for g in gs for k in g['selected']}
            cs=[r for g in gs for r in calls[g['group_id']]]
            c=sum(usage(r)['input']for r in cs)
            baseline=sum(cost(k)for k in keys)
            raw=[float(k in selected)for k in keys]
            verified=[dm[k]['parsed']['noul_aligned']if k in selected else 0. for k in keys]
            enums.append({'query_id':q,'groups':len(gs),'tasks':len(keys),'selected':len(selected),'actual_choice_calls':len(cs),
                          'choice_input':c,'pointwise_noul_input_inferred':baseline,
                          'quality_unverified':hard_summary(raw,[tasks[k]['label_qwen']for k in keys]),
                          'quality_with_replayed_noul_verification':summary(verified,[tasks[k]['label_qwen']for k in keys]),
                          'choice_plus_replayed_verification_input':c+sum(cost(k)for k in selected),
                          'errors_in_adaptive_loop':sum('error'in g for g in gs)})
    binder=[]
    _,good,_=read_run(root,'aggregate-binder-v2')
    for q in [63,64,67,87]:
        rs=[r for r in good.values()if r['metadata']['query_id']==q]
        binder.append({'query_id':q,'blocks':len(rs),'false_negative_blocks':sum(bool(r['metadata']['reference_any'])and r['parsed']['exists']<.5 for r in rs),
                       'false_positive_blocks':sum(not r['metadata']['reference_any']and r['parsed']['exists']>=.5 for r in rs)})
    ledger=[]
    for path in sorted(root.rglob('responses.jsonl')):
        rs=[json.loads(s)for s in path.read_text().splitlines()]
        known=[usage(r)for r in rs]
        is_cloud='decision'in str(path.parent.name)or path.parent.name in ['role-states','material-ablation','aggregate-screen','aggregate-binder-v2','calls']or'choice-enumeration'in str(path)
        ledger.append({'path':str(path.relative_to(root)),'attempts':len(rs),'errors':sum('error_type'in r for r in rs),
                       'known_input':sum(u['input']or 0 for u in known),'known_output':sum(u['output']or 0 for u in known),
                       'unknown_usage':sum(u['input']is None for u in known),
                       'backend':'Gemini Decision'if is_cloud else ('embedding'if path.parent.name=='embedding'else'local LLM'),
                       'trace_sha256':sha(path)})
    result={'choice_noul_cascade_replays':gate,'choice_enumeration':enums,'aggregate_binder_followup':binder,
            'ledger':ledger,'http_attempts_total':sum(r['attempts']for r in ledger),'http_failures_total':sum(r['errors']for r in ledger),
            'paid_DM_list_price_known_usage_scenario_usd':sum(r['known_input']for r in ledger if r['backend']=='Gemini Decision')*.1/1e6,
            'actual_account_charge':None,'price_source':'https://aistudio.google.com/docs/models/gemini-decision-1#pricing',
            'source_sha256':sha(__file__),'interpretation':'All staged savings are modeled replays. Full diagnostic measurement costs are retained in this ledger; no free preprocessing or missing failures.'}
    (root/'synthesis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'attempts':result['http_attempts_total'],'failures':result['http_failures_total'],'DM_paid_scenario':result['paid_DM_list_price_known_usage_scenario_usd'],
                      'enumeration':[{k:v for k,v in r.items()if not k.startswith('quality')}|{'unverified_agreement':r['quality_unverified']['agreement']}for r in enums],
                      'gates':[{k:v for k,v in r.items()if k not in ['quality','note']}|{'agreement':r['quality']['agreement']}for r in gate if r['split']=='verification'],
                      'binder':binder},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
