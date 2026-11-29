"""Analyze versioned follow-ups without changing frozen initial analyses."""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from analyze import analyze,parse_verdict,read_run,usage
from api import sha
from metrics import apply_platt,fit_platt,logit,summary,hard_summary


def analyze_followups(root):
    analyze(root)
    base=json.loads((root/'analysis.json').read_text())
    tasks=json.loads((root/'tasks.json').read_text());by_id={t['task_id']:t for t in tasks}
    extra_models={};formatting={};heads={}
    for name in ['llm-constrained','llm-label-head']:
        _,good,all_rows=read_run(root,name)
        values={};hard={};invalid=0
        for row in good.values():
            key=row['metadata']['task_id']
            if name=='llm-constrained':
                verdict=parse_verdict(row)
                if verdict is not None:hard[key]=float(verdict)
                else:invalid+=1
            else:
                choice=row['response']['choices'][0]
                text=choice.get('text','').strip()
                top=(choice.get('logprobs',{}).get('top_logprobs') or [{}])[0]
                if text not in ['TRUE','FALSE'] or not {'TRUE','FALSE'}<=set(top):
                    invalid+=1;continue
                hard[key]=float(text=='TRUE')
                values[key]=float(np.exp(top['TRUE']-np.logaddexp(top['TRUE'],top['FALSE'])))
        formatting[name]={'attempts':len(all_rows),'http_success':len(good),'usable_labels':len(hard),'invalid_readouts':invalid}
        ts=[t for t in tasks if t['task_id']in hard]
        out={'by_query':{str(q):hard_summary([hard[t['task_id']] for t in ts if t['query_id']==q],[t['label_qwen'] for t in ts if t['query_id']==q]) for q in sorted({t['query_id']for t in ts})}}
        ver=[t for t in ts if t['split']=='verification']
        out['verification_hard']=hard_summary([hard[t['task_id']] for t in ver],[t['label_qwen']for t in ver])
        if values:
            dev=[t for t in ts if t['split']=='development']
            weights=fit_platt([float(logit(values[t['task_id']]))for t in dev],[t['label_qwen']for t in dev])
            out['calibration']=weights
            out['verification_native_conditional']=summary([values[t['task_id']]for t in ver],[t['label_qwen']for t in ver])
            out['verification_calibrated']=summary(apply_platt([float(logit(values[t['task_id']]))for t in ver],weights),[t['label_qwen']for t in ver])
            out['probability_scope']='Conditional TRUE/FALSE token readout at a forced assistant prefix; not unconstrained sequence probability.'
            heads=values
        extra_models[name]=out
    # Raw binary substitution: equal accuracy can still conceal different errors.
    _,dm,_=read_run(root,'decision-base')
    substitutions=[]
    for q in sorted({t['query_id']for t in tasks}):
        rows=[r for r in dm.values()if r['metadata']['query_id']==q]
        n=[r['parsed']['noul_aligned']for r in rows];c=[r['parsed']['binary_choice_forward']['opt_00']for r in rows]
        y=[by_id[r['metadata']['task_id']]['label_qwen']for r in rows]
        substitutions.append({'query_id':q,'n':len(rows),'hard_disagreements':sum((a>=.5)!=(b>=.5)for a,b in zip(n,c)),
                              'probability_mae':float(np.mean(abs(np.array(n)-np.array(c)))),
                              'noul_correct_choice_wrong':sum((a>=.5)==z and (b>=.5)!=z for a,b,z in zip(n,c,y)),
                              'choice_correct_noul_wrong':sum((b>=.5)==z and (a>=.5)!=z for a,b,z in zip(n,c,y))})
    # Single-call costs and LLM modes compared on the SAME preselected 72 tasks.
    _,cost_rows,_=read_run(root,'decision-cost')
    dm_cost={(r['metadata']['task_id'],r['metadata']['mode']):usage(r)['input']for r in cost_rows.values()}
    matched=[]
    for name in ['llm-constrained','llm-label-head','llm-thinking']:
        _,good,_=read_run(root,name)
        rows=[r for r in good.values()if (r['metadata']['task_id'],'noul_aligned')in dm_cost]
        lin=sum(usage(r)['input']or 0 for r in rows);lout=sum(usage(r)['output']or 0 for r in rows)
        din=sum(dm_cost[r['metadata']['task_id'],'noul_aligned']for r in rows)
        cin=sum(dm_cost[r['metadata']['task_id'],'binary_choice_forward']for r in rows)
        matched.append({'llm_mode':name,'matched_tasks':len(rows),'dm_noul_input':din,'dm_binary_choice_input':cin,
                        'llm_input':lin,'llm_output':lout,
                        'break_even_relative_llm_input_price':{str(ratio):din/(lin+ratio*lout) if lin+ratio*lout else None for ratio in [1,4,10]},
                        'note':'If LLM output/input price ratio is lambda, these kappa thresholds compare hypothetical token-priced services. Local GPU pricing is not assumed.'})
    # Existence screens and a replay of mandatory fine verification.
    base_by_task={r['metadata']['task_id']:r for r in dm.values()}
    offsets={(r['query_id'],r['mode']):r['minimum']for r in base['cost']['single_primitive_offset_checks']if r['constant']}
    inferred={key:usage(r)['input']-offsets[by_id[key]['query_id'],'noul_aligned']for key,r in base_by_task.items()if (by_id[key]['query_id'],'noul_aligned')in offsets}
    _,screen,_=read_run(root,'aggregate-screen')
    aggregate=[]
    for q in [63,64,67,87]:
        ts=[t for t in tasks if t['query_id']==q]
        for layout in ['raw','aggregate']:
            rows=[r for r in screen.values()if r['metadata']['query_id']==q and r['metadata']['mode']=='aggregate_screen_'+layout]
            if len(rows)!=4:continue
            retained=set();missed_positive_blocks=0
            for r in rows:
                if r['parsed']['exists']>=.5:retained.update(r['metadata']['task_ids'])
                elif r['metadata']['reference_any']:missed_positive_blocks+=1
            lost=sum(t['label_qwen']==1 and t['task_id']not in retained for t in ts)
            positives=sum(t['label_qwen']for t in ts)
            final=[base_by_task[t['task_id']]['parsed']['noul_aligned']if t['task_id']in retained else 0. for t in ts]
            screening=sum(usage(r)['input']for r in rows);fine=sum(inferred[k]for k in retained)
            aggregate.append({'query_id':q,'layout':layout,'blocks':len(rows),'positive_reference_blocks':sum(r['metadata']['reference_any']for r in rows),
                              'false_negative_blocks':missed_positive_blocks,'retained_pairs':len(retained),'positive_pairs_lost':lost,
                              'screening_recall':(positives-lost)/positives if positives else None,
                              'screen_input':screening,'fine_input_inferred':fine,'total_screen_plus_fine_input':screening+fine,
                              'unpruned_input_inferred':sum(inferred[t['task_id']]for t in ts),
                              'cascade_Qwen_alignment':summary(final,[t['label_qwen']for t in ts])})
    # Role Choice gives marginal facts, never a sufficient compatibility judgment.
    _,roles,_=read_run(root,'role-states')
    role_values=collections.defaultdict(dict);role_cost=collections.Counter()
    for row in roles.values():
        m=row['metadata'];role_cost[m['mode']]+=usage(row)['input']
        if m['mode']=='two_noul':p=row['parsed'];vals=(p['material'],p['tool'])
        else:
            ps=row['parsed']['roles'];mapping=m['mapping']
            vals=tuple(sum(ps[k]for k,bits in mapping.items()if bits[i]=='1')for i in [0,1])
        role_values[m['mode']][m['doc_id']]=vals
    role_diffs=[]
    for mode in ['choice_forward','choice_reverse']:
        ks=set(role_values[mode])&set(role_values['two_noul'])
        role_diffs.append({'mode':mode,'records':len(ks),'marginal_mae':float(np.mean([abs(role_values[mode][k][i]-role_values['two_noul'][k][i])for k in ks for i in [0,1]])) if ks else None,
                           'hard_fact_flips':sum((role_values[mode][k][i]>=.5)!=(role_values['two_noul'][k][i]>=.5)for k in ks for i in [0,1])})
    role_screens=[];q63=[t for t in tasks if t['query_id']==63]
    for mode,values in role_values.items():
        for threshold in [.01,.05,.1,.2,.5]:
            if len(values)!=8:continue
            retained=[t for t in q63 if values[t['left_doc_id']][0]>=threshold and values[t['right_doc_id']][1]>=threshold]
            lost=sum(t['label_qwen']for t in q63)-sum(t['label_qwen']for t in retained)
            fine=sum(inferred[t['task_id']]for t in retained)
            role_screens.append({'mode':mode,'threshold':threshold,'retained_pairs':len(retained),'positive_pairs_lost':lost,
                                 'build_input':role_cost[mode],'build_plus_fine_input':role_cost[mode]+fine,
                                 'unpruned_input':sum(inferred[t['task_id']]for t in q63)})
    # Representation ablation.
    _,ablation,_=read_run(root,'material-ablation')
    ablated={}
    for mode in ['digest_only','length_only']:
        rows=[r for r in ablation.values()if r['metadata']['mode']==mode]
        if rows:ablated[mode]=summary([r['parsed']['noul_aligned']for r in rows],[by_id[r['metadata']['task_id']]['label_qwen']for r in rows])
    lengths=[int(len(t['left_text'])>len(t['right_text']))for t in tasks if t['query_id']==64]
    ablated['deterministic_longer_text_proxy']=hard_summary(lengths,[t['label_qwen']for t in tasks if t['query_id']==64])
    # Reuse has a cross-backend setup cost; show conditional price scenarios.
    construction=base['cost']['construction_llm'];saving=sum(r['token_saving']for r in base['cost']['reuse'])
    amortization=[]
    for kappa in [1,10,100]:
        for lambda_ in [1,4,10]:
            cost=kappa*(construction['input_tokens']+lambda_*construction['output_tokens'])
            amortization.append({'relative_llm_input_price_kappa':kappa,'llm_output_input_ratio_lambda':lambda_,
                                  'construction_in_DM_token_cost_units':cost,'observed_workload_DM_token_saving':saving,
                                  'break_even_equivalent_NEW_workloads':cost/saving if saving>0 else None})
    extra_ledger=[]
    for name in ['llm-format-smoke','llm-constrained','llm-label-head','aggregate-build','aggregate-screen','role-states','material-ablation']:
        _,good,rows=read_run(root,name)
        extra_ledger.append({'run':name,'attempts':len(rows),'successful_observations':len(good),'failures':sum('error_type'in r for r in rows),
                             'known_input':sum(usage(r)['input']or 0 for r in rows),'known_output':sum(usage(r)['output']or 0 for r in rows)})
    result={'base_analysis_sha256':sha(root/'analysis.json'),'extra_models':extra_models,'formatting':formatting,
            'binary_substitution':substitutions,'matched_single_call_costs':matched,'aggregate_screens':aggregate,
            'role_state_costs':dict(role_cost),'role_state_marginal_differences':role_diffs,'role_state_screens':role_screens,
            'Q64_ablations':ablated,'amortization_scenarios':amortization,'extra_ledger':extra_ledger,
            'interpretation':'All quality is Qwen-protocol alignment except Q10 deterministic control. Price scenarios are hypothetical. Amortization requires NEW uncached judgments sharing a valid representation, not repeated identical queries.',
            'source_sha256':sha(__file__)}
    (root/'followups.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'formatting':formatting,'extra_models':{k:v['verification_hard']['agreement']for k,v in extra_models.items()},
                      'matched_costs':matched,'role_costs':dict(role_cost),'ablations':{k:v['agreement']for k,v in ablated.items()}},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);analyze_followups(p.parse_args().root)
