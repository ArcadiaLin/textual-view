"""Trusted custodian: aggregate only D labeling-cost metadata, never expose V labels."""
from pathlib import Path
import json

import lab


def main():
    if lab.ISOLATED:raise RuntimeError('history custodian is not a runtime strategy')
    roles={};gold={}
    for qid in lab.CFG['operator22']['development_queries']:
        for role in ['fit','cal','select']:
            for r in lab.jsonl(lab.RUN/f'development/inputs/Q{qid:03d}-{role}.jsonl'):roles[r['id']]=role
            gold.update({r['id']:r['label'] for r in lab.jsonl(lab.RUN/f'development/inputs/Q{qid:03d}-{role}.labels.jsonl')})
    records={};source_hashes={}
    for qid in lab.CFG['operator22']['development_queries']:
        path=lab.E2/f'outputs/raw/Q{qid:03d}.jsonl';source_hashes[path.name]=lab.sha(path)
        for r in lab.jsonl(path):
            identity=f"Q{int(r['query_id']):03d}:{r['left_doc_id']}:{r.get('right_doc_id') or ''}"
            if identity not in roles:continue
            if not str(r.get('run_fingerprint','')).startswith('71794a8b33a97cb2'):raise RuntimeError('unexpected historical labeling protocol')
            records.setdefault(identity,[]).append(r)
    report={}
    for role in ['fit','cal','select']:
        ids=[k for k,v in roles.items() if v==role]
        raw=[r for k in ids for r in records.get(k,[])]
        latest=[]
        for key in ids:
            valid=[r for r in records.get(key,[]) if r.get('verdict') in [0,1]]
            if not valid or valid[-1]['verdict']!=gold[key]:raise RuntimeError('historical metadata does not match frozen D labels')
            latest.append(valid[-1])
        report[role]={'unique_frozen_labels':len(ids),'historical_records':len(raw),'raw_record_usage_may_repeat_carried_history':{k:sum(r.get(k,0) for r in raw) for k in ['prompt_tokens','cached_tokens','completion_tokens']},'raw_record_subcall_entries_may_repeat_history':sum(len(r.get('calls',[])) for r in raw),'latest_label_chain_usage':{k:sum(r.get(k,0) for r in latest) for k in ['prompt_tokens','cached_tokens','completion_tokens']},'latest_label_chain_subcalls':sum(len(r.get('calls',[])) for r in latest),'sum_record_response_elapsed_seconds_NOT_GPU_TIME':sum(r.get('elapsed_s',0) for r in raw),'missing_call_metadata_records':sum(not r.get('calls') for r in raw)}
    out={'scope':'D-only historical E2 metadata; no new annotation; fit/cal supports learning, SELECT supports development assessment','model':'E2 qwen3.8-27b e2_v1_4rules','roles':report,'raw_source_sha256':source_hashes,'limits':['Repair records carry previous call history, so raw-record sums can double count; final-label chains are reported separately.','Historical CallRecord has no unique request ID; neither record-entry count is asserted to be exact unique physical attempts.','Response elapsed times overlap under concurrent labeling; do not sum them into GPU allocation or money.','No historical allocated-device timeline or CPU/GPU tariff is reconstructed here.','Historical sunk labeling work is an explicit investment inventory, not an online free verifier.','These counts do not enter current new-inference budgets.']}
    lab.dump(lab.RUN/'preflight/operator22-historical-label-investment.json',out)
    print(json.dumps({'historical_D_labels_verified':len(gold),'role_totals':report}))


if __name__=='__main__':main()
