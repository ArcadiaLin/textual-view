"""Paired standalone-query trials to test cold-model cost amortization.

The earlier timing shares BGE load across three tasks. These trials use
one task per invocation, identical policy/fields and the same 25% fallback.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import subprocess
import threading
import time

import httpx

import lab
from measure22 import worker


NAME='e08-qwen35-9b-scope22'
ENDPOINT='http://127.0.0.1:30016/v1'


def main():
    root=lab.RUN/'development/scope/per-query-cold-v1';root.mkdir(parents=True,exist_ok=False)
    source=lab.RUN/'development/measurement/per-query-paired-v1'
    policy=root/'policy';shutil.copytree(source/'policy',policy)
    for qid in [28,44,63]:
        target=root/f'inputs-{qid}';target.mkdir()
        shutil.copyfile(source/f'inputs/Q{qid:03d}-select.jsonl',target/f'Q{qid:03d}-select.jsonl')
    inventory=json.loads((lab.RUN/'preflight/operator22-development-cost-inventory.json').read_text())
    # Eight possible in-flight requests from the intentionally stopped format diagnostic.
    cap=12000-inventory['total_generation_attempts']-8
    schedule=[];rng=random.Random(20261130)
    for repeat in range(3):
        qids=[28,44,63];rng.shuffle(qids)
        for qid in qids:
            cases=['baseline',.25];rng.shuffle(cases)
            schedule.extend((repeat,qid,c) for c in cases)
    lab.dump(root/'plan.json',{'schedule':schedule,'scope':'standalone query invocation; warm shared 9B, cold BGE every candidate','new_call_cap':cap,'quality_reference':'same frozen E2 labels; no labels mounted in workers','expected_calls_including_warmup':2063,'models_and_policy_unchanged':True})
    command=json.loads((source/'server-command.json').read_text())
    command[command.index('--name')+1]=NAME
    command[command.index('-p')+1]='127.0.0.1:30016:8000'
    lab.dump(root/'server-command.json',command)
    identity=None;calls=0;scorers=[];done=threading.Event();started=time.time()
    def stop_owned():
        names=[NAME]+scorers
        for name in names:
            state=subprocess.run(['docker','inspect','--format','{{.State.Running}}',name],text=True,capture_output=True)
            if state.returncode==0 and state.stdout.strip()=='true':subprocess.run(['docker','stop','--time','10',name],capture_output=True)
    def deadline():
        if not done.wait(3540):stop_owned()
    try:
        identity=subprocess.check_output(command,text=True).strip()
        threading.Thread(target=deadline,daemon=True).start()
        # An observation interval is not a reason to restart a live service.
        with httpx.Client(timeout=5,trust_env=False) as client:
            while True:
                state=subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',NAME],text=True).strip()
                if state!='true':raise RuntimeError('scope service terminal')
                try:
                    if client.get(ENDPOINT.replace('/v1','')+'/health').status_code==200:break
                except httpx.HTTPError:pass
                time.sleep(2)
        lab.dump(root/'startup.json',{'container':identity,'created_at':started,'ready_at':time.time(),'initialization_seconds':time.time()-started})
        warm=json.loads((source/'warmup.json').read_text())[0]['request']
        def preflight(_):
            r=httpx.post(ENDPOINT+'/chat/completions',json=warm,timeout=180,trust_env=False)
            return {'request':warm,'status':r.status_code,'response':r.json()}
        with ThreadPoolExecutor(max_workers=8) as pool:warmups=list(pool.map(preflight,range(8)))
        calls+=8;lab.dump(root/'warmup.json',warmups)
        if any(r['status']!=200 for r in warmups):raise RuntimeError('common warmup failed')
        for repeat,qid,case in schedule:
            if calls>=cap:raise RuntimeError('scope call budget exhausted')
            tag='baseline' if case=='baseline' else 'candidate'
            out=root/f'Q{qid:03d}-r{repeat}-{tag}';out.mkdir()
            inputs=root/f'inputs-{qid}'
            t=time.time()
            if case!='baseline':
                worker('proxies',inputs,policy,out,[])
                name=f'e08-scope22-bge-{qid}-{repeat}';scorers.append(name)
                cmd=['docker','run','--name',name,'--gpus','device=3','--ipc=host','--network','none','-e','HF_HUB_OFFLINE=1','-e','TRANSFORMERS_OFFLINE=1','-e','OMP_NUM_THREADS=4','-v','/srv/models/reranker/BAAI/bge-reranker-v2-m3:/model:ro','-v',str(lab.EXP)+':/app:ro','-v',str(inputs)+':/inputs:ro','-v',str(out)+':/work','--entrypoint','python3','2497255b1272','/app/bge_score.py']
                lab.dump(out/'BGE-command.json',cmd)
                with (out/'BGE.log').open('w') as log:subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            extra=['--endpoint',ENDPOINT,'--call-cap',str(cap-calls)]+(['--baseline'] if case=='baseline' else ['--fraction','.25'])
            worker('execute',inputs,policy,out,extra)
            execution=json.loads((out/'execute.json').read_text());calls+=execution['calls']
            result={'qid':qid,'repeat':repeat,'case':case,'actual_wall_seconds':time.time()-t,'calls':execution['calls'],'total_new_calls':calls,'unresolved':execution['unresolved'],'scope':'one query per cold BGE invocation; all input fields and same 9B unchanged'}
            lab.dump(out/'timing.json',result);print(json.dumps(result),flush=True)
        lab.dump(root/'complete.json',{'trials':len(schedule),'new_calls':calls,'finished_at':time.time(),'scope':'D-select only, not validation'})
    finally:
        stop_owned();done.set()
        if identity:
            state=json.loads(subprocess.check_output(['docker','inspect',NAME]))[0]
            lab.dump(root/'server-state.json',{'id':identity,'created':state['Created'],'state':state['State'],'image':state['Image']})
            with (root/'server.log').open('w') as log:subprocess.run(['docker','logs',NAME],stdout=log,stderr=subprocess.STDOUT)


if __name__=='__main__':main()
