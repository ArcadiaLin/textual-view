"""Three real paired D trials; orchestrator cannot supply labels to workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import httpx

import lab


NAME='e08-qwen35-9b-measure22'
ENDPOINT='http://127.0.0.1:30013/v1'


def worker(phase,inputs,policy,output,extra):
    runtime=Path(sys.base_prefix).resolve()
    alias=Path(os.readlink(lab.EXP/'.venv/bin/python')).parent.parent
    cmd=['bwrap','--unshare-all','--share-net','--die-with-parent','--new-session','--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--ro-bind',str(runtime),str(runtime),'--ro-bind',str(runtime),str(alias),'--ro-bind',str(lab.EXP),'/app','--ro-bind',str(inputs),'/inputs','--ro-bind',str(policy),'/policy','--bind',str(output),'/work','--setenv','E08_ISOLATED','1','--setenv','HOME','/tmp','--setenv','OPENBLAS_NUM_THREADS','1','--setenv','PYTHONDONTWRITEBYTECODE','1','/app/.venv/bin/python','/app/trial22.py',phase]+extra
    with (output/f'{phase}.log').open('w') as log:subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    root=lab.RUN/'development/measurement'/args.run_id
    root.mkdir(parents=True,exist_ok=False)
    inputs=root/'inputs';inputs.mkdir()
    for p in (lab.RUN/'development/public_inputs').glob('Q*-select.jsonl'):shutil.copyfile(p,inputs/p.name)
    assert len(list(inputs.glob('*.jsonl')))==3
    policy=root/'policy';policy.mkdir()
    source=lab.RUN/'development/outputs'
    cfg=json.loads((source/'policy22.json').read_text())
    for name in ['policy22.json',f"lexical-C{cfg['C']}.joblib"]:shutil.copyfile(source/name,policy/name)
    # At most three attempts: one transport failure plus one format failure, then stop.
    # Reserve the full in-flight thinking run and all earlier failed diagnostic work.
    call_cap=12000-557-2304-3*1088-3
    schedule=[]
    rng=random.Random(20261130)
    for repeat in range(3):
        cases=['baseline',0,.25,.5,1];rng.shuffle(cases)
        schedule.extend((repeat,c) for c in cases)
    lab.dump(root/'plan.json',{'scope':'D-select, each query independent','fractions':[0,.25,.5,1],'repeats':3,'schedule':schedule,'call_cap':call_cap,'reserved_other_calls':12000-call_cap,'same_model_different_device':'GPU3 A800 for uncontaminated measurement; GPU2 continues paid thinking observations','claim_scope':'actual complete execution elapsed time; total investment and model initialization separately charged'})
    server_cmd=['docker','run','-d','--name',NAME,'--gpus','device=3','--ipc=host','-p','127.0.0.1:30013:8000','-v','/srv/models/Qwen3.5-9B:/models/Qwen3.5-9B:ro','--entrypoint','vllm','2497255b1272','serve','/models/Qwen3.5-9B','--served-model-name','qwen3.5-9b','--host','0.0.0.0','--port','8000','--dtype','bfloat16','--tensor-parallel-size','1','--max-model-len','32768','--max-num-seqs','16','--max-num-batched-tokens','32768','--gpu-memory-utilization','0.80','--no-enable-prefix-caching','--seed','20261130']
    created=time.time();identity=None;calls=0
    lab.dump(root/'server-command.json',server_cmd)
    try:
        identity=subprocess.check_output(server_cmd,text=True).strip()
        ready=False
        with httpx.Client(timeout=5,trust_env=False) as client:
            for _ in range(300):
                state=subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',NAME],text=True).strip()
                if state!='true':raise RuntimeError('measurement model service exited')
                try:ready=client.get(ENDPOINT.replace('/v1','')+'/health').status_code==200
                except httpx.HTTPError:pass
                if ready:break
                time.sleep(2)
            if not ready:raise RuntimeError('measurement service startup observation deadline; service remains authoritative')
        lab.dump(root/'startup.json',{'container':identity,'started_at':created,'ready_at':time.time(),'initialization_wall_seconds':time.time()-created})
        warmup={'model':'qwen3.5-9b','messages':[{'role':'system','content':lab.prompts.SYSTEM_PROMPT_FILTER},{'role':'user','content':'Condition: mentions blue. Record: blue paper. Return only <answer>TRUE</answer> or <answer>FALSE</answer>.'}],'temperature':0,'top_p':1,'seed':20261130,'max_tokens':64,'chat_template_kwargs':{'enable_thinking':False},'structured_outputs':{'regex':'<answer>(TRUE|FALSE)</answer>'}}
        def warm(_):
            t=time.time()
            r=httpx.post(ENDPOINT+'/chat/completions',json=warmup,timeout=180,trust_env=False)
            return {'request':warmup,'status':r.status_code,'response':r.json(),'wall_seconds':time.time()-t}
        with ThreadPoolExecutor(max_workers=8) as pool:warmups=list(pool.map(warm,range(8)))
        calls+=len(warmups)
        lab.dump(root/'warmup.json',warmups)
        if any(r['status']!=200 for r in warmups):raise RuntimeError('common synthetic warmup failed')
        for repeat,case in schedule:
            if time.time()-created>3600:raise RuntimeError('measurement one-hour ceiling')
            if calls>=call_cap:raise RuntimeError('reserved development call budget exhausted')
            tag='baseline' if case=='baseline' else f'fraction-{case}'
            out=root/f'repeat-{repeat}-{tag}';out.mkdir()
            started=time.time();cpu=time.process_time()
            if case!='baseline':
                worker('proxies',inputs,policy,out,[])
                bge_name=f'e08-measure22-bge-{repeat}-{str(case).replace(".","p")}'
                bge_cmd=['docker','run','--name',bge_name,'--gpus','device=3','--ipc=host','--network','none','-e','HF_HUB_OFFLINE=1','-e','TRANSFORMERS_OFFLINE=1','-e','OMP_NUM_THREADS=4','-v','/srv/models/reranker/BAAI/bge-reranker-v2-m3:/model:ro','-v',str(lab.EXP)+':/app:ro','-v',str(inputs)+':/inputs:ro','-v',str(out)+':/work','--entrypoint','python3','2497255b1272','/app/bge_score.py']
                lab.dump(out/'bge-command.json',bge_cmd)
                with (out/'bge.log').open('w') as log:subprocess.run(bge_cmd,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            extra=['--endpoint',ENDPOINT,'--call-cap',str(call_cap-calls)]
            extra+=['--baseline'] if case=='baseline' else ['--fraction',str(case)]
            worker('execute',inputs,policy,out,extra)
            execution=json.loads((out/'execute.json').read_text())
            calls+=execution['calls']
            result={'repeat':repeat,'case':case,'started_at':started,'finished_at':time.time(),'end_to_end_wall_seconds':time.time()-started,'orchestrator_CPU_core_seconds':time.process_time()-cpu,'calls':execution['calls'],'unresolved':execution['unresolved'],'total_measurement_calls':calls,'container':identity,'policy_sha256':lab.sha(policy/'policy22.json'),'scope':'includes strategy worker startup, CPU inference, cold BGE import/load/hash/scoring, routing, 9B requests, retry and output; common 9B service initialization recorded separately'}
            lab.dump(out/'timing.json',result)
            print(json.dumps(result),flush=True)
        lab.dump(root/'complete.json',{'trials':len(schedule),'calls':calls,'finished_at':time.time(),'status':'complete, not a validation result'})
    finally:
        if identity is not None:
            state=subprocess.run(['docker','inspect','--format','{{.Id}} {{.State.Running}}',NAME],capture_output=True,text=True)
            if state.returncode==0 and state.stdout.strip()==f'{identity} true':subprocess.run(['docker','stop','--time','10',NAME],capture_output=True)
            with (root/'server.log').open('w') as log:subprocess.run(['docker','logs',NAME],stdout=log,stderr=subprocess.STDOUT)
            state=json.loads(subprocess.check_output(['docker','inspect',NAME]))[0]
            lab.dump(root/'server-state.json',{'id':state['Id'],'created':state['Created'],'state':state['State'],'image':state['Image'],'device_requests':state['HostConfig']['DeviceRequests']})


if __name__=='__main__':main()
