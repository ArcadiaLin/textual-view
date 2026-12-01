"""Frozen V execution. Only public-status.json is returned to developing agents."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

import httpx

import lab

NAME='e08-qwen35-9b-validation22'
ENDPOINT='http://127.0.0.1:30017/v1'


def isolated_worker(root,script,phase,inputs,output,extra):
    runtime=Path(sys.base_prefix).resolve();alias=Path(os.readlink(lab.EXP/'.venv/bin/python')).parent.parent
    args=['bwrap','--unshare-all','--share-net','--die-with-parent','--new-session','--ro-bind','/usr','/usr','--ro-bind','/lib','/lib','--ro-bind','/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--ro-bind',str(runtime),str(runtime),'--ro-bind',str(runtime),str(alias),'--ro-bind',str(root/'code'),'/app','--ro-bind',str(lab.EXP/'.venv'),'/app/.venv','--ro-bind',str(inputs),'/inputs','--ro-bind',str(root/'policy'),'/policy','--bind',str(output),'/work','--setenv','E08_ISOLATED','1','--setenv','HOME','/tmp','--setenv','OPENBLAS_NUM_THREADS','1','--setenv','PYTHONDONTWRITEBYTECODE','1','/app/.venv/bin/python',f'/app/{script}']
    if script=='trial22.py':args.append(phase)
    args+=extra
    with (output/(phase+'.log')).open('w') as log:subprocess.run(args,check=True,stdout=log,stderr=subprocess.STDOUT)


def resources(name):
    code="import json;from pathlib import Path;print(json.dumps({f:(Path('/sys/fs/cgroup')/f).read_text() for f in ['cpu.stat','memory.peak'] if (Path('/sys/fs/cgroup')/f).exists()}))"
    result=subprocess.run(['docker','exec',name,'python3','-c',code],capture_output=True,text=True)
    try:return json.loads(result.stdout) if result.returncode==0 else {'unavailable':True}
    except ValueError:return {'unavailable':True}


def main():
    root=lab.RUN/'validation/operator22-v1'
    freeze=json.loads((root/'freeze.json').read_text())
    if (root/'execution-started.json').exists():raise RuntimeError('execution exists: inspect live/terminal state; do not restart')
    for relative,expected in freeze['file_hashes'].items():
        if lab.sha(root/relative)!=expected:raise RuntimeError('frozen file changed')
    lab.dump(root/'execution-started.json',{'timestamp':time.time(),'pid':os.getpid(),'freeze_sha256':lab.sha(root/'freeze.json')})
    status={'operator':22,'phase':'starting','N':sum(x['N'] for x in freeze['tasks']),'calls':0,'V_scoring_feedback_exposed':False}
    lab.dump(root/'public-status.json',status)
    cmd=json.loads((lab.RUN/'development/measurement/per-query-paired-v1/server-command.json').read_text())
    cmd[cmd.index('--name')+1]=NAME;cmd[cmd.index('-p')+1]='127.0.0.1:30017:8000'
    lab.dump(root/'server-command.json',cmd)
    calls=0;identity=None;scorers=[];done=threading.Event();created=time.time()
    def stop_owned():
        def stop(name):
            state=subprocess.run(['docker','inspect','--format','{{.State.Running}}',name],text=True,capture_output=True)
            if state.returncode==0 and state.stdout.strip()=='true':subprocess.run(['docker','stop','--time','10',name],capture_output=True)
        with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(stop,[NAME]+list(scorers)))
    def deadline():
        if not done.wait(freeze['max_device_seconds']-60):stop_owned()
    try:
        identity=subprocess.check_output(cmd,text=True).strip()
        threading.Thread(target=deadline,daemon=True).start()
        with httpx.Client(timeout=5,trust_env=False) as client:
            while True:
                state=subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',NAME],text=True).strip()
                if state!='true':raise RuntimeError('validation service terminal')
                try:
                    if client.get(ENDPOINT.replace('/v1','')+'/health').status_code==200:break
                except httpx.HTTPError:pass
                time.sleep(2)
        lab.dump(root/'startup.json',{'container':identity,'created_at':created,'ready_at':time.time(),'initialization_seconds':time.time()-created,'resources':resources(NAME)})
        warm=json.loads((lab.RUN/'development/measurement/per-query-paired-v1/warmup.json').read_text())[0]['request']
        # Record dispatch before sending: interrupted attempts must remain in the budget.
        with (root/'warmup-dispatches.jsonl').open('x') as f:
            for i in range(8):f.write(json.dumps({'attempt':i,'request':warm})+'\n')
        calls=8
        def preflight(_):
            r=httpx.post(ENDPOINT+'/chat/completions',json=warm,timeout=180,trust_env=False)
            return {'status':r.status_code,'response':r.json()}
        with ThreadPoolExecutor(max_workers=8) as pool:warmups=list(pool.map(preflight,range(8)))
        lab.dump(root/'warmup.json',warmups)
        if any(x['status']!=200 for x in warmups):raise RuntimeError('common warmup failed')
        tasks=list(freeze['tasks']);random.Random(20261130).shuffle(tasks)
        schedule=[(t,'baseline') for t in tasks]
        for task in tasks:
            arms=['joint-quarter','single-quarter'];random.Random(20261130+task['qid']).shuffle(arms)
            schedule.extend((task,arm) for arm in arms)
        lab.dump(root/'schedule.json',[{'qid':task['qid'],'arm':arm} for task,arm in schedule])
        for task,arm in schedule:
            if calls>=freeze['max_generation_attempts']:raise RuntimeError('validation call budget exhausted')
            inputs=(root/task['input_file']).parent
            out=root/'outputs'/f"Q{task['qid']:03d}"/arm;out.mkdir(parents=True)
            before=resources(NAME);t=time.time();proxy_failed=False
            if arm=='joint-quarter':
                try:
                    isolated_worker(root,'trial22.py','proxies',inputs,out,[])
                    name=f"e08-validation22-bge-{task['qid']}";scorers.append(name)
                    bge=['docker','run','--name',name,'--gpus','device=3','--ipc=host','--network','none','-e','HF_HUB_OFFLINE=1','-e','TRANSFORMERS_OFFLINE=1','-e','OMP_NUM_THREADS=4','-v','/srv/models/reranker/BAAI/bge-reranker-v2-m3:/model:ro','-v',str(root/'code')+':/app:ro','-v',str(inputs)+':/inputs:ro','-v',str(out)+':/work','--entrypoint','python3','2497255b1272','/app/bge_score.py']
                    lab.dump(out/'BGE-command.json',bge)
                    with (out/'BGE.log').open('w') as log:subprocess.run(bge,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=900)
                except (subprocess.SubprocessError,OSError) as error:
                    proxy_failed=True
                    lab.dump(out/'proxy-failure.json',{'kind':type(error).__name__,'action':'all original identities fall back to paid same 9B; no implicit negatives'})
                    for name in scorers:
                        subprocess.run(['docker','stop','--time','10',name],capture_output=True)
            extra=['--endpoint',ENDPOINT,'--call-cap',str(freeze['max_generation_attempts']-calls)]
            if arm=='single-quarter':isolated_worker(root,'trial_single22.py','execute',inputs,out,extra)
            else:isolated_worker(root,'trial22.py','execute',inputs,out,extra+(['--baseline'] if arm=='baseline' or proxy_failed else ['--fraction','.25']))
            execution=json.loads((out/'execute.json').read_text());calls+=execution['calls']
            elapsed=time.time()-t
            lab.dump(out/'timing.json',{'qid':task['qid'],'arm':arm,'actual_wall_seconds':elapsed,'calls':execution['calls'],'unresolved':execution['unresolved'],'proxy_failed':proxy_failed,'resources_before':before,'resources_after':resources(NAME),'scope':'one complete query; warm common 9B; cold BGE per joint invocation; no label access'})
            status.update(phase='executing',completed_arm={'qid':task['qid'],'arm':arm},calls=calls)
            lab.dump(root/'public-status.json',status)
            print(json.dumps({'qid':task['qid'],'arm':arm,'execution_finished':True,'calls':calls,'scores_returned':False}),flush=True)
        lab.dump(root/'execution-complete.json',{'timestamp':time.time(),'generation_attempts':calls,'arms':len(schedule),'freeze_sha256':lab.sha(root/'freeze.json')})
        status.update(phase='execution_complete',calls=calls)
    except Exception as error:
        status.update(phase='terminal_execution_error',error_type=type(error).__name__,calls=calls)
        lab.dump(root/'execution-error.json',{'error_type':type(error).__name__,'message':str(error),'calls':calls,'timestamp':time.time(),'note':'no V label/scoring feedback read by runtime'})
        raise
    finally:
        stop_owned();done.set()
        if identity:
            state=json.loads(subprocess.check_output(['docker','inspect',NAME]))[0]
            lab.dump(root/'server-state.json',{'id':identity,'created':state['Created'],'state':state['State'],'image':state['Image']})
            with (root/'server.log').open('w') as log:subprocess.run(['docker','logs',NAME],stdout=log,stderr=subprocess.STDOUT)
        lab.dump(root/'public-status.json',status)
    # Evaluation is a separate trusted process; it never passes row labels or scores back.
    subprocess.run([sys.executable,str(root/'code/evaluate22.py'),'--repository',str(lab.REPO)],check=True)


if __name__=='__main__':main()
