"""Observe only E08's service; enforce its allocated-device-time ceiling."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--container',default='e08-qwen35-9b')
    p.add_argument('--hours',type=float,default=6)
    args=p.parse_args()
    root=Path(__file__).resolve().parents[2]/'runs/operator-zoo-independent/v1/preflight'
    state=json.loads(subprocess.check_output(['docker','inspect',args.container]))[0]
    created=datetime.fromisoformat(state['Created'].replace('Z','+00:00')).timestamp()
    identity=state['Id']
    with (root/'device-allocation.jsonl').open('a') as f:
        while True:
            status=subprocess.run(['docker','inspect','--format','{{.State.Running}} {{.Id}}',args.container],capture_output=True,text=True)
            now=time.time()
            sample={'timestamp':datetime.now(timezone.utc).isoformat(),'container_id':identity,'allocated_device_seconds':now-created,'running':status.returncode==0 and status.stdout.strip()==f'true {identity}'}
            if sample['running']:
                gpu=subprocess.run(['nvidia-smi','--id=2','--query-gpu=uuid,memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True)
                sample['gpu_sample']=gpu.stdout.strip()
                processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True)
                sample['compute_processes']=processes.stdout.strip().splitlines()
            if now-created>=args.hours*3600 and sample['running']:
                subprocess.run(['docker','stop','--time','10',args.container],check=True,capture_output=True)
                sample['stopped_for_budget']=True
            f.write(json.dumps(sample)+'\n'); f.flush()
            if not sample['running'] or sample.get('stopped_for_budget'):
                return
            time.sleep(10)


if __name__=='__main__':main()
