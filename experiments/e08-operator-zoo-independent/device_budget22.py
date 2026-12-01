"""Bound total allocated device time, taking unions for co-resident models."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time


def timestamp(value):return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()


def main():
    root=Path(__file__).resolve().parents[2]/'runs/operator-zoo-independent/v1/preflight'
    with (root/'operator22-device-budget.jsonl').open('a') as log:
        while True:
            names=subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
            names=[n for n in names if n in ['e08-qwen35-9b','e08-bge22-dev','e08-qwen35-9b-measure22'] or n.startswith('e08-measure22-bge-')]
            states=json.loads(subprocess.check_output(['docker','inspect']+names))
            now=time.time();intervals={2:[],3:[]};running=[]
            for s in states:
                name=s['Name'].lstrip('/')
                if s['State']['Status']=='created':continue
                start=timestamp(s['Created'])
                end=now if s['State']['Running'] else timestamp(s['State']['FinishedAt'])
                if end<start:raise RuntimeError('invalid allocation interval')
                device=2 if name=='e08-qwen35-9b' else 3
                intervals[device].append((start,end))
                if s['State']['Running']:running.append(s['Id'])
            seconds={}
            for device,values in intervals.items():
                merged=[]
                for start,end in sorted(values):
                    if merged and start<=merged[-1][1]:merged[-1][1]=max(end,merged[-1][1])
                    else:merged.append([start,end])
                seconds[device]=sum(end-start for start,end in merged)
            event={'timestamp':now,'allocated_device_seconds_by_device':seconds,'total_device_seconds':sum(seconds.values()),'running_container_ids':running,'six_hour_ceiling_seconds':21600,'counting':'interval union on each physical GPU; sum across devices; includes initialization and idle'}
            if event['total_device_seconds']>=21540:
                with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(lambda identity:subprocess.run(['docker','stop','--time','10',identity],capture_output=True),running))
                event['stopped_before_budget']=True
            log.write(json.dumps(event)+'\n');log.flush()
            if event.get('stopped_before_budget'):return
            time.sleep(10)


if __name__=='__main__':main()
