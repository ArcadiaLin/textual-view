"""Observe an existing E08 worker by pidfd, report D, then release its GPU."""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pid',type=int,required=True)
    args=parser.parse_args()
    exp=Path(__file__).resolve().parent
    repo=exp.parents[1]
    root=repo/'runs/operator-zoo-independent/v1'
    name='e08-qwen35-9b'
    status={'observed_pid':args.pid,'started_at':time.time()}
    command=Path(f'/proc/{args.pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    if 'e08-operator-zoo-independent/review22.py' not in command:
        raise RuntimeError('refusing to observe an unrelated process')
    identity=subprocess.check_output(['docker','inspect','--format','{{.Id}}',name],text=True).strip()
    fd=os.pidfd_open(args.pid)
    poll=select.poll();poll.register(fd,select.POLLIN)
    (root/'preflight/supervisor-status.json').write_text(json.dumps(dict(status,phase='verified_running',container_id=identity),indent=2)+'\n')
    # Blocking occurs only in this background observer; parent tools remain responsive.
    while not poll.poll(10000):
        pass
    os.close(fd)
    try:
        with (root/'development/outputs/devreport22.final.log').open('w') as log:
            subprocess.run([str(exp/'.venv/bin/python'),str(exp/'devreport22.py')],check=True,stdout=log,stderr=subprocess.STDOUT)
        status['report']='development/outputs/operator22-D-report.json'
    except Exception as e:
        status['report_error']=str(e)
    finally:
        current=subprocess.run(['docker','inspect','--format','{{.Id}} {{.State.Running}}',name],capture_output=True,text=True)
        if current.returncode==0 and current.stdout.strip()==f'{identity} true':
            result=subprocess.run(['docker','stop','--time','10',name],capture_output=True,text=True)
            status['released_own_gpu']=result.returncode==0
        with (root/'preflight/server.log').open('w') as log:
            subprocess.run(['docker','logs',name],stdout=log,stderr=subprocess.STDOUT)
        final_state=subprocess.run(['docker','inspect','--format','{{.State.FinishedAt}}',name],capture_output=True,text=True)
        status.update(phase='worker_terminal',finished_at=time.time(),container_finished_at=final_state.stdout.strip())
        (root/'preflight/supervisor-status.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__=='__main__':main()
