"""Observe the existing measurement worker; never restart a missing process."""
import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pid',type=int,required=True);args=parser.parse_args()
    command=Path(f'/proc/{args.pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    if 'e08-operator-zoo-independent/measure22.py' not in command:raise RuntimeError('wrong worker')
    fd=os.pidfd_open(args.pid);poll=select.poll();poll.register(fd,select.POLLIN)
    exp=Path(__file__).resolve().parent;root=exp.parents[1]/'runs/operator-zoo-independent/v1'
    status={'pid':args.pid,'started_at':time.time(),'phase':'verified_running'}
    path=root/'preflight/measurement-supervisor.json';path.write_text(json.dumps(status,indent=2)+'\n')
    while not poll.poll(10000):pass
    os.close(fd)
    with (root/'development/outputs/measurement-report.log').open('w') as log:
        result=subprocess.run([str(exp/'.venv/bin/python'),str(exp/'report_measure22.py')],stdout=log,stderr=subprocess.STDOUT)
    status.update(phase='worker_terminal',report_exit_code=result.returncode,finished_at=time.time())
    path.write_text(json.dumps(status,indent=2)+'\n')


if __name__=='__main__':main()
