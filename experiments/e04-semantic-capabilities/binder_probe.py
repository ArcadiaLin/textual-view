"""Controlled instruction follow-up: make set quantifiers and aliases explicit."""
import argparse
import asyncio
import json
from pathlib import Path

from api import credentials,execute,freeze,sha

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('root',type=Path)
    a=p.parse_args();credentials(ROOT);out=a.root/'aggregate-binder-v2'
    if a.action=='run':asyncio.run(execute(out,4));return
    source=json.loads((a.root/'aggregate-screen/plan.json').read_text());plan=[]
    for row in source:
        if row['metadata']['mode']!='aggregate_screen_raw':continue
        item=json.loads(json.dumps(row));item.pop('request_id',None);item['metadata']['mode']='aggregate_binder_v2'
        item['payload']['questions']['exists']['instructions']+='\nExplicit variable binding: p1 / the first product means ONE individually chosen Left member. p2 / the second product means ONE individually chosen Right member. Evaluate P for individual pairs, not for either set as a unit. The sets may overlap or be identical; the two independently chosen members need not be the same record. TRUE means ANY one pair satisfies P, not all pairs, not a typical pair, and not a comparison of the two sets themselves. A failed pair does not rule out another successful pair.'
        plan.append(item)
    freeze(out,plan,{'purpose':'Post-hoc instruction-alignment diagnosis of existential block errors; same raw inputs, changed binding clarification',
                    'source_plan_sha256':sha(a.root/'aggregate-screen/plan.json'),'generalization':'same-block diagnostic, not a fresh holdout'})


if __name__=='__main__':main()
