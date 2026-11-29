"""Can one semantic role Choice provide two reusable Boolean facts?

Four states include BOTH and neither-established; no exclusivity assumption
is imposed on the underlying material/tool roles. Q63 verification remains
necessary: compatible use does not follow merely from these roles.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path

from api import credentials,execute,freeze,sha

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('root',type=Path)
    a=p.parse_args();credentials(ROOT);out=a.root/'role-states'
    if a.action=='run':asyncio.run(execute(out,4));return
    views=[v for v in json.loads((a.root/'views.json').read_text()) if v['fields']==['description_json']]
    role_material='The product primarily provides crafting materials, rather than merely being made from a material.'
    role_tool='The product primarily provides crafting tools or equipment, rather than merely being usable with tools.'
    rules='Use only supplied product fields. A role holds only when supported by explicit listing evidence; unsupported roles count as not established. A kit may provide both roles.'
    states=[('00','Neither the material role nor the tool role is established.'),
            ('01','The tool role is established; the material role is not established.'),
            ('10','The material role is established; the tool role is not established.'),
            ('11','Both the material and tool roles are established.')]
    model=os.environ.get('GEMINI_DECISION_MODEL','gemini-decision-1')
    endpoint=os.environ.get('GEMINI_DECISION_ENDPOINT','https://generativelanguage.googleapis.com/v1beta/decisions')
    plan=[]
    for v in views:
        inp=v['text']
        questions={name:{'type':'noul','instructions':rules+'\n'+claim,
                         'criteria':{'true_description':'This role is established.','false_description':'This role is not established.'}}
                   for name,claim in [('material',role_material),('tool',role_tool)]}
        plan.append({'kind':'decision','endpoint':endpoint,'metadata':{'doc_id':v['doc_id'],'view_id':v['view_id'],'mode':'two_noul'},
                     'payload':{'model':model,'input':inp,'questions':questions}})
        for reverse in [False,True]:
            order=list(reversed(states)) if reverse else states
            mapping={f'opt_{i:02d}':bits for i,(bits,_) in enumerate(order)}
            criteria={f'opt_{i:02d}':text for i,(_,text) in enumerate(order)}
            plan.append({'kind':'decision','endpoint':endpoint,'metadata':{'doc_id':v['doc_id'],'view_id':v['view_id'],'mode':'choice_reverse' if reverse else 'choice_forward','mapping':mapping},
                         'payload':{'model':model,'input':inp,'questions':{'roles':{'type':'choice','instructions':rules+'\nMaterial role: '+role_material+'\nTool role: '+role_tool,'criteria':criteria}}}})
    freeze(out,plan,{'purpose':'semantic role-state factorization and approximate Q63 necessary-condition screening',
                    'views_sha256':sha(a.root/'views.json'),'screening_threshold_grid':[.01,.05,.1,.2,.5],
                    'role_truth_note':'Direct noul is an internal comparator, not external role ground truth.'})


if __name__=='__main__':main()
