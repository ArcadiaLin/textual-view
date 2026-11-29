"""Separate summary information from original-length metadata for Q64."""
import argparse
import asyncio
import json
import re
from pathlib import Path

from api import credentials,execute,freeze,sha

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('root',type=Path)
    a=p.parse_args();credentials(ROOT);out=a.root/'material-ablation'
    if a.action=='run':asyncio.run(execute(out,4));return
    source=json.loads((a.root/'decision-materialized/plan.json').read_text())
    plan=[]
    for row in source:
        if row['metadata']['query_id']!=64:continue
        for mode in ['digest_only','length_only']:
            item=json.loads(json.dumps(row));item.pop('request_id',None)
            content=item['payload']['input']
            if mode=='digest_only':
                content=re.sub(r'\nOriginal field-view length in characters: \d+','',content)
            else:
                parts=content.split('\n\n')
                content=parts[0]
                for side,part in zip(['Left','Right'],parts[1:]):
                    length=re.search(r'Original field-view length in characters: (\d+)',part).group(1)
                    content+=f'\n\n[{side} Record: length metadata only]\nOriginal field-view length in characters: {length}. No text content is provided.'
            item['payload']['input']=content;item['metadata']['mode']=mode;plan.append(item)
    freeze(out,plan,{'purpose':'Q64 representation ablation; length is a proxy, not semantic sufficiency',
                    'source_plan_sha256':sha(a.root/'decision-materialized/plan.json')})


if __name__=='__main__':main()
