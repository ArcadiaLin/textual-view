"""Pointwise and adaptive pair/setwise heap comparisons on identical full texts."""
import argparse
import asyncio
import json
from math import log2
from pathlib import Path
import random
import sys

from live import ROOT, credentials, execute, freeze, item, sha
sys.path.insert(0, str(ROOT/'experiments/e04-semantic-capabilities'))
from order_probe import LEVELS


INSTRUCTION = ('Choose the product description that is most detailed and specific among the supplied candidates. '
               'Judge only the description text itself, using concrete specifications, attributes and supported uses. '
               'Do not assess product quality, usefulness, or relevance to a particular shopping need. '
               'Choose exactly one candidate; this is a relative ranking task, not a test of absolute sufficiency.')


def heap_topk(order, k, mode):
    """Yield candidate groups, receive winning ID. Pairwise uses a binary heap.

    Setwise c compares parent + c-1 children once. Pairwise c=2 scans the two
    children in a binary heap; it is NOT the degenerate unary-heap baseline.
    """
    a = list(order)
    branch = 2 if mode == 2 else mode-1
    def sift(i):
        while True:
            indices = list(range(branch*i+1, min(branch*i+branch+1, len(a))))
            if not indices:
                return
            if mode == 2:
                best = i
                for child in indices:
                    winner = yield [a[best],a[child]]
                    assert winner in [a[best],a[child]]
                    if winner == a[child]:
                        best = child
            else:
                candidates = [i]+indices
                winner = yield [a[j] for j in candidates]
                assert winner in [a[j] for j in candidates]
                best = next(j for j in candidates if a[j] == winner)
            if best == i:
                return
            a[i],a[best] = a[best],a[i]
            i = best
    for i in range((len(a)-2)//branch,-1,-1):
        yield from sift(i)
    output = []
    for j in range(min(k,len(a))):
        output.append(a[0])
        a[0] = a[-1];a.pop()
        if a and j+1 < k:
            yield from sift(0)
    return output


def choice(group, texts, mode, metadata):
    mapping = {f'opt_{i:02d}': doc for i,doc in enumerate(group)}
    row = item([], mode, {'selection':{'type':'choice','instructions':INSTRUCTION,
                                     'criteria':{key:texts[doc] for key,doc in mapping.items()}}},
               'Compare the supplied product descriptions.')
    row['metadata'] = {**metadata,'mode':mode,'mapping':mapping}
    return row


def load(directory):
    plans=json.loads((directory/'plan.json').read_text())
    responses={r['request_id']:r for r in map(json.loads,(directory/'responses.jsonl').read_text().splitlines()) if 'error_type'not in r}
    assert len(plans)==len(responses),'Incomplete/failed stage; explicit recovery required'
    return [(p,responses[p['request_id']])for p in plans]


def snapshot(directory, metadata):
    metadata['selection_source_sha256']=sha(__file__)
    target=directory/'sources';target.mkdir()
    for path in [Path(__file__),Path(__file__).with_name('live.py')]:
        (target/path.name).write_bytes(path.read_bytes())


async def run(out):
    tasks_path=ROOT/'runs/semantic-capabilities/v1/tasks.json'
    tasks=[t for t in json.loads(tasks_path.read_text())if t['query_id']==64]
    texts={t['left_doc_id']:t['left_text']for t in tasks};ids=sorted(texts)
    reference={(t['left_doc_id'],t['right_doc_id']):t['label_qwen']for t in tasks}
    rng=random.Random(20261129);shuffled=ids[:];rng.shuffle(shuffled)
    orders=[ids,list(reversed(ids)),shuffled]
    out.mkdir(parents=True,exist_ok=True)
    (out/'inputs.json').write_text(json.dumps({'source_sha256':sha(tasks_path),'texts':texts,'orders':orders,
                                              'reference':[[a,b,y]for(a,b),y in reference.items()],
                                              'quality':'derived reference win-count utility; not a ground-truth total order'},ensure_ascii=False,indent=2)) if not (out/'inputs.json').exists() else None
    static=[]
    for doc in ids:
        for mode in ['score','noul']:
            q={'type':'score','instructions':'Rate how detailed and specific the supplied product description itself is. Use the same fixed rubric for every record. Do not assess quality, usefulness or product relevance.','criteria':LEVELS}if mode=='score'else{
                'type':'noul','instructions':'Does this product description provide detailed and specific information beyond generic marketing? Judge only supplied text.',
                'criteria':{'true_description':'The description is detailed and specific.','false_description':'The description is not detailed and specific.'}}
            row=item([],mode,{'value':q},texts[doc]);row['metadata']={'mode':mode,'doc':doc};static.append(row)
    for i,left in enumerate(ids):
        for right in ids[i+1:]:
            for reverse in [False,True]:
                static.append(choice([right,left]if reverse else[left,right],texts,'all_pairs',{'pair':[left,right],'reverse':reverse}))
    stage=out/'static'
    if not stage.exists():
        metadata={'seed':20261129,'tasks_sha256':sha(tasks_path),'selection_source_sha256':sha(__file__)}
        freeze(stage,static,metadata);snapshot(stage,metadata)
    assert json.loads((stage/'manifest.json').read_text())['metadata']['selection_source_sha256']==sha(__file__)
    await execute(stage,concurrency=4)
    load(stage)
    generators={};pending={};tops={};history=[]
    for perm,order in enumerate(orders):
        for mode in [2,3,5]:
            key=f'order{perm}_choice{mode}'
            gen=heap_topk(order,3,mode);generators[key]=gen;pending[key]=next(gen)
    step=0
    while pending:
        stage=out/f'round-{step:02d}'
        plan=[choice(group,texts,'heap',{'strategy':key,'step':step,'arity':int(key[-1])})for key,group in pending.items()]
        if not stage.exists():
            freeze(stage,plan,{'selection_source_sha256':sha(__file__),'adaptive_stage':step,'input_sha256':sha(out/'inputs.json')})
            snapshot(stage,{})
        assert json.loads((stage/'manifest.json').read_text())['metadata']['selection_source_sha256']==sha(__file__)
        await execute(stage,concurrency=4)
        observed=load(stage);pending={}
        for p,r in observed:
            key=p['metadata']['strategy'];distribution=r['parsed']['selection']
            opt=max(distribution,key=distribution.get);winner=p['metadata']['mapping'][opt]
            history.append({'strategy':key,'candidates':list(p['metadata']['mapping'].values()),'winner':winner,
                            'probability':distribution[opt],'input_tokens':r['response']['usage']['total_input_tokens']})
            try:
                pending[key]=generators[key].send(winner)
            except StopIteration as done:
                tops[key]=done.value
        step+=1
    utility={a:sum(reference[(a,b)]for b in ids if b!=a)for a in ids}
    def quality(top):
        dcg=lambda order:sum((2**utility[x]-1)/log2(i+2)for i,x in enumerate(order))
        ideal=sorted(ids,key=lambda x:(-utility[x],x))[:3]
        excluded=[x for x in ids if x not in top]
        return {'top3':top,'reference_win_count_ndcg3':dcg(top)/dcg(ideal),
                'excluded_beats_selected':sum(reference[(b,a)]for a in top for b in excluded)}
    report={'reference_win_counts':utility,'strategies':{},'static_attempts':len(static),'adaptive_attempts':len(history),
            'history':history,'comparability':'descriptive degree vs absolute-event probability vs group preference; conditional empirical comparisons only'}
    for mode in ['score','noul']:
        rr=[(p,r)for p,r in load(out/'static')if p['metadata']['mode']==mode]
        scores={p['metadata']['doc']:r['parsed']['value']['score']if mode=='score'else r['parsed']['value']for p,r in rr}
        top=sorted(ids,key=lambda x:(-scores[x],x))[:3]
        report['strategies'][mode]={**quality(top),'calls':len(rr),'input_tokens':sum(r['response']['usage']['total_input_tokens']for p,r in rr),'values':scores}
    pair_winners={}
    for p,r in load(out/'static'):
        if p['metadata']['mode']=='all_pairs':
            pair=tuple(p['metadata']['pair']);rev=p['metadata']['reverse'];dist=r['parsed']['selection']
            pair_winners[pair,rev]=p['metadata']['mapping'][max(dist,key=dist.get)]
    flips=[list(pair)for pair,rev in pair_winners if not rev and pair_winners[pair,False]!=pair_winners[pair,True]]
    def beats(a,b):
        pair=tuple(sorted([a,b]));return pair_winners[pair,False]==a
    cycles=[list(triple)for triple in __import__('itertools').combinations(ids,3)if (beats(triple[0],triple[1])and beats(triple[1],triple[2])and beats(triple[2],triple[0]))or(beats(triple[1],triple[0])and beats(triple[2],triple[1])and beats(triple[0],triple[2]))]
    report['all_pairs']={'position_flip_pairs':flips,'forward_cycles':cycles,'calls':56,
                         'input_tokens':sum(r['response']['usage']['total_input_tokens']for p,r in load(out/'static')if p['metadata']['mode']=='all_pairs')}
    for key,top in tops.items():
        hh=[h for h in history if h['strategy']==key]
        report['strategies'][key]={**quality(top),'calls':len(hh),'input_tokens':sum(h['input_tokens']for h in hh)}
    (out/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items()if k!='history'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();credentials(ROOT)
    asyncio.run(run(a.output))
