"""Label-free full-field embedding control on two common views (19 predicates).

One local GPU service, serial batches; all document encoding is counted once.
Raw HTTP responses are gzip-preserved; no automatic retry after ambiguous failure.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
import pandas as pd

from metrics import summary
from prepare import E2,render_field_value,snapshot,sha


def run(root):
    out=root/'embedding';out.mkdir(exist_ok=True)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    model_info=json.load(opener.open('http://127.0.0.1:8002/v1/models',timeout=10))
    metas=[m for m in json.loads((root/'queries.json').read_text())if m['columns']in [['description_json'],['review_text']]]
    inputs=[];views={}
    for table,col in [('products_sf1000','description_json'),('reviews_sf1000','review_text')]:
        df=pd.read_parquet(E2/f'data/slices/{table}.parquet')
        texts=[render_field_value(col,v)for v in df[col]];start=len(inputs);inputs.extend(texts)
        views[(table,col)]=(start,len(inputs))
    document_count=len(inputs);queries={}
    for m in metas:
        for name,text in [('raw',m['query']),('anchor',m['anchor']),('instruct','Instruct: Given a filtering condition, retrieve records satisfying the condition based only on supplied text.\nQuery:'+m['query'])]:
            queries[m['qid'],name]=len(inputs);inputs.append(text)
    plan=[{'start':i,'input':inputs[i:i+64]}for i in range(0,len(inputs),64)]
    plan_path=out/'plan.json';digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
    if not plan_path.exists():
        plan_path.write_text(json.dumps(plan,ensure_ascii=False));snapshot(out)
        (out/'manifest.json').write_text(json.dumps({'plan_hash':digest(plan),'model':model_info,'document_count':document_count,
            'query_count':len(inputs)-document_count,'views':[{'table':t,'column':c,'range':r}for(t,c),r in views.items()],
            'source_sha256':sha(Path(__file__)),'quality':'19 common-field queries only; local GPU cost separate from CPU lexical indexing'},indent=2))
    assert digest(plan)==json.loads((out/'manifest.json').read_text())['plan_hash']
    assert sha(Path(__file__))==json.loads((out/'manifest.json').read_text())['source_sha256']
    vectors=[];ledger=[]
    for number,p in enumerate(plan):
        response_path=out/f'response-{number:04d}.json.gz';intent=out/f'intent-{number:04d}.json';metadata_path=out/f'request-{number:04d}.json'
        if response_path.exists():
            raw=gzip.decompress(response_path.read_bytes());body=json.loads(raw)
        else:
            assert not intent.exists(),f'Unresolved intent {number}; reconcile before resending'
            payload={'model':'qwen3-embedding-8b','input':p['input'],'encoding_format':'float'}
            intent.write_text(json.dumps({'request_hash':digest(payload),'start':p['start'],'time':time.time()}))
            before=time.perf_counter()
            request=urllib.request.Request('http://127.0.0.1:8002/v1/embeddings',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            raw=opener.open(request,timeout=120).read();body=json.loads(raw)
            assert len(body['data'])==len(p['input'])
            response_path.write_bytes(gzip.compress(raw))
            metadata_path.write_text(json.dumps({'seconds':time.perf_counter()-before,'usage':body.get('usage'),
                                                 'response_sha256':hashlib.sha256(raw).hexdigest(),'input_count':len(p['input'])}))
        batch=np.array([row['embedding']for row in sorted(body['data'],key=lambda x:x['index'])],dtype=np.float32)
        assert batch.ndim==2 and batch.shape[0]==len(p['input'])and np.isfinite(batch).all()
        vectors.append(batch);ledger.append(json.loads(metadata_path.read_text()))
        if (number+1)%16==0:print(json.dumps({'completed_batches':number+1,'total_batches':len(plan)}),flush=True)
    matrix=np.vstack(vectors);matrix/=np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-12)
    np.save(out/'vectors.npy',matrix);reports=[]
    for m in metas:
        a=dict(np.load(root/f"Q{m['qid']:03d}"/'features.npz'));mask=a['split']=='test';start,end=views[m['table'],m['columns'][0]]
        scores={}
        for name in ['raw','anchor','instruct']:
            score=matrix[start:end]@matrix[queries[m['qid'],name]];scores[name]=score
            reports.append({'qid':m['qid'],'method':'embedding_'+name,'query_split':m['query_split'],
                            'full':summary(a['y'],score,a['ids']),'test':summary(a['y'][mask],score[mask],a['ids'][mask])})
        np.savez_compressed(out/f"Q{m['qid']:03d}.npz",**scores)
    (out/'analysis.json').write_text(json.dumps(reports,indent=2))
    (out/'cost.json').write_text(json.dumps({'http_requests':len(plan),'encoded_texts':len(inputs),'document_views':document_count,
        'known_input_tokens':sum(r['usage'].get('prompt_tokens',r['usage'].get('total_tokens',0))for r in ledger),
        'request_seconds_sum':sum(r['seconds']for r in ledger),'cold_cache':True,'gpu_usd':None,
        'note':'No per-query encoding of the same full-field record; raw responses preserved. Not a throughput benchmark.'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
