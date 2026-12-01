"""Model-only scorer in a container with public D inputs and no label mount."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import time

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def file_hash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def pair(prompt):
    beginning='[Condition]\n'
    if not prompt.startswith(beginning):raise ValueError('unknown E2 prompt')
    marker='\n\n[Record Fields]\n' if '\n\n[Record Fields]\n' in prompt else '\n\n[Left Record '
    condition,text=prompt[len(beginning):].split(marker,1)
    text=marker.lstrip()+text
    text=text.rsplit('\n\n[Task]\n',1)[0]
    return condition,text


def main():
    t=time.time();cpu=time.process_time()
    path=Path('/model')
    assert not list(Path('/inputs').glob('*.labels.jsonl')),'model worker must have no labels'
    hashes={p.name:file_hash(p) for p in path.iterdir() if p.is_file() and p.suffix in ['.json','.safetensors','.model']}
    torch.manual_seed(20261130)
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    inputs=[]
    for p in sorted(Path('/inputs').glob('*.jsonl')):
        inputs.extend(json.loads(line) for line in p.open())
    model_ready=time.time()
    with Path('/work/bge22.scores.jsonl').open('w') as f:
        for start in range(0,len(inputs),16):
            batch=inputs[start:start+16]
            pairs=[pair(r['prompt']) for r in batch]
            # Tokenization is lossless: over-limit examples are explicitly unresolved.
            encoded=tokenizer(pairs,truncation=False,padding=False)
            eligible=[i for i,ids in enumerate(encoded['input_ids']) if len(ids)<=8192]
            scores={}
            before=time.time()
            if eligible:
                padded=tokenizer.pad([{k:v[i] for k,v in encoded.items()} for i in eligible],padding=True,return_tensors='pt').to('cuda')
                with torch.inference_mode():
                    values=model(**padded).logits.reshape(-1).float().cpu().tolist()
                scores=dict(zip(eligible,values))
            elapsed=time.time()-before
            for i,row in enumerate(batch):
                out={'id':row['id'],'qid':row['qid'],'role':row['role'],'score':scores.get(i),'input_tokens':len(encoded['input_ids'][i]),'batch':start//16,'batch_model_wall_seconds':elapsed,'over_limit':i not in eligible,'score_is_probability':False}
                f.write(json.dumps(out)+'\n')
            f.flush()
            print(json.dumps({'scored':min(start+16,len(inputs)),'total':len(inputs),'elapsed_seconds':round(time.time()-t,2)}),flush=True)
    result={'model':'/srv/models/reranker/BAAI/bge-reranker-v2-m3','model_hashes':hashes,'dtype':'bfloat16','device':'A800 GPU3','batch':16,'max_tokens_including_special':8192,'truncation':False,'started_at':t,'finished_at':time.time(),'load_and_hash_wall_seconds':model_ready-t,'total_active_wall_seconds':time.time()-t,'cpu_core_seconds':time.process_time()-cpu,'versions':{p:importlib.metadata.version(p) for p in ['torch','transformers']},'source_sha256':file_hash(Path(__file__)),'isolation':'container mounts /inputs with no labels, /model readonly, /app source, /work outputs; no E2 or host root mount'}
    result['torch_process_peak_allocated_GPU_bytes']=torch.cuda.max_memory_allocated()
    for filename in ['cpu.stat','memory.peak']:
        cg=Path('/sys/fs/cgroup')/filename
        result['container_'+filename]=cg.read_text() if cg.exists() else None
    Path('/work/bge22.run.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
