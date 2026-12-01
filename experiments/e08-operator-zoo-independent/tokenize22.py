"""CPU-only observable input lengths; never runs model inference or reads labels."""
from pathlib import Path
import importlib.metadata
import json
import time

from transformers import AutoTokenizer
from token_counts import sequence_length


def main():
    t=time.time();cpu=time.process_time()
    tokenizer=AutoTokenizer.from_pretrained('/model',local_files_only=True)
    ready=time.time();count=0
    with Path('/work/qwen-input-tokens.jsonl').open('w') as f:
        for p in sorted(Path('/inputs').glob('Q*.jsonl')):
            if '.labels.' in p.name:raise RuntimeError('labels exposed')
            for line in p.open():
                r=json.loads(line)
                if any(k in r for k in ['y','label','gold','qwen','verdict']):raise RuntimeError('forbidden input')
                messages=[{'role':'system','content':r['system']},{'role':'user','content':r['prompt']}]
                encoded=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
                f.write(json.dumps({'id':r['id'],'qid':r['qid'],'input_tokens':sequence_length(encoded),'model_calls':0})+'\n')
                count+=1
    Path('/work/tokenization.json').write_text(json.dumps({'rows':count,'GPU_devices_requested':0,'model_inference_calls':0,'wall_seconds':time.time()-t,'tokenizer_load_wall_seconds':ready-t,'CPU_core_seconds':time.process_time()-cpu,'transformers_version':importlib.metadata.version('transformers'),'scope':'program timing excludes container startup/import; container start/finish separately recorded'},indent=2)+'\n')
    print(json.dumps({'tokenized':count,'model_calls':0,'CPU_core_seconds':time.process_time()-cpu}))


if __name__=='__main__':main()
