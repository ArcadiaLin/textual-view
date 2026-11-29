"""GPU-isolated Qwen reranker probe using the model card's yes/no readout."""
import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tasks", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="/models/reranker")
    p.add_argument("--batch-size", type=int, default=4)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    tasks = json.loads(a.tasks.read_text())
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, dtype=torch.bfloat16,
                                               attn_implementation="sdpa").to("cuda").eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    false_id, true_id = tokenizer.convert_tokens_to_ids("no"), tokenizer.convert_tokens_to_ids("yes")
    assert false_id != true_id and false_id != tokenizer.unk_token_id and true_id != tokenizer.unk_token_id
    manifest = {"model": a.model, "model_config_sha256": hashlib.sha256((Path(a.model) / 'config.json').read_bytes()).hexdigest(),
                "tasks_sha256": hashlib.sha256(a.tasks.read_bytes()).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "torch": torch.__version__, "transformers": importlib.metadata.version('transformers'),
                "gpu": torch.cuda.get_device_name(), "batch_size": a.batch_size, "dtype": "bfloat16", "attention": "sdpa",
                "model_load_seconds": load_seconds, "readout": "sigmoid(logit_yes-logit_no); not assumed calibrated"}
    (a.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    for mode in ['retrieval_default', 'predicate_aligned']:
        phase = time.perf_counter()
        ids = []
        for task in tasks:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query' if mode == 'retrieval_default' else (
                task['rules'] + '\nJudge whether the supplied Document satisfies the Query condition. ' +
                ('Document is Right; the Query includes Left. Preserve their original roles.' if task['op'] == 'join' else 'Document is the record being filtered.'))
            query = task['condition'] + ('\n[Left Record]\n' + task['left_text'] if task['op'] == 'join' else '')
            document = task['right_text'] if task['op'] == 'join' else task['left_text']
            text = prefix + f'<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}' + suffix
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) > 8192:
                raise ValueError(f"Input exceeds frozen limit: {task['task_id']}; no silent truncation")
            ids.append(tokens)
        with (a.output / 'scores.jsonl').open('a') as f, torch.inference_mode():
            for i in range(0, len(tasks), a.batch_size):
                chunk = ids[i:i + a.batch_size]
                inputs = tokenizer.pad({'input_ids': chunk}, padding=True, return_tensors='pt').to('cuda')
                torch.cuda.synchronize()
                before = time.perf_counter()
                logits = model(**inputs, logits_to_keep=1).logits[:, -1, :]
                raw = (logits[:, true_id].float() - logits[:, false_id].float())
                values = raw.sigmoid().cpu().tolist()
                raw_values = raw.cpu().tolist()
                torch.cuda.synchronize()
                seconds = time.perf_counter() - before
                for j, (value, logit) in enumerate(zip(values, raw_values)):
                    task = tasks[i + j]
                    f.write(json.dumps({'task_id': task['task_id'], 'query_id': task['query_id'], 'mode': mode,
                                        'score': value, 'logit': logit, 'input_tokens': len(chunk[j]),
                                        'batch_id': i // a.batch_size, 'batch_size': len(chunk), 'batch_seconds': seconds}) + '\n')
                f.flush()
                if i % 64 == 0:
                    print(json.dumps({'mode': mode, 'done': i + len(chunk), 'total': len(tasks)}), flush=True)
        print(json.dumps({'mode': mode, 'phase_seconds': time.perf_counter() - phase,
                          'input_tokens': sum(map(len, ids)), 'peak_memory_bytes': torch.cuda.max_memory_allocated()}), flush=True)


if __name__ == '__main__':
    main()
