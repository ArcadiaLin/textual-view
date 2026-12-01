import json
from pathlib import Path
import unittest
import asyncio
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import lab
import e2_prompts as p
from uncertainty import paired_intervals
from policy22 import plan
import trial22
from report_measure22 import export_file
from token_counts import sequence_length
from metrics22 import complete_metrics


class ContractTests(unittest.TestCase):
    def test_field_permissions(self):
        q = {'filter':'Does {description_json} mention blue?'}
        text = p.build_filter_prompt(q,{'description_json':'["blue"]','product_title':'FORBIDDEN-TITLE'})
        self.assertIn('blue',text)
        self.assertNotIn('FORBIDDEN-TITLE',text)

    def test_direction_preserved(self):
        q = {'datasets':['products as a','products as b'],'filter':'{a.product_title} is newer than {b.product_title}'}
        text = p.build_join_prompt(q,{'product_title':'LEFT'},{'product_title':'RIGHT'})
        self.assertLess(text.index('LEFT'),text.index('RIGHT'))
        self.assertIn('[a.product_title]',text)

    def test_missing_and_nested_rendering(self):
        self.assertEqual(p.render_field_value('details_json',None),'(empty)')
        self.assertEqual(p.render_field_value('features_json','["a","b"]'),'- a\n- b')

    def test_no_implicit_negative(self):
        for response in [None,'','unknown','not found']:
            self.assertIsNone(p.parse_verdict(response))
        self.assertEqual(p.parse_verdict('<answer>FALSE</answer>'),0)

    def test_single_global_group_assignment(self):
        rows = json.loads((lab.RUN/'preflight/entities.json').read_text())
        assignments = {}
        for row in rows:
            previous = assignments.setdefault(row['group'],row['role'])
            self.assertEqual(previous,row['role'])
            self.assertEqual(lab.split(row['group']),row['role'])

    def test_complete_cartesian_development(self):
        for role in ['fit','cal','select']:
            rows=list(lab.jsonl(lab.RUN/f'development/inputs/Q063-{role}.jsonl'))
            pairs=[tuple(row['groups']) for row in rows]
            entities={x for pair in pairs for x in pair}
            self.assertEqual(set(pairs),{(a,b) for a in entities for b in entities})
            self.assertEqual(len(pairs),len(set(pairs)))
            labels=list(lab.jsonl(lab.RUN/f'development/inputs/Q063-{role}.labels.jsonl'))
            self.assertEqual({r['id'] for r in rows},{r['id'] for r in labels})

    def test_validation_labels_not_in_dev_mount(self):
        files=list((lab.RUN/'development/inputs').glob('*'))
        self.assertTrue(files)
        self.assertFalse(any('validation' in f.name for f in files))
        for f in files:
            if '.labels.' not in f.name:
                for row in lab.jsonl(f):
                    self.assertNotIn('label',row)
                    self.assertNotIn('embeddings',row)

    def test_paired_uncertainty_zero_for_identical_outputs(self):
        result=paired_intervals([['a'],['b'],['c']],[0,1,1],[1,1,0],[1,1,0],repetitions=100)
        for row in result['intervals']:
            self.assertEqual(row['descriptive_95'],[0,0])
        self.assertFalse(result['meets_entity_count_floor'])

    def test_self_join_bootstrap_preserves_constant_improvement(self):
        result=paired_intervals([['a','a'],['a','b'],['b','a'],['b','b']],[0,0,0,0],[1,1,1,1],[0,0,0,0],repetitions=100)
        self.assertEqual(result['intervals'][0]['point'],-1)
        self.assertEqual(result['intervals'][0]['descriptive_95'],[-1,-1])

    def test_policy_routes_within_each_query(self):
        rows=[{'id':f'{q}-{i}','qid':q} for q in [28,44] for i in range(4)]
        scores={r['id']:{'score':-1} for r in rows}
        profile={'global':{'eligible':True,'P_positive':.1,'P_9B_error':.2}}
        out=plan(rows,[0]*8,scores,profile,0,.5)
        for q in [28,44]:self.assertEqual(sum(r['route_9B'] for r in out if r['qid']==q),2)
        self.assertTrue(all(r['prediction'] is None for r in out if r['route_9B']))

    def test_policy_forces_unknown_and_rejects_gold_inputs(self):
        rows=[{'id':'x','qid':28}]
        scores={'x':{'score':None}}
        out=plan(rows,[0],scores,{},0,0)
        self.assertTrue(out[0]['route_9B'])
        self.assertIsNone(out[0]['prediction'])
        with self.assertRaises(ValueError):plan([dict(rows[0],label=1)],[0],scores,{},0,0)

    def test_real_client_budget_preserves_unresolved(self):
        requests=[]
        class Response:
            status_code=200
            def json(self):return {'choices':[{'message':{'content':'<answer>TRUE</answer>'},'finish_reason':'stop'}]}
        class Client:
            def __init__(self,**kw):pass
            async def __aenter__(self):return self
            async def __aexit__(self,*a):pass
            async def post(self,url,json):requests.append(json);return Response()
        rows=[{'id':str(i),'qid':28,'system':'fixed semantic rules','prompt':'allowed fields'} for i in range(2)]
        decisions=[{'route_9B':True,'prediction':None} for _ in rows]
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(trial22.httpx,'AsyncClient',Client),patch.object(trial22,'Path',lambda p:Path(directory)/Path(p).name):
                calls=asyncio.run(trial22.execute(SimpleNamespace(call_cap=1,endpoint='http://unused'),rows,decisions))
            dispatches=list(lab.jsonl(Path(directory)/'dispatches.jsonl'))
            self.assertEqual(len(dispatches),1)
        self.assertEqual(calls,1)
        self.assertEqual(sum(r['prediction'] is None for r in decisions),1)
        self.assertEqual(requests[0]['messages'][0]['content'],'fixed semantic rules')
        self.assertFalse(requests[0]['chat_template_kwargs']['enable_thinking'])

    def test_artifact_export_handles_protected_container_files(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'root-owned.json';target=Path(directory)/'copy.json'
            source.write_text('{"saved":true}\n')
            with patch('report_measure22.os.link',side_effect=PermissionError('protected hardlink')):export_file(source,target)
            self.assertEqual(source.read_bytes(),target.read_bytes())
            export_file(source,target)
            self.assertEqual(source.read_bytes(),target.read_bytes())

    def test_token_count_uses_ids_not_batchencoding_keys(self):
        self.assertEqual(sequence_length({'input_ids':[11,22,33],'attention_mask':[1,1,1]}),3)
        self.assertEqual(sequence_length([11,22,33]),3)
        self.assertEqual(sequence_length({'input_ids':[[11,22,33]]}),3)

    def test_zero_positive_metrics_do_not_claim_perfect_recall(self):
        metrics=complete_metrics([0,0],[0,0])
        self.assertIsNone(metrics['recall'])
        self.assertIsNone(metrics['F1'])
        self.assertEqual(complete_metrics([1,0],[0,0])['recall'],0)
        with self.assertRaises(ValueError):complete_metrics([1],[None])


if __name__=='__main__': unittest.main()
