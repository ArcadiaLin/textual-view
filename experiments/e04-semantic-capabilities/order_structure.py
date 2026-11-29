"""Test necessary conditions for exact strict-scalar representation of labels."""
import argparse
import itertools
import json
from pathlib import Path

from api import sha


def main(root):
    result=[]
    for path in [root/'ordering/tasks.json',root/'ordering-more/tasks.json']:
        rows=json.loads(path.read_text())
        for cohort in sorted({str(r['cohort'])for r in rows}):
            rs=[r for r in rows if str(r['cohort'])==cohort]
            ids=sorted({r['left_doc_id']for r in rs})
            y={(r['left_doc_id'],r['right_doc_id']):r['label_qwen']for r in rs if r['label_qwen']is not None}
            permutations=list(itertools.permutations(ids,3))
            trans=[(a,b,c)for a,b,c in permutations if y.get((a,b))==1 and y.get((b,c))==1 and y.get((a,c))==0]
            def incomparable(a,b):return y.get((a,b))==0 and y.get((b,a))==0
            inc=[(a,b,c)for a,b,c in permutations if incomparable(a,b)and incomparable(b,c)and(y.get((a,c))==1 or y.get((c,a))==1)]
            result.append({'source':path.parent.name,'cohort':cohort,'known_edges':len(y),
                           'irreflexivity_violations':sum(y.get((a,a))==1 for a in ids),
                           'antisymmetry_violations':sum(y.get((a,b))==1 and y.get((b,a))==1 for a,b in itertools.combinations(ids,2)),
                           'transitivity_violations':len(trans),'incomparability_transitivity_violations':len(inc),
                           'transitivity_examples':trans[:2],'incomparability_examples':inc[:2],
                           'input_sha256':sha(path)})
    (root/'ordering-structure.json').write_text(json.dumps({'cohorts':result,'source_sha256':sha(__file__),
                'interpretation':'A transitivity violation forbids any exact strict scalar > representation of these frozen labels. This diagnoses the reference protocol, not objective semantic nontransitivity. Missing labels are never imputed.'},indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
