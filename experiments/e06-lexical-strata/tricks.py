"""Second exploratory round: query-defined groups, local spans and structured constraints.

Written after first-round diagnostics; reused record holdout is exploratory.
Functions never accept labels. Unknown/missing parse values are not evidence of truth.
"""
import argparse
from collections import Counter
import difflib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from features import tokens
from fit import draw,load
from metrics import summary,buckets
from prepare import E2,snapshot,sha

GROUPS={
0:['paper cardstock scrapbooking embossing stenciling card die'],1:['kid child children adult age','not no never warning hazard choking'],
6:['ship shipping delivery deliver arrived arrive shipment','problem late delay delayed slow damaged missing lost wrong never'],
18:['ship delivery arrive order received','week weeks days month'],19:['ship delivery arrive order received','week weeks days month'],
20:['arrived received delivered package order','not never missing lost'],21:['broken problem damage wrong defective','replace replacement replaced company service','quick fast immediately swift promptly'],
22:['color colour','wrong incorrect different','received delivered arrived sent'],23:['quantity count pieces pack items','wrong missing fewer more less','received delivered sent arrived'],
24:['broken damage damaged cracked shattered','received delivery arrived package box'],
25:['upgrade previous old replace version before','better improvement improved satisfied happy love'],
26:['upgrade previous old replace version before','not worse disappointed disappointing bad'],
28:['glue adhesive','wood wooden'],29:['book books paperback hardcover author pages'],
30:['good great quality love','but however though unfortunately','my fit suitable need situation'],
31:['good great useful quality','expensive price overpriced worth money cost'],32:['good great','better prefer alternative instead other'],
33:['recommend recommended recommendation','not never no avoid'],34:['good great love excellent bad poor terrible hate disappointed'],
35:['my own personal','use used using fit attach attached accessory setup'],
47:['christmas birthday halloween easter wedding holiday holidays occasion seasonal party'],
48:['first initially started months weeks days time later','broke stopped degraded deteriorated worn failed bad'],
49:['good great positive pros love','bad negative cons problem disappointed','but however although though'],
50:['fabric seam thread edge','fray unravel','glue adhesive seal'],56:['primer filler filling','gray grey'],
57:['spray paint','plastic'],58:['3d printer printing filament'],
}
POS=set('good great excellent perfect love best recommend amazing useful happy satisfied wonderful'.split())
NEG=set('bad poor broken wrong disappointed disappointing expensive problem difficult worse useless terrible hate defective'.split())


def sentiment(text):
    words=re.findall(r"\w+",text.lower());value=0
    for i,w in enumerate(words):
        s=int(w in POS)-int(w in NEG)
        if set(words[max(0,i-3):i])&{'not','no','never','without'}:s=-s
        value+=s
    return value/max(len(words),1)**.5


def minspan(ts,groups):
    """Minimum token window with at least one member of every query group."""
    if not groups:return 0
    matched=[{i for i,g in enumerate(groups)if t in g}for t in ts]
    counts=Counter();left=0;best=len(ts)+1
    for right,hits in enumerate(matched):
        counts.update(hits)
        while len(counts)==len(groups):
            best=min(best,right-left+1)
            for g in matched[left]:
                counts[g]-=1
                if not counts[g]:del counts[g]
            left+=1
    return best if best<=len(ts)else 0


def detail(row):
    try:return json.loads(str(row.get('details_json','{}')))
    except (ValueError,TypeError):return {}


def structural(qid,row,text):
    """Predicate-specific low-cost proxies. Return NaN for unavailable parsers."""
    d=detail(row);out={}
    if qid==2:
        out['parser']=float(not any('dimension'in k.lower() for k in d))
    if qid==5:
        out['parser']=float(bool(re.search('[\U0001F300-\U0001FAFF\u2600-\u27BF]',text)))
        out['pictographic_broad']=float(bool(re.search('[\U0001F000-\U0001FAFF\u2300-\u2BFF\u00A9\u00AE]',text)))
    if qid in [10,36,37,11,13]:
        if qid==10:
            ranks=d.get('Best Sellers Rank',{})
            values=[float(str(x).replace(',',''))for x in ranks.values()if str(x).replace(',','').isdigit()]if isinstance(ranks,dict)else[]
            out['parser']=float(any(0<x<=500 for x in values))
            out['margin']=500-min(values)if values else -1e6
        elif qid==36:
            match=re.search(r'\b(?:19|20)\d{2}\b',str(d.get('Date First Available','')))
            out['parser']=float(int(match[0])<2010)if match else 0.
        elif qid==37:
            a,b=str(d.get('Manufacturer','')).strip().lower(),str(d.get('Brand','')).strip().lower()
            out['parser']=float(bool(a and b and a==b))
            out['name_similarity']=difflib.SequenceMatcher(None,a,b).ratio()if a and b else 0.
        elif qid==11:
            match=re.search(r'([\d.]+)\s*(pounds?|lbs?|ounces?|oz|kilograms?|kg|grams?|g)\b',str(d.get('Item Weight','')),re.I)
            if match:
                value=float(match[1]);unit=match[2].lower()
                pounds=value if unit.startswith(('pound','lb'))else value/16 if unit.startswith(('ounce','oz'))else value*2.20462 if unit.startswith(('kilogram','kg'))else value/453.592
                out['parser']=float(pounds>10)
        elif qid==13:
            dims=' '.join(str(v)for k,v in d.items()if 'dimension'in k.lower())
            nums=[float(x)for x in re.findall(r'\d+(?:\.\d+)?',dims)]
            if nums:out['parser']=float(min(nums)<1)
    if qid in [9,14,17,44,46]:
        if qid==14:
            counts=[int(x)for x in re.findall(r'(\d+)\s*(?:different\s+|vibrant\s+|assorted\s+)?colo[u]?rs',text,re.I)]
            out['parser']=float(max(counts,default=0)>12)
        if qid==46:
            counts=[int(x)for x in re.findall(r'(\d+)\s*[- ]?\s*(?:pieces?|pcs?|items?|units?|packs?)\b',text,re.I)]
            out['parser']=float(max(counts,default=0)>50)
        if qid==17:
            counts=[int(x)for x in re.findall(r'(\d+)\s*(?:pieces?|pcs?|items?|components?)\b',str(d.get('Included Components','')),re.I)]
            out['parser']=float(max(counts,default=0)>10)
        if qid==9:
            m=re.search(r'(?:package\s+)?weight[^\d]{0,15}([\d.]+)\s*(pounds?|lbs?|ounces?|oz|kg|grams?|g)\b',text,re.I)
            if m:
                v=float(m[1]);u=m[2].lower();p=v if u.startswith(('pound','lb'))else v/16 if u.startswith(('ounce','oz'))else v*2.20462 if u=='kg'else v/453.592
                out['parser']=float(p<1)
        if qid==44:
            title=str(row.get('product_title',''));m=re.search(r'(\d+)\s*[- ]?\s*(?:pieces?|pcs?|items?|units?|packs?)\b',title,re.I)
            if m:
                detail_text=json.dumps(d);out['parser']=float(not re.search(r'\b'+m[1]+r'\b',detail_text))
    if qid in [18,19]:
        numbers={'one':1,'two':2,'three':3,'four':4,'a':1,'an':1}
        vals=[]
        for m in re.finditer(r'\b(\d+|one|two|three|four|a|an)\s+(days?|weeks?|months?)\b',text.lower()):
            value=float(m[1])if m[1].isdigit()else numbers[m[1]]
            days=value*(7 if m[2].startswith('week')else 30 if m[2].startswith('month')else 1)
            vals.append(days)
        out['parser']=float(max(vals,default=0)>(7 if qid==18 else 14))
    if qid==33:
        verified=str(row.get('verified_purchase','')).lower()in ['true','1']
        out['parser']=float(verified and bool(re.search(r"(?:not|never|don.t|wouldn.t)[\w\s']{0,20}recommend|avoid",text,re.I)))
    if qid==34:
        out['parser']=-sentiment(str(row.get('review_title','')))*sentiment(str(row.get('review_text','')))
    return out


def run(root):
    out=root/'tricks';out.mkdir(exist_ok=False);snapshot(out)
    metas=json.loads((root/'queries.json').read_text());tables={}
    reports=[]
    for m in metas:
        qid=m['qid'];a,X=load(root,m);mask=a['split']=='test';pool=np.flatnonzero(a['split']=='train')
        if m['table']not in tables:tables[m['table']]=pd.read_parquet(E2/f"data/slices/{m['table']}.parquet").set_index('doc_id')
        table=tables[m['table']];groups=[set(tokens(g))for g in GROUPS.get(qid,[m['anchor']])]
        scores={'group_coverage':[],'group_all':[],'local_window':[],'parser':[]};extras=[]
        for doc in a['ids']:
            row=table.loc[doc];text='\n'.join(__import__('prompts').render_field_value(c,row[c])for c in m['columns']);ts=tokens(text);seen=set(ts)
            coverage=sum(bool(seen&g)for g in groups)/len(groups);span=minspan(ts,groups)
            scores['group_coverage'].append(coverage);scores['group_all'].append(float(coverage==1));scores['local_window'].append(1/(1+span)if span else 0.)
            p=structural(qid,row,text);scores['parser'].append(p.get('parser',np.nan));extras.append(p)
        scores={name:np.array(v)for name,v in scores.items()}
        base=a['X'][:,m['features'].index('anchor_bm25_k1.2')]
        absence=any(t in m['query'].lower()for t in ['do not mention','does not say','does not clearly say','do not provide'])
        scores['query_direction']=-base if absence else base
        if np.isfinite(scores['parser']).any():
            scores['parser_missing']=np.isnan(scores['parser']).astype(float)
            scores['parser']=np.nan_to_num(scores['parser'],nan=.5)
        else:del scores['parser']
        for key in sorted({key for e in extras for key in e if key!='parser'}):
            scores[key]=np.array([e.get(key,0.)for e in extras])
        for name,s in scores.items():
            _,bs=buckets(a['y'],s)
            reports.append({'qid':qid,'method':name,'query_split':m['query_split'],'full':summary(a['y'],s,a['ids']),
                            'test':summary(a['y'][mask],s[mask],a['ids'][mask]),'buckets':bs,'training_labels':0})
        augmented=np.column_stack([X]+[rankdata(s)/len(s)for s in scores.values()])
        baseline=a['X'][:,m['features'].index('bm25_k0.6_b0.5')]
        for budget in [32,128]:
            for seed in [20261130,20261131,20261132]:
                idx=draw(pool,baseline,budget,seed+qid,'rank_cover')
                if len(set(a['y'][idx]))<2:
                    pred=scores['query_direction'];status='fallback_one_class'
                else:
                    model=LogisticRegression(C=10,max_iter=600,class_weight='balanced').fit(augmented[idx],a['y'][idx])
                    pred=model.predict_proba(augmented)[:,1];status='trained'
                name=f'augmented_lr_b{budget}_s{seed}';scores[name]=pred
                reports.append({'qid':qid,'method':name,'query_split':m['query_split'],'status':status,'training_labels':len(idx),
                                'training_positive':int(a['y'][idx].sum()),'test':summary(a['y'][mask],pred[mask],a['ids'][mask])})
        np.savez_compressed(out/f'Q{qid:03d}.npz',**scores)
        print(json.dumps({'qid':qid,'methods':len(scores)}),flush=True)
    (out/'manifest.json').write_text(json.dumps({'source_hashes':{p.name:sha(p)for p in Path(__file__).parent.glob('*.py')},
            'round':'exploratory phase2 after v1 diagnostics; reused holdout, no independent confirmation','groups':GROUPS},indent=2))
    (out/'analysis.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.root)
