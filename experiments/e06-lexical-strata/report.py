"""Standalone tables, scientific plots and inspectable ranked-text cases."""
import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import order
from prepare import E2,render_field_value


def read(path):return json.loads(path.read_text())


def run(root):
    figures=root/'figures';figures.mkdir(exist_ok=True)
    raw=read(root/'rankings.json');fit=read(root/'fit/analysis.json');tricks=read(root/'tricks/analysis.json');feedback=read(root/'feedback/analysis.json')
    sampling=read(root/'sampling/analysis.json');importance=read(root/'importance/analysis.json');centered=read(root/'centered/analysis.json')
    metas=read(root/'queries.json');ids=sorted(m['qid']for m in metas)
    configs=[('BM25',raw,'bm25_k1.2_b0.5'),('Subject BM25',raw,'anchor_bm25_k1.2'),('Character TF-IDF',raw,'char_anchor'),
             ('Direction-aware',tricks,'query_direction'),('Length',raw,'length_log'),('Augmented LR 32',tricks,'augmented_lr_b32_s'),
             ('Augmented LR 128',tricks,'augmented_lr_b128_s'),('Active ensemble 64',feedback,'ensemble_adaptive_s'),('Word LR full train',fit,'word_lr_fulltrain')]
    per_query=[];macro=[]
    for label,source,prefix in configs:
        for qid in ids:
            selected=[r for r in source if r['qid']==qid and (r['method']==prefix or r['method'].startswith(prefix)and prefix.endswith('_s'))]
            if not selected:continue
            for region in ['test']:
                eligible=[r[region]for r in selected if r[region]['auc']is not None]
                if not eligible:continue
                row={'qid':qid,'method':label,'n':eligible[0]['n'],'positive':eligible[0]['positive'],
                     'auc':float(np.mean([r['auc']for r in eligible])),'ap':float(np.mean([r['ap']for r in eligible])),
                     'recall20':float(np.mean([r['curves']['0.2']['tie_expected_recall']for r in eligible])),
                     'recall50':float(np.mean([r['curves']['0.5']['tie_expected_recall']for r in eligible])),
                     'oracle_retention95':float(np.mean([r['oracle_retention']['0.95']for r in eligible]))}
                per_query.append(row)
        a=[r for r in per_query if r['method']==label]
        macro.append({'method':label,'queries':len(a),**{k:float(np.mean([r[k]for r in a]))for k in ['auc','recall20','recall50','oracle_retention95']}})
    pd.DataFrame(per_query).to_csv(root/'per_query_metrics.csv',index=False);pd.DataFrame(macro).to_csv(root/'macro_metrics.csv',index=False)
    # All query rows remain visible; undefined AUC cells are grey, never invented as .5.
    matrix=np.full((len(ids),len(configs)),np.nan)
    for r in per_query:matrix[ids.index(r['qid']),[x[0]for x in configs].index(r['method'])]=r['auc']
    fig,ax=plt.subplots(figsize=(11,14));cmap=plt.get_cmap('RdYlGn').copy();cmap.set_bad('#dddddd')
    im=ax.imshow(matrix,vmin=0,vmax=1,aspect='auto',cmap=cmap);ax.set_yticks(range(len(ids)),[f'Q{q:03d}'for q in ids]);ax.set_xticks(range(len(configs)),[x[0]for x in configs],rotation=35,ha='right')
    ax.set_title('Record-group holdout AUC; grey = no two-class evaluation\nLater exploratory rounds reuse the holdout');fig.colorbar(im,ax=ax,label='AUC');fig.tight_layout()
    fig.savefig(figures/'auc_heatmap.png',dpi=170);fig.savefig(figures/'auc_heatmap.svg');plt.close(fig)
    # FULL-cohort diagnostic plots, including tiny-positive queries absent from the test split.
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,qid in zip(axes.flat,[0,2,24,28,34,49]):
        for name,label in [('bm25_k1.2_b0.5','BM25'),('anchor_bm25_k1.2','Subject BM25'),('char_anchor','Character TF-IDF'),('length_log','Length')]:
            r=next(r for r in raw if r['qid']==qid and r['method']==name)['full'];xs=[0]+[float(x)for x in r['curves']]+[1]
            ys=[0]+[r['curves'][str(x)]['tie_expected_recall']for x in xs[1:-1]]+[1]
            ax.plot(xs,ys,marker='.',label=label)
        direction=next(r for r in tricks if r['qid']==qid and r['method']=='query_direction')['full']
        xs=[0]+[float(x)for x in direction['curves']]+[1];ys=[0]+[direction['curves'][str(x)]['tie_expected_recall']for x in xs[1:-1]]+[1]
        ax.plot(xs,ys,ls='--',label='Direction-aware');ax.plot([0,1],[0,1],color='grey',lw=.8);ax.set_title(f"Q{qid:03d}; positives={r['positive']}")
        ax.set_xlabel('Retained fraction');ax.set_ylabel('Positive recall');ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=5)
    fig.suptitle('Full-cohort descriptive recall curves; thresholds are not certified');fig.tight_layout(rect=(0,.06,1,.95));fig.savefig(figures/'recall_curves.png',dpi=170);fig.savefig(figures/'recall_curves.svg');plt.close(fig)
    # Bucket populations and positive rates: zero-score region is not dropped.
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,qid in zip(axes.flat,[0,2,31,49]):
        method='length_log'if qid==49 else'anchor_bm25_k1.2';r=next(r for r in raw if r['qid']==qid and r['method']==method)
        bs=r['buckets'];ax.bar(range(len(bs)),[b['n']for b in bs],color='#7799bb');other=ax.twinx();other.plot(range(len(bs)),[b['rate']for b in bs],color='#aa3333',marker='o');other.set_ylim(0,1)
        for i,b in enumerate(bs):ax.text(i,b['n'],f"{b['positive']}/{b['n']}",ha='center',va='bottom',fontsize=8)
        ax.set_title(f'Q{qid:03d}: {method}');ax.set_xticks(range(len(bs)),['zero'if b['score_min']==b['score_max']==0 else str(b['bucket'])for b in bs]);ax.set_ylabel('Population');other.set_ylabel('Positive rate')
    fig.suptitle('Atomic-zero + nonzero quantile buckets; labels are positive/population');fig.tight_layout();fig.savefig(figures/'bucket_mass.png',dpi=170);fig.savefig(figures/'bucket_mass.svg');plt.close(fig)
    # Write complete raw per-query diagnostics as a small human table, not just aggregate metrics.
    examples=[];tables={}
    for qid,method in [(0,'anchor_bm25_k1.2'),(2,'anchor_bm25_k1.2'),(24,'anchor_bm25_k1.2'),(28,'anchor_bm25_k1.2'),(34,'bm25_k1.2_b0.5'),(49,'length_log')]:
        m=next(m for m in metas if m['qid']==qid);a=dict(np.load(root/f'Q{qid:03d}'/'features.npz'));scores=a['X'][:,m['features'].index(method)];ranking=order(scores,a['ids']);ranks=np.empty(len(ranking),dtype=int);ranks[ranking]=np.arange(len(ranking))+1
        if m['table']not in tables:tables[m['table']]=pd.read_parquet(E2/f"data/slices/{m['table']}.parquet").set_index('doc_id')
        chosen=[]
        for label,indices in [('high-scoring positive',[i for i in ranking if a['y'][i]][:1]),('high-scoring negative',[i for i in ranking if not a['y'][i]][:1]),('low-scoring positive',[i for i in ranking[::-1]if a['y'][i]][:2])]:
            for i in indices:
                row=tables[m['table']].loc[a['ids'][i]];text='\n'.join(render_field_value(c,row[c])for c in m['columns'])
                chosen.append({'case':label,'rank':int(ranks[i]),'score':float(scores[i]),'label':int(a['y'][i]),'doc_id':str(a['ids'][i]),'split':str(a['split'][i]),'excerpt':text[:650]})
        examples.append({'qid':qid,'method':method,'predicate':m['query'],'fields':m['columns'],'examples':chosen})
    (root/'ranked_examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2))
    case_lines=['# 排序实例：仅用于解释冻结参照的分布','', '完整语料上的描述性诊断，不用这些实例再调参。标签是 Qwen 协议，不是人工审定。','']
    for q in examples:
        case_lines += [f"## Q{q['qid']:03d} · {q['method']}",'',q['predicate'],'']
        for e in q['examples']:
            case_lines += [f"**{e['case']}** · rank {e['rank']} · label {e['label']} · score {e['score']:.4g} · {e['doc_id']} · {e['split']}",'','> '+e['excerpt'].replace('\n','\n> '),'']
    (root/'ranked_examples.md').write_text('\n'.join(case_lines))
    # Fixed-score sampling comparisons; profiles are not free.
    uniform={(r['qid'],r['budget']):r['rmse']for r in sampling if r['method']=='uniform'}
    sam_summary=[]
    for method in ['bm25_k1.2_b0.5','anchor_bm25_k1.2','char_anchor','length_log','query_direction','augmented_lr_b32_s20261130']:
        for strategy in ['proportional','equal','two_stage','isotonic_difference']:
            arr=[r for r in sampling if r['method']==method and r.get('strategy')==strategy and r['budget']==64 and uniform[r['qid'],64]>0]
            ratio=[r['rmse']/uniform[r['qid'],64]for r in arr]
            sam_summary.append({'method':method,'strategy':strategy,'queries':len(arr),'median_rmse_ratio':float(np.median(ratio)),
                                'improved':sum(v<1 for v in ratio),'worst_rmse_ratio':max(ratio),'profile_labels':arr[0]['profile_labels']})
    pd.DataFrame(sam_summary).to_csv(root/'sampling_summary.csv',index=False)
    route=read(root/'routing-reuse/analysis.json');route_summary=[]
    for method in ['query_direction','char_anchor','augmented_lr_b32_s20261130']:
        for budget in [32,128,512]:
            arr=[r for r in route if r['method']==method and r['budget_draws']==min(budget,r['n'])]
            # Population 318 makes nominal 512 clamp to 318, unique by method,qid,budget.
            arr={r['qid']:r for r in arr}.values()
            route_summary.append({'method':method,'nominal_audit_budget':budget,'queries':len(arr),
                'queries_with_savings':sum(r['saved_vs_full']>0 for r in arr),'oracle_unique_total':sum(r['total_unique_oracle']for r in arr),
                'saved_total':sum(r['saved_vs_full']for r in arr),'missed_positive_total':sum(r['missed_positive']for r in arr),
                'accepted_false_positive_total':sum(r['accepted_false_positive']for r in arr)})
    output={'macro':macro,'sampling':sam_summary,'routing':route_summary,'embedding_cost':read(root/'embedding/cost.json'),
            'no_positive_test_queries':[m['qid']for m in metas if m['splits']['test']['positive']==0],
            'note':'All later routes/proxies are exploratory. Certification is per fixed configuration/query relative to stable labels; not simultaneous across all benchmark settings.'}
    (root/'summary.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
