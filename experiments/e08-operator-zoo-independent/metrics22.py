def complete_metrics(gold,predictions):
    if len(gold)!=len(predictions):raise ValueError('coverage mismatch')
    if any(v not in (0,1) for v in gold) or any(v not in (0,1) for v in predictions):raise ValueError('nonbinary/unresolved output')
    tp=sum(y==1 and p==1 for y,p in zip(gold,predictions))
    fp=sum(y==0 and p==1 for y,p in zip(gold,predictions))
    fn=sum(y==1 and p==0 for y,p in zip(gold,predictions))
    n=len(gold)
    return {'N':n,'TP':tp,'FP':fp,'FN':fn,'TN':n-tp-fp-fn,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'balanced_loss':(fp+fn)/n if n else None,'undefined_metrics_are_not_perfect_scores':True}
