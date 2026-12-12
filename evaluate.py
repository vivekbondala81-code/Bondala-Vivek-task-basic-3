"""Evaluate on manually authored cases; threshold sweep is descriptive only."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
from checker import scan
from cli import export

ROOT=Path(__file__).resolve().parent

def run():
    data=json.loads((ROOT/'data/cases.json').read_text())
    out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    report=scan(data['query'],{c['name']:c['text'] for c in data['cases']})
    export(report,out)
    df=pd.DataFrame(report['results']); df['expected']=df.source.map({c['name']:c['expected'] for c in data['cases']})
    df.to_csv(out/'evaluation.csv',index=False)
    y=df.expected; p=df.flagged.astype(int)
    pr,re,f1,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
    metrics={'cases':len(df),'threshold':75,'accuracy':accuracy_score(y,p),'precision':pr,'recall':re,'f1':f1,'flagged':int(p.sum()),'confusion_matrix':confusion_matrix(y,p,labels=[0,1]).tolist(),'scope':'Authored toy cases; overlap labels are not misconduct labels.'}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    fig,ax=plt.subplots(figsize=(10,5)); ax.barh(df.source[::-1],df.score[::-1]); ax.axvline(75,linestyle='--',label='Review threshold'); ax.set(xlabel='Similarity score (0–100)',title='Reference comparison — authored examples',xlim=(0,105)); ax.legend(); fig.tight_layout(); fig.savefig(out/'01_similarity_scores.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5)); df.set_index('source')[['word_cosine','char_cosine','fuzzy_ratio','passage_score']].plot.bar(ax=ax); ax.set(ylabel='Score (0–100)',title='Comparison of lexical metrics'); ax.tick_params(axis='x',rotation=45); fig.tight_layout(); fig.savefig(out/'02_metric_comparison.png',dpi=150); plt.close(fig)
    rows=[]
    for t in range(40,101,5):
        q=df.score>=t; pp,rr,ff,_=precision_recall_fscore_support(y,q,average='binary',zero_division=0); rows.append(dict(threshold=t,precision=pp,recall=rr,f1=ff))
    sweep=pd.DataFrame(rows); sweep.to_csv(out/'threshold_sweep.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4)); sweep.plot(x='threshold',ax=ax,marker='o'); ax.axvline(75,linestyle='--'); ax.set(title='Threshold sensitivity (same authored cases)',ylim=(0,1.05),ylabel='Metric'); fig.tight_layout(); fig.savefig(out/'03_threshold_sensitivity.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(y,p,labels=[0,1],display_labels=['No review label','Review label'],ax=ax,cmap='Blues',colorbar=False); ax.set_title('Review flag vs authored overlap label'); fig.tight_layout(); fig.savefig(out/'04_confusion_matrix.png',dpi=150); plt.close(fig)
    return metrics

if __name__=='__main__': print(json.dumps(run(),indent=2))
