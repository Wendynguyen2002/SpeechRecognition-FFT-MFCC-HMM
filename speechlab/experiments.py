"""Teacher-aligned BT1, BT2, BT3 experiments and transparent result exports."""
import csv
import json
import logging
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from .data import VOWELS, load_manifest, read_wav, verify_speakers
from .features import per_file, segment_speech, stable_segment
from .templates import average_templates, kmeans_templates, predict_euclidean
from .hmm import GMMHMM, predict_hmm

LOG = logging.getLogger('speechlab')


def write_csv(path, rows, fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader();w.writerows(rows)


def report_predictions(output, records, predictions):
    rows=[dict(file=str(r.path),speaker=r.speaker,true_label=r.label,pred_label=p,correct=int(r.label==p)) for r,p in zip(records,predictions)]
    write_csv(output/'predictions.csv',rows)
    labels=[r.label for r in records]
    accuracy=float(accuracy_score(labels,predictions))
    cm=confusion_matrix(labels,predictions,labels=VOWELS)
    disp=ConfusionMatrixDisplay(cm,display_labels=[f'/{v}/' for v in VOWELS])
    disp.plot(cmap='Blues',values_format='d',colorbar=True)
    from matplotlib.patches import Rectangle
    # Highlight best recognized vowel (most correct) and most misclassified vowel (most errors).
    best_i=int(np.argmax(np.diag(cm)))
    errors=cm.sum(axis=1)-np.diag(cm)
    worst_i=int(np.argmax(errors))
    ax=plt.gca()
    ax.add_patch(Rectangle((best_i-.48,best_i-.48),.96,.96,fill=False,edgecolor='limegreen',linewidth=2.8))
    ax.add_patch(Rectangle((-.48,worst_i-.48),4.96,.96,fill=False,edgecolor='darkorange',linewidth=2,linestyle='--'))
    ax.set_title(f'Accuracy {accuracy:.2%} | Best: /{VOWELS[best_i]}/ ({cm[best_i,best_i]} correct)\n'
                 f'Most errors: /{VOWELS[worst_i]}/ ({errors[worst_i]} errors)',fontsize=10)
    plt.tight_layout();plt.savefig(output/'confusion_matrix.png',dpi=170);plt.close()
    write_csv(output/'confusion_matrix.csv',[dict(true_label=VOWELS[i],**{VOWELS[j]:int(cm[i,j]) for j in range(5)}) for i in range(5)])
    return accuracy


def plot_templates(models,path,title):
    fig,ax=plt.subplots(figsize=(11,4))
    for v in VOWELS:
        ax.plot(np.asarray(models[v]),label=f'/{v}/',linewidth=1)
    ax.set(title=title,xlabel='FFT bin / MFCC coefficient index',ylabel='Magnitude / coefficient')
    ax.legend(ncol=5);fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)


def plot_segmentation(record,output):
    y=read_wav(record.path);a,b=segment_speech(y);s=y[a:b]
    stable_a=a+len(s)//3;stable_b=a+2*len(s)//3
    plt.figure(figsize=(10,3));plt.plot(np.arange(len(y))/16000,y,lw=.5)
    plt.axvspan(a/16000,b/16000,alpha=.15,color='orange',label='VAD vowel')
    plt.axvspan(stable_a/16000,stable_b/16000,alpha=.25,color='green',label='middle third')
    plt.xlabel('Time (seconds)');plt.ylabel('Amplitude');plt.title(str(record.path.name));plt.legend()
    plt.tight_layout();plt.savefig(output/'segmentation_example.png',dpi=170);plt.close()


def extract(records,method,n_fft=512,dims=13):
    values=[]
    for idx,r in enumerate(records):
        f=per_file(r,method=method,n_fft=n_fft,dims=dims)
        if not len(f) or not np.isfinite(f).all():raise ValueError(f'Bad features: {r.path}')
        values.append(f)
    return values


def run_bt1(train,test,output):
    output.mkdir(parents=True,exist_ok=True)
    plot_segmentation(train[0],output)
    rows=[]; candidates={}
    for n in (512,1024,2048):
        train_f=extract(train,'fft',n_fft=n);test_f=extract(test,'fft',n_fft=n)
        models=average_templates(list(zip(train_f,[r.label for r in train])))
        preds=[predict_euclidean(x,models)[0] for x in test_f]
        acc=accuracy_score([r.label for r in test],preds)
        candidates[n]=(models,preds)
        rows.append(dict(n_fft=n,correct=int(round(acc*len(test))),n_test=len(test),accuracy=float(acc)))
        LOG.info('BT1 N_FFT=%d accuracy=%.4f',n,acc)
    write_csv(output/'fft_accuracy.csv',rows)
    best=max(rows,key=lambda r:r['accuracy'])['n_fft']
    models,pred=candidates[best]
    plot_templates(models,output/'fft_templates.png',f'Five average FFT templates, N_FFT={best}')
    report_predictions(output, test,pred)
    (output/'best_config.json').write_text(json.dumps({'n_fft':best},indent=2),encoding='utf8')
    return rows


def run_bt2(train,test,output):
    output.mkdir(parents=True,exist_ok=True)
    train_f=extract(train,'mfcc');test_f=extract(test,'mfcc')
    data=list(zip(train_f,[r.label for r in train]))
    avg=average_templates(data)
    plot_templates(avg,output/'mfcc_templates.png','Five mean MFCC templates (13 coefficients)')
    rows=[]; candidates={}
    for k in (1,2,3,4,5):
        models=avg if k==1 else kmeans_templates(data,k=k,seed=42)
        preds=[predict_euclidean(x,models)[0] for x in test_f]
        acc=accuracy_score([r.label for r in test],preds)
        rows.append(dict(k=k,templates=5*k,correct=int(round(acc*len(test))),n_test=len(test),accuracy=float(acc)))
        candidates[k]=preds
        LOG.info('BT2 K=%d accuracy=%.4f',k,acc)
    write_csv(output/'kmeans_accuracy.csv',rows)
    best=max(rows,key=lambda r:r['accuracy'])['k']
    report_predictions(output,test,candidates[best]);(output/'best_config.json').write_text(json.dumps({'k':best},indent=2),encoding='utf8')
    return rows


def make_hmm_models(records,features,n_states,n_mixes,n_iter=15,seed=42):
    models={}
    for label in VOWELS:
        seqs=[f for r,f in zip(records,features) if r.label==label]
        models[label]=GMMHMM(n_states,n_mixes,n_iter=n_iter,random_state=seed).fit(seqs)
    return models


def fold_indices(records, folds=4):
    groups=np.array([r.speaker for r in records]);labels=np.array([r.label for r in records]);idx=np.arange(len(records))
    if len(np.unique(groups))<folds:raise ValueError('Not enough distinct speakers for CV')
    cv=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=42)
    return list(cv.split(idx,labels,groups))


def plot_em(models,out):
    plt.figure(figsize=(10,5))
    for label,m in models.items():plt.plot(range(1,len(m.history)+1),m.history,label=f'/{label}/')
    plt.xlabel('EM iteration');plt.ylabel('Total training log-likelihood')
    plt.title('GMM-HMM EM convergence (each vowel)');plt.legend();plt.tight_layout()
    plt.savefig(out,dpi=170);plt.close()


def run_bt3(train,test,output,folds=4,n_iter=15,quick=False):
    """Full 27-config CV unless quick=True (smoke test only). Test untouched until final."""
    import joblib
    output.mkdir(parents=True,exist_ok=True)
    splits=fold_indices(train,folds)
    config=[(d,s,m) for d in (13,26,39) for s in (3,4,5) for m in (1,2,3)]
    if quick:config=[(13,3,1)]
    all_features={d:extract(train,'hmm',dims=d) for d in sorted({x[0] for x in config})}
    rows=[]; fold_rows=[]
    for d,s,m in config:
        f=all_features[d]; accs=[]
        for fold,(tr,va) in enumerate(splits,1):
            models=make_hmm_models([train[i] for i in tr],[f[i] for i in tr],s,m,n_iter=n_iter)
            preds=[predict_hmm(f[i],models)[0] for i in va]
            acc=float(accuracy_score([train[i].label for i in va],preds));accs.append(acc)
            fold_rows.append(dict(n_mfcc=d,n_states=s,n_mixes=m,fold=fold,accuracy=acc))
        row=dict(n_mfcc=d,n_states=s,n_mixes=m,mean_cv_accuracy=float(np.mean(accs)),std_cv_accuracy=float(np.std(accs)))
        rows.append(row)
        LOG.info('BT3 dims=%d states=%d mixes=%d CV=%.4f',d,s,m,row['mean_cv_accuracy'])
        # Incremental checkpoints protect results if full sweep is interrupted.
        write_csv(output/'grid_search.csv',rows);write_csv(output/'validation_folds.csv',fold_rows)
    best=max(rows,key=lambda r:r['mean_cv_accuracy'])
    d,s,m=best['n_mfcc'],best['n_states'],best['n_mixes']
    LOG.info('BT3 retraining on all training speakers: %s',best)
    final_models=make_hmm_models(train,all_features[d],s,m,n_iter=n_iter)
    joblib.dump(final_models,output/'hmm_models.joblib')
    plot_em(final_models,output/'em_convergence.png')
    test_features=extract(test,'hmm',dims=d)
    preds=[predict_hmm(f,final_models)[0] for f in test_features]
    test_acc=report_predictions(output,test,preds)
    best=dict(best,test_accuracy=float(test_acc),folds=folds,n_iter=n_iter,quick_smoke_test=quick)
    (output/'best_config.json').write_text(json.dumps(best,indent=2),encoding='utf8')
    return best


def inspect(train,test,out):
    verify_speakers(train,test)
    rows=[]
    for name,recs in [('train',train),('test',test)]:
        counts=Counter(r.label for r in recs)
        for v in VOWELS: rows.append(dict(split=name,vowel=v,files=counts[v],speakers=len({r.speaker for r in recs})))
    write_csv(out/'dataset_summary.csv',rows)
    return rows
