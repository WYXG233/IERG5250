"""Evaluate per-probe window alarms on the repository's fixed held-out split."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                            confusion_matrix, precision_score, recall_score, f1_score)
from common import DATA, OUT

MODELS = ('gnn','paano','catch')


def rows_to_csv(file, rows):
    with file.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def best_threshold(y, scores):
    precision, recall, cut = precision_recall_curve(y.ravel(), scores.ravel())
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
    return float(cut[np.argmax(f1)])


def calibrate(raw, labels):
    # Normal validation examples set the reference scale per probe for all three methods.
    centers, scales = [], []
    for j in range(labels.shape[1]):
        ref = raw[:,j][~labels[:,j]]
        q1, median, q3 = np.quantile(ref,[.25,.5,.75])
        centers.append(median)
        scales.append(max(q3-q1,1e-12))
    return np.asarray(centers), np.asarray(scales)


def main():
    y = {}
    for s in ('val','test'):
        with np.load(DATA/f'{s}.npz') as d:
            y[s] = d['fault_mask'].any(-1)
            ids = d['sensor_ids'].tolist()
    events = json.loads((DATA/'test_faults.json').read_text())
    types = {}
    for w in events:
        for e in w['faults']:
            key = e['fault_type']
            types.setdefault(key,np.zeros_like(y['test']))[w['sample_index'],e['sensor_idx']] = True
    assert np.array_equal(np.logical_or.reduce(list(types.values())),y['test'])
    labels = y['test']
    double = labels.sum(1)==2
    outrows, by_type, audits = [],[],{}
    boot_ap = {}
    preds = []
    rng = np.random.default_rng(42)
    resamples = rng.integers(0,len(labels),(1000,len(labels)))
    for model in MODELS:
        raw = {s:np.load(OUT/f'{model}_{s}.npz')['scores'] for s in y}
        for s in y:
            assert raw[s].shape==y[s].shape and np.isfinite(raw[s]).all()
        center,scale = calibrate(raw['val'],y['val'])
        scores = {s:(a-center)/scale for s,a in raw.items()}
        threshold = best_threshold(y['val'],scores['val'])
        st = scores['test']
        binary = st>=threshold
        top2 = np.argsort(-st[double],axis=1,kind='stable')[:,:2]
        exact = np.take_along_axis(labels[double],top2,axis=1).all(1)
        tn,fp,fn,tp = confusion_matrix(labels.ravel(),binary.ravel()).ravel().tolist()
        boot = np.array([average_precision_score(labels[i].ravel(),st[i].ravel()) for i in resamples])
        boot_ap[model] = boot
        lo,hi = np.quantile(boot,[.025,.975])
        outrows.append(dict(model=model,average_precision=average_precision_score(labels.ravel(),st.ravel()),
                            AP_ci_low=lo,AP_ci_high=hi,roc_auc=roc_auc_score(labels.ravel(),st.ravel()),
                            f1=f1_score(labels.ravel(),binary.ravel()),precision=precision_score(labels.ravel(),binary.ravel()),
                            recall=recall_score(labels.ravel(),binary.ravel()),top2_exact=exact.mean(),
                            correct_pairs=int(exact.sum()),pair_windows=int(double.sum()),tp=tp,fp=fp,fn=fn,tn=tn,
                            validation_threshold=threshold))
        for key,mask in sorted(types.items()):
            by_type.append(dict(model=model,fault_type=key,positive_probe_windows=int(mask.sum()),
                                detected=int(binary[mask].sum()),recall=float(binary[mask].mean())))
        audits[model] = dict(median=center.tolist(),iqr=scale.tolist(),
                             raw_test_ap=float(average_precision_score(labels.ravel(),raw['test'].ravel())),
                             raw_test_auc=float(roc_auc_score(labels.ravel(),raw['test'].ravel())))
        for w,row in enumerate(st):
            for j,score in enumerate(row):
                preds.append(dict(model=model,window=w,sensor=ids[j],label=int(labels[w,j]),
                                  raw_score=float(raw['test'][w,j]),calibrated_score=score,
                                  alarm=int(binary[w,j])))
    audits['paired_ap_difference_vs_gnn'] = {}
    for m in MODELS[1:]:
        delta = boot_ap[m]-boot_ap['gnn']
        bounds = np.quantile(delta,[.025,.975]).tolist()
        audits['paired_ap_difference_vs_gnn'][m] = {'CI95':bounds}
    rows_to_csv(OUT/'detection.csv',outrows)
    rows_to_csv(OUT/'fault_recall.csv',by_type)
    rows_to_csv(OUT/'test_predictions.csv',preds)
    gt = np.load(DATA/'test.npz')['fusion_target']
    estimate = np.load(OUT/'gnn_test.npz')['fusion']
    assert gt.shape==estimate.shape and np.isfinite(estimate).all()
    error = abs(estimate-gt)
    audits['fusion'] = dict(mae=error.mean((0,1)).tolist(),
                            mape=float(100*np.mean((error/np.maximum(np.abs(gt),1e-8))[np.abs(gt)>1e-8])))
    for group, indices in [('healthy',~labels.any(1)),('faulty',labels.any(1))]:
        audits['fusion'][group] = dict(windows=int(indices.sum()),
                                       mae=error[indices].mean((0,1)).tolist(),
                                       mape=float(100*np.mean(error[indices]/np.abs(gt[indices]))))
    audits['data_sha256']={s:hashlib.sha256((DATA/f'{s}.npz').read_bytes()).hexdigest() for s in ('train','val','test')}
    (OUT/'audit.json').write_text(json.dumps(audits,indent=2)+'\n')
    print((OUT/'detection.csv').read_text())


if __name__ == '__main__':
    main()
