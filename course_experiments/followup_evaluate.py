"""Score the frozen follow-up models and all earlier comparators under one protocol."""
import json
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix

from common import DATA,OUT
from evaluate import calibrate,best_threshold,rows_to_csv

DEST=OUT/'followup'
ORIGINAL=('gnn','paano','catch')
ADDED=('iforest','usad','gnn_head','features_only')


def metrics(y,score,pred):
    t=y.ravel()
    pred=pred.ravel()
    tp=np.sum(t & pred)
    return np.array([np.mean(t==pred),2*tp/(t.sum()+pred.sum()),average_precision_score(t,score.ravel())])


def main():
    labels={s:np.load(DATA/f'{s}.npz')['fault_mask'].any(-1) for s in ('val','test')}
    test=labels['test']
    rng=np.random.default_rng(42)
    reps=rng.integers(0,len(test),(1000,len(test)))
    raw_faults=json.loads((DATA/'test_faults.json').read_text())
    faults={}
    for win in raw_faults:
        for event in win['faults']:
            mask=faults.setdefault(event['fault_type'],np.zeros_like(test))
            mask[win['sample_index'],event['sensor_idx']]=True
    results,by_type,boot,intervals=[],[],{},[]
    predictions={}
    calibration={}
    for name in ORIGINAL+ADDED:
        source=OUT if name in ORIGINAL else DEST
        scores={s:np.load(source/f'{name}_{s}.npz')['scores'] for s in labels}
        center,scale=calibrate(scores['val'],labels['val'])
        threshold=best_threshold(labels['val'],(scores['val']-center)/scale)
        calibration[name]=dict(center=center.tolist(),scale=scale.tolist(),threshold=float(threshold))
        st=(scores['test']-center)/scale
        alarm=st>=threshold
        tn,fp,fn,tp=confusion_matrix(test.ravel(),alarm.ravel()).ravel()
        assert np.isfinite(st).all() and st.shape==test.shape
        accuracy,f1,ap=metrics(test,st,alarm)
        pair=test.sum(1)==2
        top=np.argsort(-st[pair],axis=1,kind='stable')[:,:2]
        exact=np.take_along_axis(test[pair],top,axis=1).all(1)
        row=dict(model=name,accuracy=accuracy,f1=f1,average_precision=ap,roc_auc=roc_auc_score(test.ravel(),st.ravel()),
                 precision=tp/(tp+fp),recall=tp/(tp+fn),top2_exact=exact.mean(),correct_pairs=int(exact.sum()),
                 tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),threshold=threshold)
        results.append(row)
        for family,mask in sorted(faults.items()):
            by_type.append(dict(model=name,fault_type=family,positive=int(mask.sum()),detected=int(alarm[mask].sum()),
                                recall=alarm[mask].mean()))
        boot[name]=np.stack([metrics(test[idx],st[idx],alarm[idx]) for idx in reps])
        predictions[name]=st
        predictions[name+'_alarm']=alarm
        print(name,round(accuracy,4),round(f1,4),round(ap,4),int(exact.sum()),flush=True)
    for other in ('gnn','features_only','paano','catch'):
        diff=boot['gnn_head']-boot[other]
        for j,m in enumerate(('accuracy','f1','average_precision')):
            lo,hi=np.quantile(diff[:,j],[.025,.975])
            intervals.append(dict(comparison='gnn_head minus '+other,metric=m,lower=lo,upper=hi))
    (DEST/'calibration.json').write_text(json.dumps(calibration,indent=2)+'\n')
    rows_to_csv(DEST/'comparison.csv',results)
    rows_to_csv(DEST/'fault_recall.csv',by_type)
    rows_to_csv(DEST/'paired_intervals.csv',intervals)
    np.savez_compressed(DEST/'predictions.npz',truth=test,**predictions)


if __name__=='__main__':
    main()
