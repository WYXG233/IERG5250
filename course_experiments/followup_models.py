"""Two lightweight detectors and a frozen-GNN window-statistic alarm head."""
import copy

import joblib
import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from common import DATA, OUT
from gnn import TrustFusionGNN, Trainer, get_agricultural_config

DEST = OUT / 'followup'
PATCH = 12


def health_features(x, step_scale):
    """Per-probe evidence in a single window, using train-fitted physical scales."""
    change = np.abs(np.diff(x,axis=-1))
    flat = change <= step_scale[None,:,None]*0.02
    run = np.zeros(flat.shape[:2],dtype=int)
    longest = run.copy()
    for t in range(flat.shape[-1]):
        run = (run+1)*flat[:,:,t]
        longest = np.maximum(longest,run)
    local_means = np.lib.stride_tricks.sliding_window_view(x,8,axis=-1).mean(-1)
    span = np.ptp(local_means,axis=-1)
    early_late = abs(x[:,:,-8:].mean(-1)-x[:,:,:8].mean(-1))
    scale = step_scale[None,:]
    return np.stack([np.log1p(longest), np.log1p(change.max(-1)/scale),
                     np.log1p(change.mean(-1)/scale), np.log1p(span/scale),
                     np.log1p(early_late/scale)],axis=-1)


def head_input(x, base_score, scale):
    score = np.clip(base_score,1e-6,1-1e-6)
    logit = np.log(score/(1-score))
    return np.concatenate([logit[:,:,None],health_features(x,scale)],axis=-1)


def predict_head(x, gnn_score, head):
    features = head_input(x,gnn_score,head['step_scale'])
    return head['model'].decision_function(features.reshape(-1,features.shape[-1])).reshape(x.shape[:2])


def forest_stats(x):
    d=np.abs(np.diff(x,axis=-1))
    return np.stack([x.mean(-1),x.std(-1),x.min(-1),x.max(-1),d.mean(-1),
                     d.max(-1),x[:,:,-1]-x[:,:,0]],axis=-1)


def run_forests(xs, clean):
    feats = {s:forest_stats(x) for s,x in xs.items()}
    forest_list = []
    scores = {s:[] for s in ('val','test')}
    for i in range(xs['train'].shape[1]):
        forest = IsolationForest(n_estimators=200,max_samples=256,random_state=42+i,n_jobs=1)
        forest.fit(feats['train'][clean,i])
        forest_list.append(forest)
        for s in scores:
            scores[s].append(-forest.score_samples(feats[s][:,i]))
    joblib.dump(forest_list,DEST/'iforest.joblib',compress=3)
    return {s:np.stack(arr,axis=1) for s,arr in scores.items()}


class USAD(nn.Module):
    def __init__(self,width,latent):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(width,width//2),nn.ReLU(),nn.Linear(width//2,width//4),
                                   nn.ReLU(),nn.Linear(width//4,latent),nn.ReLU())
        def decoder():
            return nn.Sequential(nn.Linear(latent,width//4),nn.ReLU(),nn.Linear(width//4,width//2),
                                 nn.ReLU(),nn.Linear(width//2,width),nn.Sigmoid())
        self.decoder1,self.decoder2=decoder(),decoder()

    def outputs(self,x):
        z=self.encoder(x)
        first=self.decoder1(z)
        return first,self.decoder2(z),self.decoder2(self.encoder(first))


def run_usad(xs, clean, healthy_val):
    fit=xs['train'][clean]
    lower=fit.min((0,2))
    scale=np.maximum(fit.max((0,2))-lower,1e-8)
    def patches(x):
        scaled=torch.from_numpy((x-lower[None,:,None])/scale[None,:,None])
        return scaled.unfold(2,PATCH,1).permute(0,2,3,1).reshape(-1,PATCH*7).contiguous()
    train=patches(fit)
    valid=patches(xs['val'][healthy_val])
    model=USAD(PATCH*7,12)
    opts=[torch.optim.Adam(list(model.encoder.parameters())+list(dec.parameters()),lr=.001)
          for dec in (model.decoder1,model.decoder2)]
    loader=DataLoader(train,batch_size=256,shuffle=True)
    best=float('inf')
    history=[]
    for epoch in range(1,31):
        for x in loader:
            for i,opt in enumerate(opts):
                model.zero_grad(set_to_none=True)
                a,b,cycle=model.outputs(x)
                direct=a if i==0 else b
                sign=1 if i==0 else -1
                loss=(x-direct).square().mean()/epoch+sign*(1-1/epoch)*(x-cycle).square().mean()
                loss.backward()
                opt.step()
        with torch.no_grad():
            a,_,cycle=model.outputs(valid)
            err=((a-valid).square()+(cycle-valid).square()).mean().item()/2
        history.append(err)
        if err<best:
            best=err
            state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    torch.save({'state':state,'lower':torch.as_tensor(lower),'scale':torch.as_tensor(scale),
                'patch':PATCH,'latent':12,'validation_errors':history},DEST/'usad.pt')
    scores={}
    with torch.no_grad():
        for split in ('val','test'):
            pooled=[]
            for x in patches(xs[split]).split(512):
                a,_,cycle=model.outputs(x)
                err=((a-x).square()+(cycle-x).square())/2
                pooled.append(err.reshape(-1,PATCH,7).mean(dim=1))
            scores[split]=torch.cat(pooled).reshape(len(xs[split]),-1,7).amax(dim=1).numpy()
    return scores


def main():
    DEST.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    xs,ys={},{}
    for split in ('train','val','test'):
        with np.load(DATA/f'{split}.npz') as d:
            xs[split]=d['X'][...,0].copy()
            if split!='test':
                ys[split]=d['fault_mask'].any(axis=-1)
    clean=~ys['train'].any(axis=1)
    healthy_val=~ys['val'].any(axis=1)
    outputs={'iforest':run_forests(xs,clean),
             'usad':run_usad(xs,clean,healthy_val)}
    model=TrustFusionGNN(hidden_dim=32,temporal_layers=1,gnn_layers=1,num_heads=2,dropout=.1)
    trainer=Trainer(model,get_agricultural_config(),device='cpu')
    model.load_state_dict(torch.load(OUT/'gnn.pt',map_location='cpu'))
    model.eval()
    with torch.inference_mode():
        train_scores=[model(trainer.normalizer.normalize_input(x),trainer.adj).anomaly_scores.numpy()
                      for x in torch.from_numpy(xs['train'][...,None]).split(64)]
    base={'train':np.concatenate(train_scores)}
    for split in ('val','test'):
        base[split]=np.load(OUT/f'gnn_{split}.npz')['scores']
    scale=np.maximum(np.median(abs(np.diff(xs['train'][clean],axis=-1)),axis=(0,2)),1e-8)
    features={s:head_input(x,base[s],scale) for s,x in xs.items()}
    for name,start in [('gnn_head',0),('features_only',1)]:
        train=features['train'][:,:,start:]
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
        clf.fit(train.reshape(-1,train.shape[-1]),ys['train'].ravel())
        head={'model':clf,'step_scale':scale,'feature_offset':start}
        joblib.dump(head,DEST/f'{name}.joblib')
        outputs[name]={}
        for split in ('val','test'):
            if name=='gnn_head':
                outputs[name][split]=predict_head(xs[split],base[split],head)
            else:
                f=features[split][:,:,start:]
                outputs[name][split]=clf.decision_function(f.reshape(-1,f.shape[-1])).reshape(f.shape[:2])
    for name,splits in outputs.items():
        for split,score in splits.items():
            assert score.shape==(len(xs[split]),7) and np.isfinite(score).all()
            np.savez_compressed(DEST/f'{name}_{split}.npz',scores=score)
    print('Finished four fits, including the feature-only ablation.',flush=True)


if __name__=='__main__':
    main()
