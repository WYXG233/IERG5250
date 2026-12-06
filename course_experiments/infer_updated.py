"""Apply the frozen network, the fitted sensor alarm head and its validation threshold."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from followup_models import DEST,predict_head
from gnn import TrustFusionGNN,Trainer,get_agricultural_config
from common import OUT


def infer(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=4 or x.shape[1:]!=(7,60,1) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite raw readings with shape [windows,7,60,1]')
    model=TrustFusionGNN(hidden_dim=32,temporal_layers=1,gnn_layers=1,num_heads=2,dropout=.1)
    model.load_state_dict(torch.load(OUT/'gnn.pt',map_location='cpu'))
    trainer=Trainer(model,get_agricultural_config(),device='cpu')
    model.eval()
    head=joblib.load(DEST/'gnn_head.joblib')
    cal=json.loads((DEST/'calibration.json').read_text())['gnn_head']
    scores,fused=[],[]
    with torch.inference_mode():
        for batch in torch.from_numpy(x).split(64):
            pred=model(trainer.normalizer.normalize_input(batch),trainer.adj)
            raw=predict_head(batch.numpy()[...,0],pred.anomaly_scores.numpy(),head)
            scores.append((raw-np.asarray(cal['center']))/np.asarray(cal['scale']))
            fused.append(trainer.normalizer.denormalize_output(pred.Y_hat).numpy())
    scores=np.concatenate(scores)
    return dict(scores=scores,alarms=scores>=cal['threshold'],fusion=np.concatenate(fused))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path,help='NPZ containing X in the reference sensor order')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(3)
    with np.load(args.input) as data:
        predicted=infer(data['X'])
    np.savez_compressed(args.output,**predicted)
