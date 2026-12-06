"""Run a separate official PaAno encoder and normal-patch memory for each sensor."""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Subset, TensorDataset

from common import OUT, load_windows


def extract(series):
    # N x 60 becomes N x 29 x 32. Never create a patch across window boundaries.
    return series.unfold(1,32,1).reshape(-1,1,32).contiguous()


def patch_data(patches):
    return TensorDataset(patches, torch.arange(len(patches)))


def run(source):
    sys.path.insert(0,str(source.resolve()))
    from model import PatchEncoder
    from train import train_model
    from utils.utils import create_memory_bank
    from utils.evaluation import calculate_anomaly_scores, distribute_patch_scores_to_points

    torch.set_num_threads(2)
    device = torch.device('cpu')
    xs, healthy = load_windows()
    scores = {s: [] for s in ('val','test')}
    normal = xs['train'][healthy['train']]
    # The author's trainer writes a fixed temporary filename in its working directory.
    for sensor in range(7):
        t0 = time.monotonic()
        torch.manual_seed(42+sensor)
        patches = extract(normal[:,:,sensor])
        ds = patch_data(patches)
        # The author's sampler chooses a positive within +/-2 positions and an earlier
        # patch for its auxiliary task. These anchors keep both inside the same 60 steps.
        starts = torch.arange(len(ds)) % 29
        eligible = torch.where((starts>=12) & (starts<=26))[0].tolist()
        loader = DataLoader(Subset(ds,eligible),batch_size=64,shuffle=True,drop_last=True)
        model = PatchEncoder(in_channels=1,use_revin=False)
        original_dir = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                train_model(model,loader,patches,device,num_iter=200,pretext_step=12,lr=1e-4)
            finally:
                os.chdir(original_dir)
        bank,_ = create_memory_bank(model,DataLoader(ds,batch_size=128),device,num_cores=0.1)
        torch.save({'encoder':model.state_dict(),'bank':bank},OUT/f'paano_{sensor}.pt')
        for split in scores:
            ds_eval = patch_data(extract(xs[split][:,:,sensor]))
            dist = calculate_anomaly_scores(model,DataLoader(ds_eval,batch_size=128),bank,device)
            within_window = np.asarray(dist).reshape(-1,29)
            pooled = [distribute_patch_scores_to_points(row,32,60).max() for row in within_window]
            scores[split].append(pooled)
        print(f'Sensor {sensor+1}/7 complete in {time.monotonic()-t0:.1f}s',flush=True)
    for split, columns in scores.items():
        np.savez_compressed(OUT/f'paano_{split}.npz',scores=np.array(columns).T)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    with threadpool_limits(limits=2):
        run(parser.parse_args().source)
