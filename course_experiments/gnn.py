"""Train the public TrustFusion architecture and export aligned validation and test outputs."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'trustfusion_gnn'
sys.path.insert(0, str(SOURCE))
from config import get_agricultural_config
from dataset_loader import SensorDataset
from models.trustfusion_gnn import TrustFusionGNN
from trainer import Trainer


def main():
    torch.manual_seed(42)
    torch.set_num_threads(3)
    out = HERE / 'results'
    out.mkdir(exist_ok=True)
    loaders = {s: DataLoader(SensorDataset(str(SOURCE / 'collected_data' / (s+'.npz'))),
                             batch_size=64, shuffle=(s == 'train')) for s in ('train','val','test')}
    model = TrustFusionGNN(hidden_dim=32, temporal_layers=1, gnn_layers=1, num_heads=2, dropout=0.1)
    trainer = Trainer(model, get_agricultural_config(), device='cpu', enable_logging=True,
                      log_dir=str(out), run_name='trustfusion')
    trainer.train(loaders['train'], loaders['val'], num_epochs=20, patience=5)
    torch.save(model.state_dict(), out/'gnn.pt')
    model.eval()
    for split in ('val','test'):
        scores, fusion = [], []
        with torch.inference_mode():
            for x, *_ in loaders[split]:
                pred = model(trainer.normalizer.normalize_input(x), trainer.adj)
                scores.append(pred.anomaly_scores.numpy())
                fusion.append(trainer.normalizer.denormalize_output(pred.Y_hat).numpy())
        np.savez_compressed(out/f'gnn_{split}.npz', scores=np.concatenate(scores), fusion=np.concatenate(fusion))


if __name__ == '__main__':
    main()
