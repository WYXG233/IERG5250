"""CATCH joint sensor model with window-preserving training and channel-level readout."""
import argparse
import copy
import sys
import time
from types import ModuleType
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import DataLoader
from common import OUT, load_windows


def run(source):
    sys.path.insert(0, str(source.resolve()))
    # Import the upstream time-feature utility without its optional forecasting-model registry.
    package = 'ts_benchmark.baselines.time_series_library'
    namespace = ModuleType(package)
    namespace.__path__ = [str(source.resolve() / 'ts_benchmark/baselines/time_series_library')]
    sys.modules[package] = namespace
    from ts_benchmark.baselines.catch.CATCH import TransformerConfig
    from ts_benchmark.baselines.catch.models.CATCH_model import CATCHModel
    from ts_benchmark.baselines.catch.utils.fre_rec_loss import frequency_loss, frequency_criterion

    torch.manual_seed(42)
    torch.set_num_threads(2)
    xs, healthy = load_windows()
    cfg = TransformerConfig(seq_len=60, c_in=7, d_model=32, patch_size=12, patch_stride=6,
                            num_epochs=20, batch_size=24)
    model = CATCHModel(cfg)
    train = DataLoader(xs['train'][healthy['train']], batch_size=cfg.batch_size, shuffle=True)
    valid = xs['val'][healthy['val']]
    main_params = [p for n,p in model.named_parameters() if 'mask_generator' not in n]
    main_opt = torch.optim.Adam(main_params, lr=cfg.lr)
    mask_opt = torch.optim.Adam(model.mask_generator.parameters(), lr=cfg.Mlr)
    aux = frequency_loss(cfg)
    schedulers = [torch.optim.lr_scheduler.OneCycleLR(opt, lr, epochs=cfg.num_epochs, steps_per_epoch=len(train))
                  for opt,lr in [(main_opt,cfg.lr),(mask_opt,cfg.Mlr)]]
    best, best_state, stale = float('inf'), None, 0
    for epoch in range(cfg.num_epochs):
        start = time.monotonic()
        model.train()
        for x in train:
            main_opt.zero_grad()
            mask_opt.zero_grad()
            rec, spectrum, channel_loss = model(x)
            loss = (rec-x).square().mean() + cfg.dc_lambda*channel_loss + cfg.auxi_lambda*aux(spectrum,model.revin_layer(x,'transform'))
            loss.backward()
            main_opt.step()
            mask_opt.step()
            for scheduler in schedulers:
                scheduler.step()
        model.eval()
        with torch.inference_mode():
            val_loss = sum((model(x)[0]-x).square().sum().item() for x in valid.split(24))/valid.numel()
        print(f'Epoch {epoch+1} clean validation MSE {val_loss:.8f}, {time.monotonic()-start:.1f}s',flush=True)
        if val_loss < best:
            best, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale == 5:
                break
    model.load_state_dict(best_state)
    torch.save(best_state,OUT/'catch.pt')
    spectral_error = frequency_criterion(cfg)
    with torch.inference_mode():
        for name in ('val','test'):
            result = []
            for x in xs[name].split(24):
                rec = model(x)[0]
                scores = (rec-x).square() + cfg.score_lambda*spectral_error(x,rec)
                if not torch.isfinite(scores).all():
                    raise ValueError('Non-finite CATCH scores')
                result.append(scores.amax(dim=1).numpy())
            np.savez_compressed(OUT/f'catch_{name}.npz',scores=np.concatenate(result))


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('source', type=Path)
    run(args.parse_args().source)
