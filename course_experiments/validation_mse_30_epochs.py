"""Measure normalized validation fusion MSE for 30 epochs without replacing checkpoints."""
import argparse
import csv
import re

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from fusion_features import DATA, RESULTS, TARGET_MIN, TARGET_SCALE, ReliabilityWeightedFusion, load_data, tensors
from gnn import SensorDataset, Trainer, TrustFusionGNN, get_agricultural_config
from gnn_reliability_fusion import PROBE_ORDER, ReliabilityHead, collect_candidates, load_backbone, predict
from recent_fusion_baselines import InvertedAttentionRegressor, SOFTSWindowRegressor, get_tensors

EPOCHS = 30
SEED = 42
OUT = RESULTS / "validation_mse_30_epochs"
FINE = "gnn_trainable_fusion"
ORIGINAL = "original_gnn"
METHODS = ("group_mean", "reliability_weighted", "SOFTS_STAR_adapter", "iTransformer_adapter",
           ORIGINAL, "gnn_statistics_weights", "gnn_cnn_statistics_fusion", FINE)


def save(method, values, source):
    if not all(np.isfinite(values)):
        raise ValueError(f"Non-finite score for {method}")
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{method}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "epoch", "validation_mse", "source"])
        writer.writerows((method, epoch, value, source) for epoch, value in enumerate(values, 1))
    tmp.replace(dest)
    print(f"{method} epoch {len(values):2d}: {values[-1]:.8f}", flush=True)


def loader(dataset, shuffle=False):
    return DataLoader(dataset, batch_size=64, shuffle=shuffle)


def original(device):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    train, val = [loader(SensorDataset(str(DATA / f"{split}.npz")), split == "train")
                  for split in ("train", "val")]
    model = TrustFusionGNN(hidden_dim=32, temporal_layers=1, gnn_layers=1, num_heads=2, dropout=0.1)
    trainer = Trainer(model, get_agricultural_config(), device=device, enable_logging=False)
    history = []
    selected = torch.load(RESULTS / "gnn.pt", map_location="cpu", weights_only=True)
    with np.load(RESULTS / "gnn_val.npz") as saved:
        archived_predictions = saved["fusion"]
    for epoch in range(1, EPOCHS + 1):
        trainer.train_epoch(train)
        scores, _ = trainer.evaluate(val)
        trainer.scheduler.step(scores["total"])
        squared_error, elements = 0.0, 0
        predicted = []
        with torch.inference_mode():
            for readings, target, *_ in val:
                normalized = trainer.normalizer.normalize_input(readings.to(device))
                expected = trainer.normalizer.normalize_output(target.to(device))
                prediction = model(normalized, trainer.adj).Y_hat
                squared_error += (prediction - expected).square().sum().item()
                elements += expected.numel()
                if epoch == 18:
                    predicted.append(trainer.normalizer.denormalize_output(prediction).cpu().numpy())
        history.append(squared_error / elements)
        save(ORIGINAL, history, f"fixed_30_epoch_rerun_{device}")
        if epoch == 18:
            exact_weights = all(torch.equal(v.cpu(), selected[k]) for k, v in model.state_dict().items())
            max_delta = np.max(np.abs(np.concatenate(predicted) - archived_predictions))
            print(f"Original GNN epoch 18: exact_weights={exact_weights}, "
                  f"max_physical_delta={max_delta:.6g}", flush=True)


def train_regressor(name, data):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if name == "reliability_weighted":
        model = ReliabilityWeightedFusion()
        get_dataset = lambda split: tensors(data, split, True)
        unpack = lambda batch: (batch[0], batch[2], batch[1])
    else:
        factory = SOFTSWindowRegressor if name == "SOFTS_STAR_adapter" else InvertedAttentionRegressor
        model = factory()
        torch.manual_seed(SEED)
        get_dataset = lambda split: get_tensors(data, split)
        unpack = lambda batch: (batch[0], None, batch[1])
    train = loader(get_dataset("train"), shuffle=True)
    val = get_dataset("val")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    for _ in range(EPOCHS):
        model.train()
        for batch in train:
            x, stats, target = unpack(batch)
            optimizer.zero_grad(set_to_none=True)
            (model(x, stats) - target).square().mean().backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            errors = []
            for start in range(0, len(val), 64):
                x, stats, target = unpack(val[start:start + 64])
                errors.append((model(x, stats) - target).square())
            history.append(torch.cat(errors).mean().item())
        save(name, history, "fixed_30_epoch_rerun_cpu")


def frozen_heads(data, typical):
    torch.set_num_threads(3)
    gnn, norm, adjacency = load_backbone()
    cnn = ReliabilityWeightedFusion().eval()
    saved = torch.load(RESULTS / "fusion_features/reliability_weighted.pt", weights_only=True)
    cnn.load_state_dict(saved["state_dict"])
    np.testing.assert_array_equal(typical, saved["typical_step"].numpy())
    datasets = {}
    for split in ("train", "val"):
        window = data[split]
        graph, local, trust, _ = collect_candidates(window["x"], gnn, norm, adjacency, cnn)
        stats = torch.from_numpy(window["stats"])[:, PROBE_ORDER]
        target = norm.normalize_output(torch.from_numpy(window["y"]))
        datasets[split] = TensorDataset(graph, local, trust, stats, target)
    for name, mix in (("gnn_statistics_weights", False), ("gnn_cnn_statistics_fusion", True)):
        torch.manual_seed(SEED)
        head = ReliabilityHead(mix)
        train = loader(datasets["train"], shuffle=True)
        val = datasets["val"]
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        history = []
        for _ in range(EPOCHS):
            for *inputs, target in train:
                optimizer.zero_grad(set_to_none=True)
                (head(*inputs) - target).square().mean().backward()
                optimizer.step()
            history.append((predict(head, val) - val.tensors[-1]).square().mean().item())
            save(name, history, "fixed_30_epoch_rerun_cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("original", "others", "combine"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.part == "original":
        original(args.device)
    elif args.part == "others":
        data, typical = load_data()
        x, y = data["val"]["x"], data["val"]["y"]
        mean = np.stack(((x[:, 0]+x[:, 2])/2, (x[:, 1]+x[:, 3])/2,
                         (x[:, 4]+x[:, 5])/2, x[:, 6]), axis=-1)
        mse = (((mean.astype(np.float64) - y) / TARGET_SCALE.numpy())**2).mean()
        save("group_mean", [mse]*EPOCHS, "fixed_rule")
        recovered = RESULTS / FINE / "recovered_epoch_log.txt"
        values = re.findall(r"epoch=(\d+) val_mse=([0-9.]+)", recovered.read_text(encoding="utf-8"))
        assert [int(epoch) for epoch, _ in values] == list(range(1, EPOCHS+1))
        save(FINE, [float(value) for _, value in values], "original_recovered_console_log")
        for name in METHODS[1:4]:
            train_regressor(name, data)
        frozen_heads(data, typical)
    else:
        rows = []
        for method in METHODS:
            with (OUT / f"{method}.csv").open(newline="", encoding="utf-8") as stream:
                records = list(csv.DictReader(stream))
            assert [int(row["epoch"]) for row in records] == list(range(1, EPOCHS+1)), method
            rows.extend(records)
        with (OUT / "validation_mse.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()