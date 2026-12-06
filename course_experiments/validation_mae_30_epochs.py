"""Measure per-channel validation MAE for 30 epochs without replacing checkpoints."""
import argparse
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from fusion_features import DATA, RESULTS, TARGET_SCALE, ReliabilityWeightedFusion, load_data, tensors
from gnn import SensorDataset, Trainer, TrustFusionGNN, get_agricultural_config
from gnn_reliability_fusion import PROBE_ORDER, ReliabilityHead, collect_candidates, load_backbone, predict
from recent_fusion_baselines import InvertedAttentionRegressor, SOFTSWindowRegressor, get_tensors

from trainable_gnn_fusion import build_gnn, build_cnn, cnn_candidates, graph_candidates

EPOCHS = 30
SEED = 42
OUT = RESULTS / "validation_mae_30_epochs"
FINE = "gnn_trainable_fusion"
ORIGINAL = "original_gnn"
METHODS = ("group_mean", "reliability_weighted", "SOFTS_STAR_adapter", "iTransformer_adapter",
           ORIGINAL, "gnn_statistics_weights", "gnn_cnn_statistics_fusion", FINE)


FIELDS = ["method", "epoch", "temperature_mae_c", "humidity_mae_pp",
          "soil_moisture_mae_pp", "light_mae_lux", "source"]


def physical_mae(prediction, expected):
    return ((prediction - expected).abs() * TARGET_SCALE.to(prediction.device)).mean(dim=(0, 1)).cpu().tolist()


def save(method, values, source):
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite score for {method}")
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{method}.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows((method, epoch, *value, source) for epoch, value in enumerate(values, 1))
    tmp.replace(dest)
    print(f"{method} epoch {len(values):2d}: {values[-1]}", flush=True)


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
    for _ in range(EPOCHS):
        trainer.train_epoch(train)
        scores, _ = trainer.evaluate(val)
        trainer.scheduler.step(scores["total"])
        errors = []
        with torch.inference_mode():
            for readings, target, *_ in val:
                normalized = trainer.normalizer.normalize_input(readings.to(device))
                expected = trainer.normalizer.normalize_output(target.to(device))
                prediction = model(normalized, trainer.adj).Y_hat
                errors.append((prediction - expected).abs().cpu())
        history.append((torch.cat(errors) * TARGET_SCALE).mean(dim=(0, 1)).tolist())
        save(ORIGINAL, history, f"fixed_30_epoch_rerun_{device}")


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
                errors.append((model(x, stats) - target).abs())
            history.append((torch.cat(errors) * TARGET_SCALE).mean(dim=(0, 1)).tolist())
        save(name, history, "fixed_30_epoch_rerun_cpu")


def frozen_heads(data, typical):
    torch.set_num_threads(3)
    gnn, norm, adjacency = load_backbone()
    cnn = ReliabilityWeightedFusion().eval()
    saved = torch.load(RESULTS / "fusion_features/reliability_weighted.pt", weights_only=True, map_location="cpu")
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
            history.append(physical_mae(predict(head, val), val.tensors[-1]))
            save(name, history, "fixed_30_epoch_rerun_cpu")


def fine_tuned(device):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED) if device == "cuda" else None
    np.random.seed(SEED)
    data, study_steps = load_data()
    _, norm, adjacency = load_backbone()
    model = build_gnn().to(device)
    cnn, steps = build_cnn()
    np.testing.assert_array_equal(study_steps, steps.numpy())
    head = ReliabilityHead(True).to(device)
    source = RESULTS / "gnn_reliability_fusion/gnn_cnn_statistics_fusion.pt"
    head.load_state_dict(torch.load(source, weights_only=True, map_location="cpu")["head"])
    adjacency = adjacency.to(device)
    datasets = {}
    for split in ("train", "val"):
        sample = data[split]
        inputs = norm.normalize_input(torch.from_numpy(sample["x"])[..., None])
        local = cnn_candidates(sample["x"], norm, cnn)
        statistics = torch.from_numpy(sample["stats"])[:, PROBE_ORDER]
        target = norm.normalize_output(torch.from_numpy(sample["y"]))
        datasets[split] = TensorDataset(inputs, local, statistics, target)
    train = loader(datasets["train"], shuffle=True)
    val = loader(datasets["val"])
    optimizer = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": 0.0001},
         {"params": head.parameters(), "lr": 0.001}],
        weight_decay=0.0001,
    )
    parameters = list(model.parameters()) + list(head.parameters())

    def forward(batch):
        readings, local, statistics, target = [value.to(device) for value in batch]
        output = model(readings, adjacency)
        return head(graph_candidates(model, output), local, output.tau[:, PROBE_ORDER], statistics), target

    history = []
    for _ in range(EPOCHS):
        model.train()
        head.train()
        for batch in train:
            optimizer.zero_grad(set_to_none=True)
            pred, target = forward(batch)
            (pred - target).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        model.eval()
        head.eval()
        with torch.inference_mode():
            errors = []
            for batch in val:
                pred, target = forward(batch)
                errors.append((pred - target).abs().cpu())
            history.append((torch.cat(errors) * TARGET_SCALE).mean(dim=(0, 1)).tolist())
        save(FINE, history, f"fixed_30_epoch_rerun_{device}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("original", "fine", "others", "combine"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.part == "original":
        original(args.device)
    elif args.part == "fine":
        fine_tuned(args.device)
    elif args.part == "others":
        data, typical = load_data()
        x, y = data["val"]["x"], data["val"]["y"]
        mean = np.stack(((x[:, 0]+x[:, 2])/2, (x[:, 1]+x[:, 3])/2,
                         (x[:, 4]+x[:, 5])/2, x[:, 6]), axis=-1)
        mae = np.abs(mean.astype(np.float64) - y).mean(axis=(0, 1)).tolist()
        save("group_mean", [mae]*EPOCHS, "fixed_rule")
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
        with (OUT / "validation_mae.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()