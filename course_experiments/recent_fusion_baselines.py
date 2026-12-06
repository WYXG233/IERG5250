"""Task-adapted SOFTS and iTransformer fusion baselines for window regression.

The models keep the papers' cross-series fusion mechanisms and use a regression
head for aligned environmental targets at the same 60 time steps.
"""
import copy
import csv

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from fusion_features import (
    DATA, RESULTS, SENSOR_MIN, SENSOR_SCALE, TARGET_MIN, TARGET_SCALE,
    TARGET_NAMES, load_data, summarize,
)
from softs_star import EncoderLayer, STAR


OUT = RESULTS / "star_fusion_rerun"


class SOFTSWindowRegressor(nn.Module):
    """Series-core fusion followed by per-time environmental regression."""
    def __init__(self, steps=60, width=32, core_width=16):
        super().__init__()
        self.embedding = nn.Linear(steps, width)
        self.series_core = nn.ModuleList(
            EncoderLayer(STAR(width, core_width), width, d_ff=64, dropout=0.1, activation="gelu")
            for _ in range(2)
        )
        self.head = nn.Sequential(nn.Linear(width * 7, 128), nn.GELU(), nn.Linear(128, 4 * steps))
        self.steps = steps

    def forward(self, readings, statistics=None):
        series = self.embedding(readings)
        for layer in self.series_core:
            series, _ = layer(series)
        output = self.head(series.flatten(start_dim=1))
        return output.reshape(len(readings), self.steps, 4)


class InvertedAttentionRegressor(nn.Module):
    """iTransformer-style sensor tokens with attention across variables."""
    def __init__(self, steps=60, width=32):
        super().__init__()
        self.embedding = nn.Linear(steps, width)
        layer = nn.TransformerEncoderLayer(width, 4, 64, dropout=0.1,
                                           batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.head = nn.Sequential(nn.Linear(width * 7, 128), nn.GELU(), nn.Linear(128, 4 * steps))
        self.steps = steps

    def forward(self, readings, statistics=None):
        tokens = self.encoder(self.embedding(readings))
        output = self.head(tokens.flatten(start_dim=1))
        return output.reshape(len(readings), self.steps, 4)


def get_tensors(data, split):
    x = (data[split]["x"] - SENSOR_MIN.numpy()[None, :, None]) / SENSOR_SCALE.numpy()[None, :, None]
    y = (data[split]["y"] - TARGET_MIN.numpy()[None, None, :]) / TARGET_SCALE.numpy()[None, None, :]
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def train(model, data, seed=42):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train_data = get_tensors(data, "train")
    val_data = get_tensors(data, "val")
    loader = DataLoader(train_data, batch_size=64, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    for epoch in range(1, 41):
        model.train()
        for readings, target in loader:
            prediction = model(readings)
            loss = (prediction - target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_errors = []
            for start in range(0, len(val_data), 64):
                readings, target = val_data[start:start + 64]
                val_errors.append((model(readings) - target).square().mean().item())
        val_loss = float(np.mean(val_errors))
        if val_loss < best_loss:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    return model, best_loss, best_epoch, epoch


def predict(model, data, split):
    dataset = get_tensors(data, split)
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(dataset), 64):
            readings, _ = dataset[start:start + 64]
            prediction = model(readings)
            chunks.append((prediction * TARGET_SCALE + TARGET_MIN).numpy())
    return np.concatenate(chunks)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_data()
    target = data["test"]["y"]
    faulty_windows = data["test"]["faults"].any(axis=1)
    with np.load(DATA / "test.npz") as archive:
        faulty_times = archive["fault_mask"].astype(bool).any(axis=1)

    predictions = {}
    model_factories = (("SOFTS_STAR_adapter", SOFTSWindowRegressor),
                       ("iTransformer_adapter", InvertedAttentionRegressor))
    for name, model_factory in model_factories:
        torch.manual_seed(42)
        model = model_factory()
        model, best_val_mse, best_epoch, epochs_run = train(model, data)
        predictions[name] = predict(model, data, "test")
        torch.save({"state_dict": model.state_dict(), "best_val_mse": best_val_mse,
                    "selected_epoch": best_epoch, "epochs_run": epochs_run,
                    "seed": 42}, OUT / f"{name}.pt")
        print(f"{name}: best normalized validation MSE={best_val_mse:.8f}, "
              f"selected epoch={best_epoch} of {epochs_run}", flush=True)

    base_file = RESULTS / "fusion_features" / "test_predictions.npz"
    with np.load(base_file) as archive:
        np.testing.assert_array_equal(archive["target"], target)
        np.testing.assert_array_equal(archive["faulty"], faulty_windows)
        for name in ("group_mean", "trustfusion_gnn", "reliability_weighted"):
            predictions[name] = archive[name]

    rows = []
    for name, prediction in predictions.items():
        rows.extend(summarize(name, prediction, target, faulty_windows, faulty_times))
    with (OUT / "fusion_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT / "test_predictions.npz", target=target,
                        faulty_windows=faulty_windows, faulty_times=faulty_times, **predictions)
    print("Model, faulty-time MAE and MAPE by output")
    for row in rows:
        if row["subset"] == "faulty_timestamps":
            print(row["model"], [round(row[f"{name}_mae"], 3) for name in TARGET_NAMES],
                  [round(row[f"{name}_mape_pct"], 3) for name in TARGET_NAMES],
                  round(row["overall_mape_pct"], 3), flush=True)


if __name__ == "__main__":
    main()
