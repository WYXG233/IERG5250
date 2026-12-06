"""Compare environmental fusion with and without window statistics."""
from pathlib import Path
import csv
import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "trustfusion_gnn" / "collected_data"
RESULTS = HERE / "results"
OUT = RESULTS / "fusion_features"
ORIGINAL_GNN = RESULTS / "gnn_test.npz"
SENSOR_MIN = torch.tensor([-40, 0, -40, 0, 0, 0, 0], dtype=torch.float32)
SENSOR_SCALE = torch.tensor([120, 100, 120, 100, 100, 100, 65535], dtype=torch.float32)
TARGET_MIN = torch.tensor([-40, 0, 0, 0], dtype=torch.float32)
TARGET_SCALE = torch.tensor([120, 100, 100, 65535], dtype=torch.float32)
SENSOR_TO_TARGET = (0, 1, 0, 1, 2, 2, 3)
TARGET_NAMES = ("temperature", "humidity", "soil_moisture", "light")


def window_statistics(x, typical_step):
    """Return the five alarm-head statistics for each probe and window."""
    changes = np.abs(np.diff(x, axis=2))
    flat = changes <= typical_step[None, :, None] * 0.02
    run = np.zeros(flat.shape[:2], dtype=np.int64)
    longest = np.zeros_like(run)
    for step in range(flat.shape[-1]):
        run = (run + 1) * flat[:, :, step]
        longest = np.maximum(longest, run)
    moving_means = np.lib.stride_tricks.sliding_window_view(x, 8, axis=2).mean(-1)
    mean_span = np.ptp(moving_means, axis=-1)
    early_late = np.abs(x[:, :, -8:].mean(-1) - x[:, :, :8].mean(-1))
    scale = typical_step[None, :]
    features = np.stack(
        [longest, changes.max(-1) / scale, changes.mean(-1) / scale,
         mean_span / scale, early_late / scale], axis=-1
    )
    return np.log1p(features).astype(np.float32)


class FusionEstimator(nn.Module):
    """Small temporal estimator with an optional window-statistic branch."""
    def __init__(self, use_statistics):
        super().__init__()
        self.use_statistics = use_statistics
        self.temporal = nn.Sequential(
            nn.Conv1d(7, 32, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1), nn.GELU(),
        )
        if use_statistics:
            self.statistical = nn.Sequential(nn.Linear(35, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
            self.output = nn.Conv1d(48, 4, kernel_size=1)
        else:
            self.output = nn.Conv1d(32, 4, kernel_size=1)

    def forward(self, readings, statistics=None):
        temporal = self.temporal(readings)
        if self.use_statistics:
            context = self.statistical(statistics).unsqueeze(-1).expand(-1, -1, temporal.shape[-1])
            temporal = torch.cat([temporal, context], dim=1)
        return self.output(temporal).transpose(1, 2)


class SensorTimeTransformer(nn.Module):
    """Separable attention across sensors and time, inspired by recent fusion Transformers."""
    def __init__(self):
        super().__init__()
        width = 16
        self.sensor_embedding = nn.Parameter(torch.randn(1, 7, 1, width) * 0.02)
        self.value_projection = nn.Linear(1, width)
        sensor_layer = nn.TransformerEncoderLayer(width, 4, 32, dropout=0.1,
                                                   batch_first=True, norm_first=False)
        time_layer = nn.TransformerEncoderLayer(width, 4, 32, dropout=0.1,
                                                 batch_first=True, norm_first=False)
        self.sensor_encoder = nn.TransformerEncoder(sensor_layer, 1)
        self.time_encoder = nn.TransformerEncoder(time_layer, 1)
        self.output = nn.Linear(width, 4)

    def forward(self, readings, statistics=None):
        batch, sensors, steps = readings.shape
        tokens = self.value_projection(readings.unsqueeze(-1)) + self.sensor_embedding
        tokens = self.sensor_encoder(tokens.reshape(batch * steps, sensors, -1))
        tokens = tokens.reshape(batch, steps, sensors, -1).mean(dim=2)
        tokens = self.time_encoder(tokens)
        return self.output(tokens)


class ReliabilityWeightedFusion(nn.Module):
    """Learn per-probe candidates and reliability weights for each environment channel."""
    def __init__(self):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1), nn.GELU(),
        )
        self.candidate = nn.Conv1d(16, 1, kernel_size=1)
        self.reliability = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 4))

    def forward(self, readings, statistics):
        batch, sensors, steps = readings.shape
        sensor_features = readings.reshape(batch * sensors, 1, steps)
        candidates = self.candidate(self.temporal(sensor_features)).reshape(batch, sensors, steps)
        log_weights = self.reliability(statistics.reshape(batch, sensors, 5))
        output_channels = []
        for channel, indices in enumerate(((0, 2), (1, 3), (4, 5), (6,))):
            idx = torch.tensor(indices, device=readings.device)
            weights = torch.softmax(log_weights[:, idx, channel], dim=1)
            values = candidates[:, idx] * weights.unsqueeze(-1)
            output_channels.append(values.sum(dim=1))
        return torch.stack(output_channels, dim=-1)


def load_data():
    data = {}
    for split in ("train", "val", "test"):
        with np.load(DATA / f"{split}.npz") as archive:
            data[split] = {
                "x": archive["X"][..., 0].astype(np.float32),
                "y": archive["fusion_target"].astype(np.float32),
                "faults": archive["fault_mask"].any(axis=2),
            }
    healthy = ~data["train"]["faults"].any(axis=1)
    typical_step = np.median(
        np.abs(np.diff(data["train"]["x"][healthy], axis=2)), axis=(0, 2)
    ).clip(1e-8)
    for split in data:
        data[split]["stats"] = window_statistics(data[split]["x"], typical_step)
    return data, typical_step


def tensors(data, split, use_statistics):
    x = (data[split]["x"] - SENSOR_MIN.numpy()[None, :, None]) / SENSOR_SCALE.numpy()[None, :, None]
    y = (data[split]["y"] - TARGET_MIN.numpy()[None, None, :]) / TARGET_SCALE.numpy()[None, None, :]
    features = data[split]["stats"].reshape(len(x), 35)
    result = [torch.from_numpy(x), torch.from_numpy(y)]
    if use_statistics:
        result.append(torch.from_numpy(features))
    return TensorDataset(*result)


def build_model(name):
    if name == "sensor_only":
        return FusionEstimator(False), False
    if name == "sensor_plus_statistics":
        return FusionEstimator(True), True
    if name == "sensor_time_transformer":
        return SensorTimeTransformer(), False
    if name == "reliability_weighted":
        return ReliabilityWeightedFusion(), True
    raise ValueError(f"Unknown estimator: {name}")


def train_estimator(data, name, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model, use_statistics = build_model(name)
    train_loader = DataLoader(tensors(data, "train", use_statistics), batch_size=64, shuffle=True)
    validation = tensors(data, "val", use_statistics)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, stale = float("inf"), None, 0
    for epoch in range(1, 41):
        model.train()
        for batch in train_loader:
            readings, target = batch[:2]
            statistics = batch[2] if use_statistics else None
            prediction = model(readings, statistics)
            loss = (prediction - target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_losses = []
            for start in range(0, len(validation), 64):
                batch = validation[start:start + 64]
                pred = model(batch[0], batch[2] if use_statistics else None)
                val_losses.append((pred - batch[1]).square().mean().item())
        val_loss = float(np.mean(val_losses))
        if val_loss < best_loss:
            best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 8:
                break
    model.load_state_dict(best_state)
    return model, best_loss, epoch


def predict(model, data, split, use_statistics):
    dataset = tensors(data, split, use_statistics)
    predictions = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(dataset), 64):
            batch = dataset[start:start + 64]
            pred = model(batch[0], batch[2] if use_statistics else None)
            physical = pred * TARGET_SCALE + TARGET_MIN
            predictions.append(physical.numpy())
    return np.concatenate(predictions)


def direct_mean(data, split):
    x = data[split]["x"]
    return np.stack([
        x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4], x[:, 5], x[:, 6]
    ], axis=-1)


def simple_group_fusion(data, split):
    x = data[split]["x"]
    return np.stack([(x[:, 0] + x[:, 2]) / 2, (x[:, 1] + x[:, 3]) / 2,
                     (x[:, 4] + x[:, 5]) / 2, x[:, 6]], axis=-1)


def summarize(name, pred, target, faulty, faulty_times):
    rows = []
    groups = [("all", pred, target),
              ("healthy_windows", pred[~faulty], target[~faulty]),
              ("faulty_windows", pred[faulty], target[faulty])]
    for group_name, group_pred, group_target in groups:
        error = group_pred - group_target
        row = {"model": name, "subset": group_name, "windows": len(group_target), "timestamps": len(group_target) * target.shape[1]}
        for index, metric in enumerate(TARGET_NAMES):
            row[f"{metric}_mae"] = float(np.abs(error[..., index]).mean())
            row[f"{metric}_rmse"] = float(np.sqrt(np.square(error[..., index]).mean()))
            row[f"{metric}_mape_pct"] = float((np.abs(error[..., index]) / np.maximum(np.abs(group_target[..., index]), 1e-8)).mean() * 100)
        row["overall_mape_pct"] = float((np.abs(error) / np.maximum(np.abs(group_target), 1e-8)).mean() * 100)
        rows.append(row)
    error = pred[faulty_times] - target[faulty_times]
    row = {"model": name, "subset": "faulty_timestamps", "windows": int(faulty.sum()), "timestamps": int(faulty_times.sum())}
    for index, metric in enumerate(TARGET_NAMES):
        row[f"{metric}_mae"] = float(np.abs(error[..., index]).mean())
        row[f"{metric}_rmse"] = float(np.sqrt(np.square(error[..., index]).mean()))
        row[f"{metric}_mape_pct"] = float((np.abs(error[..., index]) / np.maximum(np.abs(target[faulty_times][..., index]), 1e-8)).mean() * 100)
    row["overall_mape_pct"] = float((np.abs(error) / np.maximum(np.abs(target[faulty_times]), 1e-8)).mean() * 100)
    rows.append(row)
    return rows


def paired_bootstrap(predictions, target, seed=42, repetitions=2000):
    """Window-level paired intervals for changes in channel MAE."""
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(target), size=(repetitions, len(target)))
    comparisons = []
    pairs = [("sensor_plus_statistics", "sensor_only"),
             ("sensor_time_transformer", "trustfusion_gnn"),
             ("reliability_weighted", "trustfusion_gnn"),
             ("sensor_plus_statistics", "trustfusion_gnn"),
             ("group_mean", "trustfusion_gnn")]
    for candidate, reference in pairs:
        delta = np.abs(predictions[candidate] - target) - np.abs(predictions[reference] - target)
        channel_deltas = delta.mean(axis=1)
        channel_boot = channel_deltas[samples].mean(axis=1)
        for index, name in enumerate(TARGET_NAMES):
            low, high = np.quantile(channel_boot[:, index], [0.025, 0.975])
            comparisons.append({"candidate": candidate, "reference": reference,
                                "metric": f"{name}_mae_delta", "mean_delta": float(channel_deltas[:, index].mean()),
                                "ci95_low": float(low), "ci95_high": float(high),
                                "interpretation": "negative favors candidate"})
        normalized = channel_deltas / TARGET_SCALE.numpy()[None, :]
        normalized_boot = normalized[samples].mean(axis=1).mean(axis=1)
        low, high = np.quantile(normalized_boot, [0.025, 0.975])
        comparisons.append({"candidate": candidate, "reference": reference,
                            "metric": "macro_normalized_mae_delta",
                            "mean_delta": float(normalized.mean()), "ci95_low": float(low),
                            "ci95_high": float(high), "interpretation": "negative favors candidate"})
    return comparisons


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, typical_step = load_data()
    target = data["test"]["y"]
    faulty = data["test"]["faults"].any(axis=1)
    with np.load(DATA / "test.npz") as archive:
        faulty_times = archive["fault_mask"].astype(bool).any(axis=1)
    predictions = {
        "group_mean": simple_group_fusion(data, "test"),
    }
    gnn = np.load(ORIGINAL_GNN)["fusion"]
    if gnn.shape != target.shape:
        raise ValueError(f"GNN output {gnn.shape} does not align with targets {target.shape}")
    predictions["trustfusion_gnn"] = gnn
    for name in ("sensor_only", "sensor_plus_statistics", "sensor_time_transformer", "reliability_weighted"):
        _, use_statistics = build_model(name)
        model, val_loss, epochs = train_estimator(data, name, seed=42)
        predictions[name] = predict(model, data, "test", use_statistics)
        torch.save({"state_dict": model.state_dict(), "use_statistics": use_statistics,
                    "typical_step": torch.from_numpy(typical_step), "best_val_mse": val_loss,
                    "epochs_trained": epochs}, OUT / f"{name}.pt")
        print(f"{name}: best validation normalized MSE={val_loss:.6f}, selected epoch={epochs}")
    rows = []
    for name, pred in predictions.items():
        rows.extend(summarize(name, pred, target, faulty, faulty_times))
    with (OUT / "fusion_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    intervals = paired_bootstrap(predictions, target)
    with (OUT / "paired_bootstrap.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=intervals[0].keys())
        writer.writeheader()
        writer.writerows(intervals)
    np.savez_compressed(OUT / "test_predictions.npz", target=target, faulty=faulty, **predictions)
    print((OUT / "fusion_metrics.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
