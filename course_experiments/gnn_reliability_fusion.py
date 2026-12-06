"""Fit window-statistic fusion heads on the original TrustFusion-GNN."""

import csv

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from compare_fusion_models import load_predictions, score_subset
from fusion_features import RESULTS, ReliabilityWeightedFusion, load_data, predict as predict_cnn
from gnn import TrustFusionGNN, get_agricultural_config
from graph_builder import GraphBuilder
from normalization import DataNormalizer


OUT = RESULTS / "gnn_reliability_fusion"
GROUPS = ((0, 2), (1, 3), (4, 5), (6,))
PROBE_ORDER = tuple(probe for group in GROUPS for probe in group)
BATCH_SIZE = 64
SEED = 42


def load_backbone():
    model = TrustFusionGNN(
        hidden_dim=32, temporal_layers=1, gnn_layers=1, num_heads=2, dropout=0.1
    )
    model.load_state_dict(torch.load(RESULTS / "gnn.pt", weights_only=True, map_location="cpu"))
    config = get_agricultural_config()
    return model.eval(), DataNormalizer(config), GraphBuilder(config).get_combined_adjacency()


@torch.no_grad()
def collect_candidates(readings, model, normalizer, adjacency, temporal_model):
    """Extract candidates in the native GNN batch order and its normalized units."""
    readings = normalizer.normalize_input(torch.from_numpy(readings)[..., None])
    graph_values, local_values, trusts, original = [], [], [], []
    for batch in readings.split(BATCH_SIZE):
        result = model(batch, adjacency)
        projected = model.stage3.aggregator.sensor_proj(result.node_embeddings)
        graph_values.append(torch.cat([
            projected[:, indices, :, channel] for channel, indices in enumerate(GROUPS)
        ], dim=1))
        batch_size, sensors, steps, _ = batch.shape
        local = temporal_model.candidate(temporal_model.temporal(batch.reshape(-1, 1, steps)))
        local_values.append(local.reshape(batch_size, sensors, steps)[:, PROBE_ORDER])
        trusts.append(result.tau[:, PROBE_ORDER])
        original.append(result.Y_hat)
    return tuple(map(torch.cat, (graph_values, local_values, trusts, original)))


class ReliabilityHead(nn.Module):
    def __init__(self, mix_candidates):
        super().__init__()
        self.weight_delta = self.make_branch()
        self.candidate_gate = self.make_branch() if mix_candidates else None

    @staticmethod
    def make_branch():
        branch = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 4))
        nn.init.zeros_(branch[-1].weight)
        nn.init.zeros_(branch[-1].bias)
        return branch

    def forward(self, graph, local, trust, statistics):
        residual = self.weight_delta(statistics)
        gate_logits = self.candidate_gate(statistics) if self.candidate_gate is not None else None
        estimates = []
        start = 0
        for channel, probes in enumerate(GROUPS):
            stop = start + len(probes)
            candidates = graph[:, start:stop]
            if gate_logits is not None:
                gate = gate_logits[:, start:stop, channel].sigmoid().unsqueeze(-1)
                candidates = torch.lerp(candidates, local[:, start:stop], gate)
            scores = trust[:, start:stop]
            if len(probes) > 1:
                correction = residual[:, start:stop, channel].clamp(-20, 20).exp()
                scores = scores * correction
            weights = scores / (scores.sum(dim=1, keepdim=True) + 1e-8)
            estimates.append((weights.unsqueeze(-1) * candidates).sum(dim=1))
            start = stop
        return torch.stack(estimates, dim=-1)


@torch.no_grad()
def predict(head, dataset):
    return torch.cat([
        head(*batch[:-1]) for batch in DataLoader(dataset, batch_size=BATCH_SIZE)
    ])


def train_head(datasets, mix_candidates):
    torch.manual_seed(SEED)
    head = ReliabilityHead(mix_candidates)
    train = DataLoader(datasets["train"], batch_size=BATCH_SIZE, shuffle=True)
    validation = datasets["val"]
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, 101):
        for *inputs, target in train:
            optimizer.zero_grad(set_to_none=True)
            (head(*inputs) - target).square().mean().backward()
            optimizer.step()
        loss = (predict(head, validation) - validation.tensors[-1]).square().mean().item()
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = {key: val.detach().clone() for key, val in head.state_dict().items()}
        if epoch - best_epoch >= 10:
            break
    head.load_state_dict(best_state)
    return head, best_epoch, best_loss


def main():
    torch.set_num_threads(3)
    data, typical_step = load_data()
    model, normalizer, adjacency = load_backbone()
    cnn = ReliabilityWeightedFusion().eval()
    saved = torch.load(
        RESULTS / "fusion_features" / "reliability_weighted.pt", weights_only=True, map_location="cpu"
    )
    cnn.load_state_dict(saved["state_dict"])
    np.testing.assert_array_equal(typical_step, saved["typical_step"].numpy())
    target, faulty, predictions = load_predictions()
    np.testing.assert_allclose(
        predict_cnn(cnn, data, "test", use_statistics=True),
        predictions["reliability_weighted"],
        rtol=4e-6, atol=1e-4,
    )
    datasets = {}
    for name, split in data.items():
        graph, local, trust, original = collect_candidates(
            split["x"], model, normalizer, adjacency, cnn
        )
        statistics = torch.from_numpy(split["stats"])[:, PROBE_ORDER]
        y = normalizer.normalize_output(torch.from_numpy(split["y"]))
        datasets[name] = TensorDataset(graph, local, trust, statistics, y)
        if name == "test":
            np.testing.assert_array_equal(split["y"], target)
            torch.testing.assert_close(
                original,
                normalizer.normalize_output(torch.from_numpy(predictions["trustfusion_gnn"]).float()),
                rtol=0, atol=1e-6,
            )
            torch.testing.assert_close(predict(ReliabilityHead(False), datasets[name]), original)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, mix in (("gnn_statistics_weights", False), ("gnn_cnn_statistics_fusion", True)):
        head, epoch, loss = train_head(datasets, mix)
        predictions[name] = normalizer.denormalize_output(predict(head, datasets["test"])).numpy()
        checkpoint_path = OUT / f"{name}.pt"
        torch.save(
            {"head": head.state_dict(), "typical_step": torch.from_numpy(typical_step),
             "mix_candidates": mix, "seed": SEED, "best_epoch": epoch, "best_val_mse": loss},
            checkpoint_path,
        )
        print(f"{name}: validation MSE {loss:.8f}, best epoch {epoch}", flush=True)

    absolute = {name: np.abs(pred - target) for name, pred in predictions.items()}
    percentage = {name: 100 * err / np.abs(target) for name, err in absolute.items()}
    rows = []
    for subset, mask in (("faulty_timestamps", faulty), ("all", np.ones_like(faulty))):
        for row in score_subset(subset, mask, absolute, percentage):
            rows.append(row)
            print(f"{subset} {row['model']}: {row['overall_mape_pct']:.4f}%", flush=True)
    with (OUT / "fusion_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUT / "test_predictions.npz", target=target, faulty_times=faulty, **predictions)


if __name__ == "__main__":
    main()
