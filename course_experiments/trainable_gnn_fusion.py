"""Fine-tune TrustFusion-GNN jointly with the learned reliability fusion head."""

import copy
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from compare_fusion_models import load_predictions, score_subset
from fusion_features import RESULTS, ReliabilityWeightedFusion, load_data
from gnn import TrustFusionGNN, get_agricultural_config
from gnn_reliability_fusion import BATCH_SIZE, OUT as FROZEN_OUT, PROBE_ORDER, ReliabilityHead
from graph_builder import GraphBuilder
from normalization import DataNormalizer


OUT = RESULTS / "gnn_trainable_fusion"
GROUPS = ((0, 2), (1, 3), (4, 5), (6,))
SEED = 42
EPOCHS = 30
PATIENCE = 6
BOOTSTRAP_REPETITIONS = 10000


def build_gnn():
    model = TrustFusionGNN(
        hidden_dim=32, temporal_layers=1, gnn_layers=1, num_heads=2, dropout=0.1
    )
    model.load_state_dict(
        torch.load(RESULTS / "gnn.pt", weights_only=True, map_location="cpu")
    )
    return model


def build_cnn():
    cnn = ReliabilityWeightedFusion().eval()
    checkpoint = torch.load(
        RESULTS / "fusion_features" / "reliability_weighted.pt",
        weights_only=True,
        map_location="cpu",
    )
    cnn.load_state_dict(checkpoint["state_dict"])
    return cnn, checkpoint["typical_step"]


@torch.no_grad()
def cnn_candidates(x, normalizer, cnn):
    values = normalizer.normalize_input(torch.from_numpy(x)[..., None])
    batch, sensors, steps, _ = values.shape
    candidates = cnn.candidate(
        cnn.temporal(values.reshape(batch * sensors, 1, steps))
    )
    return candidates.reshape(batch, sensors, steps)[:, PROBE_ORDER]


def graph_candidates(model, output):
    projected = model.stage3.aggregator.sensor_proj(output.node_embeddings)
    return torch.cat(
        [
            projected[:, indices, :, channel]
            for channel, indices in enumerate(GROUPS)
        ],
        dim=1,
    )


def predict(model, head, dataset, adjacency, batch_size=BATCH_SIZE):
    model.eval()
    head.eval()
    outputs = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.inference_mode():
        for readings, local, statistics, _ in loader:
            result = model(readings, adjacency)
            graph = graph_candidates(model, result)
            trust = result.tau[:, PROBE_ORDER]
            outputs.append(head(graph, local, trust, statistics))
    return torch.cat(outputs)


def fit(model, head, datasets, adjacency):
    loader = DataLoader(datasets["train"], batch_size=BATCH_SIZE, shuffle=True)
    validation = datasets["val"]
    gnn_parameters = list(model.parameters())
    head_parameters = list(head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": gnn_parameters, "lr": 0.0001},
            {"params": head_parameters, "lr": 0.001},
        ],
        weight_decay=0.0001,
    )
    best_loss, best_epoch, best_model, best_head = float("inf"), 0, None, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        head.train()
        for readings, local, statistics, target in loader:
            optimizer.zero_grad(set_to_none=True)
            result = model(readings, adjacency)
            graph = graph_candidates(model, result)
            trust = result.tau[:, PROBE_ORDER]
            prediction = head(graph, local, trust, statistics)
            loss = (prediction - target).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gnn_parameters + head_parameters, 1.0)
            optimizer.step()

        prediction = predict(model, head, validation, adjacency)
        val_loss = (prediction - validation.tensors[-1]).square().mean().item()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_model = copy.deepcopy(model.state_dict())
            best_head = copy.deepcopy(head.state_dict())
        print(
            f"epoch={epoch} val_mse={val_loss:.8f} best={best_loss:.8f}",
            flush=True,
        )
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_model)
    head.load_state_dict(best_head)
    return best_epoch, best_loss, epoch


def paired_intervals(candidate_errors, reference_errors, mask):
    """Paired window bootstrap of macro MAPE differences on selected seconds."""
    rows = []
    counts = mask.sum(axis=1)
    selected = counts > 0
    n_windows = int(selected.sum())
    rng = np.random.default_rng(SEED)
    draws = rng.integers(n_windows, size=(BOOTSTRAP_REPETITIONS, n_windows))
    window_counts = counts[selected]
    for name, errors in reference_errors.items():
        delta = candidate_errors - errors
        per_timestamp = delta.mean(axis=-1)
        window_totals = (per_timestamp * mask).sum(axis=1)[selected]
        sampled_delta = window_totals[draws].sum(axis=1) / window_counts[draws].sum(axis=1)
        reference_delta = window_totals.sum() / counts.sum()
        rows.append(
            {
                "candidate": "gnn_trainable_fusion",
                "baseline": name,
                "subset": "faulty_timestamps",
                "windows": n_windows,
                "timestamps": int(counts.sum()),
                "resamples": BOOTSTRAP_REPETITIONS,
                "seed": SEED,
                "delta_mape_pp": reference_delta,
                "ci95_low_pp": float(np.quantile(sampled_delta, 0.025)),
                "ci95_high_pp": float(np.quantile(sampled_delta, 0.975)),
            }
        )
    return rows


def main():
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    data, typical_step = load_data()
    target, faulty, predictions = load_predictions()

    with np.load(FROZEN_OUT / "test_predictions.npz") as frozen_predictions:
        np.testing.assert_array_equal(frozen_predictions["target"], target)
        np.testing.assert_array_equal(frozen_predictions["faulty_times"], faulty)
        for name in ("gnn_statistics_weights", "gnn_cnn_statistics_fusion"):
            predictions[name] = frozen_predictions[name]

    model = build_gnn()
    config = get_agricultural_config()
    normalizer = DataNormalizer(config)
    adjacency = GraphBuilder(config).get_combined_adjacency()
    cnn, cnn_typical_step = build_cnn()
    np.testing.assert_array_equal(typical_step, cnn_typical_step.numpy())

    frozen_checkpoint = torch.load(
        FROZEN_OUT / "gnn_cnn_statistics_fusion.pt",
        weights_only=True,
        map_location="cpu",
    )
    head = ReliabilityHead(mix_candidates=True)
    head.load_state_dict(frozen_checkpoint["head"])

    datasets = {}
    for split_name, split in data.items():
        readings = normalizer.normalize_input(torch.from_numpy(split["x"])[..., None])
        local = cnn_candidates(split["x"], normalizer, cnn)
        statistics = torch.from_numpy(split["stats"])[:, PROBE_ORDER]
        target_norm = normalizer.normalize_output(torch.from_numpy(split["y"]))
        datasets[split_name] = TensorDataset(readings, local, statistics, target_norm)

    # Verify that training starts from the exact frozen-GNN combined predictor.
    warm = predict(model, head, datasets["test"], adjacency)
    expected = torch.from_numpy(predictions["gnn_cnn_statistics_fusion"]).float()
    torch.testing.assert_close(
        normalizer.denormalize_output(warm), expected, rtol=4e-6, atol=1e-4
    )
    print("warm-start prediction matches frozen-GNN baseline", flush=True)

    best_epoch, best_loss, epochs_run = fit(model, head, datasets, adjacency)
    predictions["gnn_trainable_fusion"] = normalizer.denormalize_output(
        predict(model, head, datasets["test"], adjacency)
    ).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "gnn": model.state_dict(),
            "head": head.state_dict(),
            "cnn_checkpoint": str(RESULTS / "fusion_features" / "reliability_weighted.pt"),
            "typical_step": torch.from_numpy(typical_step),
            "seed": SEED,
            "gnn_learning_rate": 0.0001,
            "head_learning_rate": 0.001,
            "weight_decay": 0.0001,
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
            "best_val_mse": best_loss,
            "loss": "normalized environmental-target MSE",
        },
        OUT / "gnn_trainable_fusion.pt",
    )

    absolute = {
        name: np.abs(prediction - target)
        for name, prediction in predictions.items()
    }
    percentage = {
        name: 100 * error / np.abs(target)
        for name, error in absolute.items()
    }
    rows = []
    for subset, mask in (
        ("faulty_timestamps", faulty),
        ("all", np.ones_like(faulty)),
    ):
        for row in score_subset(subset, mask, absolute, percentage):
            rows.append(row)
            print(
                f"{subset} {row['model']}: {row['overall_mape_pct']:.4f}%",
                flush=True,
            )
    with (OUT / "fusion_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    reference_errors = {
        name: percentage[name]
        for name in (
            "gnn_cnn_statistics_fusion",
            "trustfusion_gnn",
            "reliability_weighted",
            "group_mean",
        )
    }
    intervals = paired_intervals(
        percentage["gnn_trainable_fusion"], reference_errors, faulty
    )
    with (OUT / "paired_mape_intervals.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=intervals[0])
        writer.writeheader()
        writer.writerows(intervals)
    np.savez_compressed(
        OUT / "test_predictions.npz",
        target=target,
        faulty_times=faulty,
        **predictions,
    )


if __name__ == "__main__":
    main()
