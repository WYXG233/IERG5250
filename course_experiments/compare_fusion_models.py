"""Score the five fixed test predictions in physical units, with paired window intervals."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "star_fusion_rerun"
DATA = HERE.parent / "trustfusion_gnn" / "collected_data" / "test.npz"
SENSORS = ("temp_1", "humidity_1", "temp_2", "humidity_2", "soil_1", "soil_2", "light")
TARGETS = ("temperature", "humidity", "soil_moisture", "light")
PROPOSED = "reliability_weighted"
MODELS = (PROPOSED, "SOFTS_STAR_adapter", "iTransformer_adapter", "trustfusion_gnn", "group_mean")
REPETITIONS = 10000
BOOTSTRAP_SEED = 42


def load_predictions():
    hashes = json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))["data_sha256"]
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != hashes["test"]:
        raise ValueError("Test archive does not match the recorded dataset.")
    with np.load(DATA) as data:
        np.testing.assert_array_equal(data["sensor_ids"], SENSORS)
        target = data["fusion_target"].astype(np.float64)
        faulty_times = data["fault_mask"].astype(bool).any(axis=1)
        readings = data["X"][..., 0]
        physical_mean = np.stack([(readings[:, 0] + readings[:, 2]) / 2,
                                  (readings[:, 1] + readings[:, 3]) / 2,
                                  (readings[:, 4] + readings[:, 5]) / 2, readings[:, 6]], axis=-1)

    with np.load(OUT / "test_predictions.npz") as rerun:
        np.testing.assert_array_equal(rerun["target"], target)
        np.testing.assert_array_equal(rerun["faulty_times"], faulty_times)
        np.testing.assert_array_equal(rerun["faulty_windows"], faulty_times.any(axis=1))
        np.testing.assert_array_equal(rerun["group_mean"], physical_mean)
        predictions = {name: rerun[name].astype(np.float64) for name in MODELS}
    with np.load(RESULTS / "gnn_test.npz") as gnn:
        np.testing.assert_array_equal(predictions["trustfusion_gnn"], gnn["fusion"])
    with np.load(RESULTS / "fusion_features" / "test_predictions.npz") as saved:
        np.testing.assert_array_equal(saved["target"], target)
        np.testing.assert_array_equal(saved["faulty"], faulty_times.any(axis=1))
        np.testing.assert_array_equal(predictions[PROPOSED], saved[PROPOSED])
    if not np.isfinite(target).all() or np.any(target == 0):
        raise ValueError("This evaluation requires finite, nonzero environmental targets for MAPE.")
    for name, values in predictions.items():
        if values.shape != target.shape or not np.isfinite(values).all():
            raise ValueError(f"Unexpected shape or nonfinite predictions for {name}.")
    return target, faulty_times, predictions


def score_subset(name, mask, absolute_errors, percentage_errors):
    rows = []
    for model in absolute_errors:
        mae = absolute_errors[model][mask].mean(axis=0)
        mape = percentage_errors[model][mask].mean(axis=0)
        row = {"model": model, "subset": name, "windows": int(mask.any(axis=1).sum()),
               "timestamps": int(mask.sum()), "overall_mape_pct": mape.mean()}
        for idx, channel in enumerate(TARGETS):
            row[f"{channel}_mae"] = mae[idx]
            row[f"{channel}_mape_pct"] = mape[idx]
        rows.append(row)
    return rows


def paired_intervals(name, mask, percentage_errors):
    """Sample contributing windows with replacement, keeping all selected seconds together."""
    counts = mask.sum(axis=1)
    selected = counts > 0
    n = int(selected.sum())
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(REPETITIONS, n))
    denominators = counts[selected][draws].sum(axis=1)
    rows = []
    for baseline in MODELS[1:]:
        difference = (percentage_errors[PROPOSED] - percentage_errors[baseline]).mean(axis=2)
        window_totals = (difference * mask).sum(axis=1)[selected]
        sampled_delta = window_totals[draws].sum(axis=1) / denominators
        low, high = np.quantile(sampled_delta, [0.025, 0.975])
        rows.append({"candidate": PROPOSED, "baseline": baseline, "subset": name,
                     "windows": n, "timestamps": int(counts.sum()), "resamples": REPETITIONS,
                     "seed": BOOTSTRAP_SEED, "delta_mape_pp": window_totals.sum() / counts.sum(),
                     "ci95_low_pp": low, "ci95_high_pp": high})
    return rows


def write_csv(filename, rows):
    with (OUT / filename).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    target, faulty, predictions = load_predictions()
    absolute = {m: np.abs(p - target) for m, p in predictions.items()}
    percentage = {m: 100 * e / np.abs(target) for m, e in absolute.items()}
    masks = {"faulty_timestamps": faulty, "all": np.ones_like(faulty), "no_active_fault": ~faulty}
    metrics, intervals = [], []
    for name, mask in masks.items():
        metrics.extend(score_subset(name, mask, absolute, percentage))
        intervals.extend(paired_intervals(name, mask, percentage))
    write_csv("verified_metrics.csv", metrics)
    write_csv("paired_mape_intervals.csv", intervals)


if __name__ == "__main__":
    main()
