"""Reproducible CPU inference benchmark of the saved fusion experiments.

Includes normalization, window statistics, all required frozen networks and
output denormalization. Excludes disk I/O, model loading and window acquisition.
"""
import csv
import json
import platform
import time

import numpy as np
import torch

from fusion_features import (DATA, RESULTS, SENSOR_MIN, SENSOR_SCALE, TARGET_MIN,
                             TARGET_SCALE, ReliabilityWeightedFusion, window_statistics)
from gnn_reliability_fusion import load_backbone, ReliabilityHead, PROBE_ORDER
from trainable_gnn_fusion import graph_candidates
from recent_fusion_baselines import SOFTSWindowRegressor, InvertedAttentionRegressor


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def main():
    torch.set_num_threads(3)
    torch.manual_seed(42)
    with np.load(DATA / "test.npz") as archive:
        x = archive["X"][..., 0].astype(np.float32)
    cnn_path = RESULTS / "fusion_features/reliability_weighted.pt"
    cnn_saved = checkpoint(cnn_path)
    typical = cnn_saved["typical_step"].numpy()
    cnn = ReliabilityWeightedFusion().eval()
    cnn.load_state_dict(cnn_saved["state_dict"])
    original, norm, adjacency = load_backbone()
    specs = []

    def simple(raw):
        return np.stack([(raw[:, 0]+raw[:, 2])/2, (raw[:, 1]+raw[:, 3])/2,
                         (raw[:, 4]+raw[:, 5])/2, raw[:, 6]], axis=-1)

    specs.append(("group_mean", simple, [], [], 0))
    def normalized(raw):
        return (torch.from_numpy(raw)-SENSOR_MIN[None, :, None])/SENSOR_SCALE[None, :, None]
    def physical(y):
        return (y*TARGET_SCALE+TARGET_MIN).numpy()
    def reliable(raw):
        stats = torch.from_numpy(window_statistics(raw, typical))
        return physical(cnn(normalized(raw), stats))
    specs.append(("reliability_weighted", reliable, [cnn], [cnn_path], sum(p.numel() for p in cnn.parameters())))
    for name, factory in (("SOFTS_STAR_adapter", SOFTSWindowRegressor),
                          ("iTransformer_adapter", InvertedAttentionRegressor)):
        path = RESULTS / "star_fusion_rerun" / (name+".pt")
        model = factory().eval()
        model.load_state_dict(checkpoint(path)["state_dict"])
        specs.append((name, lambda raw, m=model: physical(m(normalized(raw))),
                      [model], [path], sum(p.numel() for p in model.parameters())))
    def original_forward(raw):
        return norm.denormalize_output(original(norm.normalize_input(torch.from_numpy(raw)[..., None]), adjacency).Y_hat).numpy()
    specs.append(("trustfusion_gnn", original_forward, [original], [RESULTS/"gnn.pt"], 35400))
    # Only the temporal candidate branch of the fixed CNN is used by GNN heads.
    candidate_modules = [cnn.temporal, cnn.candidate]
    for name, mix in (("gnn_statistics_weights", False),
                      ("gnn_cnn_statistics_fusion", True), ("gnn_trainable_fusion", True)):
        trainable = name == "gnn_trainable_fusion"
        folder = "gnn_trainable_fusion" if trainable else "gnn_reliability_fusion"
        path = RESULTS / folder / (name+".pt")
        saved = checkpoint(path)
        backbone, _, _ = load_backbone()
        if trainable:
            backbone.load_state_dict(saved["gnn"])
        head = ReliabilityHead(mix).eval()
        head.load_state_dict(saved["head"])
        def combined(raw, model=backbone, h=head, use_cnn=mix):
            readings = norm.normalize_input(torch.from_numpy(raw)[..., None])
            stats = torch.from_numpy(window_statistics(raw, typical))[:, PROBE_ORDER]
            output = model(readings, adjacency)
            graph = graph_candidates(model, output)
            local = graph
            if use_cnn:
                b, s, t, _ = readings.shape
                local = cnn.candidate(cnn.temporal(readings.reshape(b*s, 1, t))).reshape(b,s,t)[:, PROBE_ORDER]
            return norm.denormalize_output(h(graph, local, output.tau[:, PROBE_ORDER], stats)).numpy()
        modules = [backbone, head] + (candidate_modules if mix else [])
        files = [path] + ([] if trainable else [RESULTS/"gnn.pt"]) + ([cnn_path] if mix else [])
        trained = sum(p.numel() for p in head.parameters()) + (35400 if trainable else 0)
        specs.append((name, combined, modules, files, trained))

    references = {}
    for folder in ("star_fusion_rerun", "gnn_reliability_fusion", "gnn_trainable_fusion"):
        with np.load(RESULTS/folder/"test_predictions.npz") as archive:
            for name in archive.files:
                if name in {s[0] for s in specs}:
                    references[name] = archive[name]
    rows, raw_times = [], {}
    with torch.inference_mode():
        for name, forward, modules, files, trained in specs:
            # Verify the benchmark executes the saved predictor in native batch order.
            actual = np.concatenate([forward(x[i:i+64]) for i in range(0,len(x),64)])
            np.testing.assert_allclose(actual, references[name], rtol=4e-6, atol=1e-4)
            params = {id(p):p for module in modules for p in module.parameters()}
            row = dict(model=name, inference_parameters=sum(p.numel() for p in params.values()),
                       experiment_optimized_parameters=trained,
                       parameter_bytes=sum(p.numel()*p.element_size() for p in params.values()),
                       required_checkpoint_bytes=sum(p.stat().st_size for p in files))
            raw_times[name] = {}
            for batch_size in (1, 64):
                def run():
                    return np.concatenate([forward(x[i:i+batch_size]) for i in range(0,len(x),batch_size)])
                for _ in range(1):
                    run()
                times = []
                for _ in range(5):
                    start = time.perf_counter()
                    run()
                    times.append((time.perf_counter()-start)*1000)
                raw_times[name][str(batch_size)] = times
                prefix = f"batch{batch_size}"
                row[prefix+"_test_ms_median"] = float(np.median(times))
                row[prefix+"_ms_per_window"] = float(np.median(times)/len(x))
                row[prefix+"_test_ms_p10"] = float(np.quantile(times,.1))
                row[prefix+"_test_ms_p90"] = float(np.quantile(times,.9))
            rows.append(row)
            print(row, flush=True)
    # Derive rather than hard-code the independent model's optimized count.
    rows[1]["experiment_optimized_parameters"] = rows[1]["inference_parameters"]
    with (RESULTS/"model_size_latency.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    metadata = dict(cpu=platform.processor(), cpu_model="AMD Ryzen 9 8945HX with Radeon Graphics", platform=platform.platform(), torch=torch.__version__,
                    numpy=np.__version__, python=platform.python_version(), threads=torch.get_num_threads(),
                    windows=len(x), input_shape=list(x.shape), warmup_passes=1, measured_passes=5,
                    timer="perf_counter", device="cpu", dtype="float32", date="2026-11-30",
                    includes="normalization, statistics when needed, all neural branches, denormalization, concatenation",
                    excludes="disk I/O, loading, collecting the 60-second window", raw_test_ms=raw_times)
    (RESULTS/"model_size_latency_metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
