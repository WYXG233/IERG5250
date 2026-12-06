# GNN-Enabled Trustworthy Sensor Fusion for Smart Agriculture

> **IERG5250 Course Project** · The Chinese University of Hong Kong (2026)  
> Chang Chen · Yihang Su · Juntao Hu · Yurun Yang

Low-cost agricultural sensors are practical for continuous greenhouse monitoring, but individual probes routinely drift, spike, or freeze at plausible values. When that happens, simply averaging redundant probes passes half the error straight into the environmental estimate, and for channels with only a single sensor, averaging cannot help at all.

This repository contains the gateway software, graph neural network (GNN) codebase, dataset, and experiment scripts behind our IERG5250 final report. Building on an earlier cloud-hosted TrustFusion-GNN prototype, the updated design moves inference onto a local Raspberry Pi gateway and splits the problem into two coordinated paths that share five per-probe window statistics:

1. **Environmental fusion** combines a fine-tuned TrustFusion-GNN backbone with a fixed temporal CNN and a lightweight reliability head to estimate four physical quantities (air temperature, relative humidity, soil moisture, and light) from seven sensor streams.
2. **Probe fault alarms** run a compact, independent logistic classifier over the same five statistics to flag individual streams that need inspection, even when both probes in a redundant pair fail at the same time.

## System Overview

```
[ESP32 Sensor Nodes]  ──MQTT (1 Hz)──▶  [Raspberry Pi Gateway]  ──optional upload──▶  [Server / Offline Training]
  3 boards, 7 streams                    • JSON decode & SQLite                        • Model training & tuning
                                         • 60 s window assembly                        • Archival & monitoring
                                         • Local fusion + alarm  ◀── trained weights ──
```

Running inference locally on the Raspberry Pi keeps environmental estimates and fault alarms available even when the link to a remote server is intermittent. Offline training, ablation benchmarks, and data archival stay on a workstation or server.

### Sensing Layout and Channel Ordering

Three ESP32 boards publish JSON readings over MQTT at 1 Hz, producing seven measurement streams mapped to four environmental targets:

| Index | Stream ID | Physical Quantity | Sensor Model | Board | Target Group |
|---:|---|---|---|---|---|
| 0 | `temp_1` | Air Temperature (°C) | DHT22 | ESP32 #1 | Temperature `(0, 2)` |
| 1 | `humidity_1` | Relative Humidity (%RH) | DHT22 | ESP32 #1 | Humidity `(1, 3)` |
| 2 | `temp_2` | Air Temperature (°C) | DHT22 | ESP32 #2 | Temperature `(0, 2)` |
| 3 | `humidity_2` | Relative Humidity (%RH) | DHT22 | ESP32 #2 | Humidity `(1, 3)` |
| 4 | `soil_1` | Soil Moisture (%) | Capacitive v1.2 | ESP32 #3 | Soil Moisture `(4, 5)` |
| 5 | `soil_2` | Soil Moisture (%) | Capacitive v1.2 | ESP32 #3 | Soil Moisture `(4, 5)` |
| 6 | `light` | Illuminance (lux) | BH1750 | ESP32 #3 | Light `(6,)` |

The interleaved input order (`temp_1`, `humidity_1`, `temp_2`, `humidity_2`, `soil_1`, `soil_2`, `light`) is shared across the data loader, feature extractor, graph builder, and fusion head. Model outputs use the fixed order `[temperature, relative humidity, soil moisture, light]` across all 60 seconds of the window, paired with 7 binary probe-alarm decisions in input stream order.

### Model Design

Every synchronized `7 × 60` window feeds three components:

- **Five per-probe window statistics.** Let `s_i` be the median absolute one-step change of stream `i` estimated strictly from the 383 fully healthy training windows (floored at `1e-8`). The extractor computes five summaries per stream, divides the four amplitude features by `s_i`, and applies `log(1 + z)` to all five:
  1. Longest flat run with `|Δx| <= 0.02 * s_i` (directly captures stuck-at freezes)
  2. Maximum absolute one-step change
  3. Mean absolute one-step change
  4. Range of valid 8-point moving means
  5. Absolute difference between the last and first 8-point moving means
- **Fusion head (fine-tuned GNN + fixed temporal CNN).** The TrustFusion-GNN backbone (hidden width 32, 1 temporal layer, 1 graph attention layer with 2 heads) produces contextual candidates `g_{i,t}` and per-stream trust scores `τ_i`, while a frozen two-layer temporal CNN supplies local temporal candidates `c_{i,t}`. Two shared 16-unit GELU MLP branches map the five window statistics to a per-probe candidate blending gate `a_{i,k} ∈ [0, 1]` and a trust-weight adjustment `d_{i,k}` within each redundant group. For the singleton light probe, weight adjustment is bypassed, while the candidate gate still blends cross-stream GNN context with the temporal CNN candidate.
- **Independent probe alarm.** A shared standardized L2-regularized logistic regression classifier maps each stream's five statistics to a fault score. Scores are centered and scaled using per-probe medians and IQRs from healthy validation windows, then thresholded with a single pooled validation-selected cutoff. Decoupling the alarm head from fusion lets it flag both probes in a pair, or flag the sole light sensor, without relying on relative group weights. (Adding the frozen GNN's alarm log-odds did not improve F1 over the five statistics alone.)

## Repository Structure

```
.
├── course_experiments/               # IERG5250 experiments, baselines, ablations & benchmarks
│   ├── gnn.py                        # Train Original TrustFusion-GNN and export val/test outputs
│   ├── paano_detector.py             # PaAno normal-patch alarm baseline adapter
│   ├── catch_detector.py             # CATCH frequency-patch alarm baseline adapter
│   ├── evaluate.py                   # Shared alarm calibration and evaluation (audit.json, CSVs)
│   ├── followup_models.py            # Isolation Forest, USAD, and 5-statistic / GNN+stats alarms
│   ├── followup_evaluate.py          # Unified alarm comparison with paired bootstrap intervals
│   ├── infer_updated.py              # Batch inference script for raw .npz windows
│   ├── fusion_features.py            # Standalone temporal CNN + reliability-weighted fusion
│   ├── recent_fusion_baselines.py    # Task-adapted SOFTS STAR and iTransformer fusion baselines
│   ├── softs_star.py                 # Pinned upstream SOFTS STAR modules
│   ├── compare_fusion_models.py      # Physical-unit fusion scoring & paired window bootstraps
│   ├── gnn_reliability_fusion.py     # Frozen GNN ablations (weights-only & full fusion head)
│   ├── trainable_gnn_fusion.py       # Joint fine-tuning of TrustFusion-GNN + fusion head
│   ├── benchmark_models.py           # Reproducible CPU parameter, checkpoint & latency benchmark
│   ├── validation_mae_30_epochs.py   # 30-epoch per-channel validation MAE logging
│   ├── validation_mse_30_epochs.py   # 30-epoch normalized validation MSE logging
│   ├── plot_validation_mae_30_epochs.py  # TikZ figure generator for validation MAE curves
│   ├── plot_validation_mse_30_epochs.py  # TikZ figure generator for validation MSE curves
│   ├── common.py                     # Window-preserving data helpers
│   ├── requirements.txt              # Pinned experiment environment dependencies
│   └── README.md                     # Detailed notes on alarm adapters and outputs
│
├── trustfusion_gnn/                  # Core three-stage TrustFusion-GNN library & dataset
│   ├── models/                       # Stage 1 (feature/trust), Stage 2 (graph), Stage 3 (fusion)
│   ├── collected_data/               # train/val/test .npz archives, fault logs & analysis plots
│   ├── config.py                     # Sensor metadata, physical ranges & model hyperparameters
│   ├── dataset_loader.py             # PyTorch dataset & dataloader wrappers
│   ├── graph_builder.py              # Sensor graph construction utilities
│   ├── normalization.py              # Physical-range min-max scaling and denormalization
│   ├── losses.py                     # Multi-task training loss (fusion, trust, anomaly, calibration)
│   ├── trainer.py                    # Training loop with early stopping
│   ├── inference.py                  # Window inference helper
│   ├── train.py                      # Standalone TrustFusion-GNN training entry point
│   ├── main.py                       # Architecture and graph topology quick demo
│   ├── requirements.txt
│   └── README.md
│
├── iot_gateway(pi)/                  # Raspberry Pi edge gateway implementation
│   ├── main.py                       # Gateway entry point
│   ├── config/config.yaml            # MQTT broker, stream mapping & upload configuration
│   ├── src/
│   │   ├── mqtt_handler.py           # MQTT subscription and JSON decoding
│   │   ├── data_processor.py         # Bounds checks, stream alignment & quality tracking
│   │   ├── anomaly_detector.py       # Lightweight streaming checks
│   │   ├── local_storage.py          # SQLite persistence
│   │   └── cloud_uploader.py         # Optional background HTTP batch upload
│   ├── test.sh                       # Sample MQTT publish test script
│   ├── requirements.txt
│   └── README.md
│
├── pipeline.md                       # Original end-to-end deployment notes
└── LICENSE                           # MIT License
```

## Dataset

The sensor dataset lives in `trustfusion_gnn/collected_data/` as compressed NumPy archives (`train.npz`, `val.npz`, `test.npz`), alongside JSON fault metadata and summary plots in `collected_data/analysis/`.

| Split | Total Windows | Fully Healthy | Fault-Affected | File |
|---|---:|---:|---:|---|
| Training | 2,000 | 383 | 1,617 | `train.npz` |
| Validation | 300 | 65 | 235 | `val.npz` |
| Test | 300 | 50 | 250 | `test.npz` |

Each archive stores `X` with shape `(N, 7, 60, 1)`, `fusion_target` with shape `(N, 60, 4)`, `fault_mask` with shape `(N, 7, 60)`, `credibility_target` with shape `(N, 7)`, and `sensor_ids`.

Six fault types are injected in the benchmark: **constant bias**, **gradual drift**, **noise**, **spikes**, **random outliers**, and **stuck-at plateaus**. In the 300-window test split, 250 windows have exactly two faulty streams and 50 are completely healthy. That gives 500 positive probe-window labels out of 2,100 decisions, 10,893 faulty readings out of 126,000 (8.65%), and 8,376 fault-affected time points out of 18,000.

## Key Results

All metrics below are reported on the held-out 300-window test split, matching the final report.

### 1. Environmental Fusion

Macro MAPE is the unweighted average across the four targets, reported both on the 8,376 fault-affected time points and across all 18,000 time points. Per-channel MAEs are on the fault-affected subset (relative humidity and soil moisture in percentage points, `pp`).

| Method | Fault MAPE | All MAPE | Temp (°C) | RH (pp) | Soil (pp) | Light (lux) |
|---|---:|---:|---:|---:|---:|---:|
| Twin-probe mean | 4.560% | 2.122% | 1.841 | 1.686 | 1.680 | 807.1 |
| Original GNN | 5.259% | 4.933% | 1.587 | 3.258 | 1.474 | 1060.6 |
| SOFTS STAR | 3.501% | 3.410% | 1.005 | 1.479 | 1.512 | **661.8** |
| iTransformer | 3.585% | 3.473% | 1.037 | 1.544 | 1.496 | 707.1 |
| Standalone reliability fusion | 2.803% | 2.869% | 0.557 | 1.077 | 1.131 | 855.8 |
| Frozen GNN, weights only | 5.210% | 4.907% | 1.539 | 3.254 | 1.483 | 1060.6 |
| Frozen GNN, full fusion head | 3.049% | 2.935% | 0.700 | 1.117 | 1.264 | 909.1 |
| **Fine-tuned GNN, full fusion head** | **2.357%** | **2.042%** | **0.527** | **0.765** | **0.956** | 726.8 |

A few takeaways from the ablations:
- Reweighting the frozen Original GNN alone barely moves fault-affected MAPE (`5.259%` → `5.210%`); blending in the temporal CNN candidates accounts for most of the jump before fine-tuning (`3.049%`).
- Jointly fine-tuning the GNN backbone and fusion head cuts fault-affected MAPE by `0.446 pp` over standalone reliability fusion (95% paired bootstrap CI `[-0.537, -0.360] pp`) and by `0.692 pp` over the frozen combined head (`[-0.776, -0.608] pp`), while also edging out twin-probe averaging across all 18,000 points (`2.042%` vs. `2.122%`).
- Because light has only one physical probe, cross-stream context helps the fine-tuned model beat standalone reliability fusion (`726.8` vs. `855.8 lux`), though SOFTS STAR still achieves the lowest fault-affected light MAE (`661.8 lux`).

### 2. Probe Fault Alarms

Evaluated over all 2,100 test probe windows using validation-calibrated scores and a single pooled threshold selected on validation F1. "Exact Pairs" counts how many of the 250 dual-fault windows rank both true faulty streams in the top two.

| Method | F1 | AP | Exact Pairs (/250) | Stuck-at Recall (/94) |
|---|---:|---:|---:|---:|
| Original GNN | 0.707 | 0.755 | 105 | 7 / 94 |
| PaAno | 0.837 | 0.891 | 179 | 45 / 94 |
| CATCH | 0.814 | 0.852 | 149 | 18 / 94 |
| Isolation Forest | 0.809 | 0.890 | 184 | 48 / 94 |
| USAD | 0.487 | 0.561 | 62 | 24 / 94 |
| GNN + statistics | 0.878 | 0.914 | 187 | 90 / 94 |
| **Five statistics only** | **0.885** | **0.915** | **190** | **94 / 94** |

The five-statistic classifier catches 406 of 500 faulty probe windows with only 11 false alarms across 1,600 healthy probe windows. Per-family recall is `100.0%` on random outliers (`95/95`) and stuck-at plateaus (`94/94`), `90.2%` on noise (`74/82`), `81.9%` on spikes (`59/72`), `69.5%` on bias (`57/82`), and `36.0%` on gradual drift (`27/75`). Detecting slow drift within a single 60-second window remains the main open challenge.

### 3. Model Size and CPU Inference Cost

Measured in `course_experiments/benchmark_models.py` on an AMD Ryzen 9 8945HX CPU (PyTorch 2.11, 3 CPU threads), taking the median over 5 full passes across all 300 test windows after 1 warm-up pass (including normalization, window statistics, forward pass, and denormalization).

| Method | Inference Params | Weights (KiB) | Checkpoints (KiB) | Batch 1 (ms/win) | Batch 64 (ms/win) |
|---|---:|---:|---:|---:|---:|
| Twin-probe mean | 0 | 0 | 0 | 0.018 | 0.001 |
| Original GNN | 35,400 | 138.28 | 162.17 | 63.371 | 3.582 |
| SOFTS STAR | 78,768 | 307.69 | 321.21 | 1.562 | 0.058 |
| iTransformer | 78,800 | 307.81 | 318.90 | 0.879 | 0.050 |
| Standalone reliability fusion | 1,061 | 4.14 | 8.91 | 1.989 | 0.093 |
| Frozen GNN, weights only | 35,564 | 138.92 | 165.92 | 66.223 | 3.877 |
| Frozen GNN, full fusion head | 36,625 | 143.07 | 176.72 | 64.742 | 3.527 |
| **Fine-tuned GNN, full fusion head** | **36,625** | **143.07** | **181.29** | **63.482** | **3.020** |

The fine-tuned model uses less than half the parameters of SOFTS STAR or iTransformer (46.5%), though sequential graph execution is slower on CPU. The standalone five-statistic alarm classifier takes only `1,690` bytes on disk. Note that these timings are from the benchmark laptop CPU rather than directly profiled on the Raspberry Pi; our hardware prototype validates the local sensing and gateway path qualitatively.

## Reproducing the Experiments

All experiment scripts live under `course_experiments/` and read the dataset directly from `../trustfusion_gnn/collected_data/`. The scripts were run on CPU with Python 3.13.

### 1. Install Dependencies

```bash
cd course_experiments
python -m pip install -r requirements.txt
mkdir -p results
```

### 2. Base GNN and Probe Alarm Benchmarks

Clone the two external normal-pattern baselines at the pinned commits used in the report, then run the initial and follow-up alarm evaluations:

```bash
git clone https://github.com/jinnnju/PaAno.git ../PaAno
git -C ../PaAno checkout d4c67116190efa4592dc6a8a157ced0def68b6af

git clone https://github.com/decisionintelligence/CATCH.git ../CATCH
git -C ../CATCH checkout 3647c69be5eb56649b072596cf89098e689e20c3

# Train Original GNN and run PaAno + CATCH adapters
python gnn.py
python paano_detector.py ../PaAno
python catch_detector.py ../CATCH
python evaluate.py

# Fit Isolation Forest, USAD, and the 5-statistic / GNN+stats alarm heads
python followup_models.py
python followup_evaluate.py
```

Outputs are written to `course_experiments/results/` and `course_experiments/results/followup/` (including `audit.json`, `comparison.csv`, per-fault recall tables, and calibration parameters).

To score a new `.npz` archive (requiring only `X` with shape `(N, 7, 60, 1)` in the reference stream order) using the saved alarm head and calibration:

```bash
python infer_updated.py ../trustfusion_gnn/collected_data/test.npz updated_predictions.npz
```

### 3. Fusion Models, Ablations, and CPU Benchmark

Run the fusion scripts in order (the frozen and fine-tuned GNN scripts reuse `results/gnn.pt`, `results/audit.json`, and the standalone temporal CNN checkpoint):

```bash
# Standalone temporal CNN + reliability weighting
python fusion_features.py

# Task-adapted SOFTS STAR and iTransformer baselines
python recent_fusion_baselines.py
python compare_fusion_models.py

# Frozen GNN ablations (weights-only and full fusion head)
python gnn_reliability_fusion.py

# Joint fine-tuning of TrustFusion-GNN + fusion head (warm-started from frozen head)
python trainable_gnn_fusion.py

# Parameter count, checkpoint size, and Batch-1 / Batch-64 CPU latency benchmark
python benchmark_models.py
```

### 4. 30-Epoch Validation Curves (Optional)

To regenerate the 30-epoch validation MAE / MSE trajectories plotted in the report without overwriting the main checkpoints:

```bash
python validation_mae_30_epochs.py original
python validation_mae_30_epochs.py fine
python validation_mae_30_epochs.py others
python validation_mae_30_epochs.py combine
```

(`validation_mse_30_epochs.py` supports `original`, `others`, and `combine`, and `plot_validation_*_30_epochs.py` exports the corresponding TikZ figures.)

## Running the Gateway and Core GNN Package

### Raspberry Pi Gateway

```bash
cd "iot_gateway(pi)"
pip3 install -r requirements.txt
mkdir -p config logs data
python3 main.py
```

Update `iot_gateway(pi)/config/config.yaml` with your local MQTT broker settings and optional remote API endpoint before starting. See [iot_gateway(pi)/README.md](iot_gateway(pi)/README.md) for `systemd` service setup and payload testing via `test.sh`.

### Standalone TrustFusion-GNN Package

To train the base three-stage GNN directly or inspect its parameter breakdown and sensor graph topology:

```bash
cd trustfusion_gnn
pip install -r requirements.txt

# Train from collected_data/
python train.py --data-dir collected_data --epochs 50 --patience 10 --batch-size 64

# Print model summary and sensor graph topology
python main.py
```

## Hardware Prototype

- **Sensor nodes:** 3 × ESP32 DevKit
- **Sensors:** 2 × DHT22 (air temperature & relative humidity), 2 × Capacitive Soil Moisture v1.2, 1 × BH1750 (light intensity)
- **Local gateway:** Raspberry Pi (local MQTT subscriber, SQLite buffer, and edge inference host)
- **Connectivity:** MQTT over local Wi-Fi

## Team & Contributions

- **Chang Chen:** Overall project design and coordination, credibility modeling, and edge deployment framework.
- **Yihang Su:** Data pipeline construction, spatio-temporal graph implementation, fault injection strategies, and data collection.
- **Juntao Hu:** GNN-enabled fusion algorithm, sensor fusion evaluation, and benchmarking.
- **Yurun Yang:** Five window statistics design, probe fault alarm evaluation, and benchmarking.

## License

This project is released under the [MIT License](LICENSE).
