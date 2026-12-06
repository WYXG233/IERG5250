# Sensor fault experiments

These adapters expect the original `trustfusion_gnn/collected_data/` archives beside this folder, in the TrustFusion-GNN checkout at commit `449b83105f4f2127f73c8ad656c30d226bd25ffd`. The report and results are in English to match the course presentation. The two comparison models produce sensor alarms. TrustFusion-GNN also produces environmental estimates.

## Reproduction

Use Python 3.13.5 on CPU. From this directory, run the following in a Python environment with the dependencies in `requirements.txt`. On the course computer, the verified upstream source trees already exist at `../../baseline_sources/PaAno` and `../../baseline_sources/CATCH` relative to this directory. Pass those paths directly to the respective adapters. For a fresh checkout, use the commands below.

```sh
python -m pip install -r requirements.txt
git clone https://github.com/jinnnju/PaAno.git ../PaAno
git -C ../PaAno checkout d4c67116190efa4592dc6a8a157ced0def68b6af
git clone https://github.com/decisionintelligence/CATCH.git ../CATCH
git -C ../CATCH checkout 3647c69be5eb56649b072596cf89098e689e20c3
mkdir -p results
python gnn.py
python paano_detector.py ../PaAno
python catch_detector.py ../CATCH
python evaluate.py
```

The adapters import the authors' upstream models without editing them. The data loader preserves each 60-step example. Both normal-pattern detectors fit only the 383 fully healthy training windows and standardize by their training means and standard deviations. The GNN uses the repository's supervised losses and training/validation loaders. Training seeds, sensor order and hyperparameters are in the corresponding scripts.

PaAno trains seven independent 1D encoders with patch length 32, stride 1, train-set standardization, 200 updates and batch size 64. The earlier-patch pretext offset is 12 because a 60-step window contains 29 complete patches. Anchors are restricted to starts 12 through 26 so the upstream trainer's auxiliary and adjacent positive samples remain inside the same window. The normal memory uses the author's 10% coreset and three-neighbor cosine score. Overlapping patch scores are averaged at each time step. The maximum point score becomes the sensor-window score.

CATCH uses the authors' frequency-patched model, channel masks and temporal/frequency reconstruction score. The adapter sets the sequence length to 60, patch width/stride to 12/6, model width to 32, and batch size to 24. The main and mask optimizers take one step per batch with one-cycle schedules. Clean validation reconstruction MSE selects the checkpoint. The adapter keeps the channel dimension and takes the maximum over time.

The shared evaluator uses each sensor's healthy validation examples to obtain a median and interquartile range, and calibrates scores by subtracting that median and dividing by the range. It chooses one threshold per model by highest pooled validation F1 and freezes it for test. AP is average precision. The AP interval uses 1,000 bootstraps over whole windows. The paired-fault Top-2 metric is exact recovery among the 250 faulty test windows. Per-fault recall uses this same frozen alarm threshold. `results/audit.json` also reports raw-score AP and ROC-AUC.

## Files

- `results/detection.csv` contains test metrics, alarm counts and thresholds.
- `results/fault_recall.csv` contains per-fault numerators, denominators and recall.
- `results/test_predictions.csv` retains every model's raw score, calibrated score, decision and true label per window and probe.
- `results/*_val.npz` and `results/*_test.npz` allow re-evaluation without training. GNN files include fused output in physical units.
- `results/audit.json` records score calibration, raw-score metrics, fusion errors and split hashes. Checkpoints and training logs are stored alongside the results in the original experiment directory.

## Follow-up experiment

From this directory, run `python followup_models.py` and then `python followup_evaluate.py` after the initial experiment. The follow-up reads the original GNN checkpoint and fixed validation/test outputs. It fits per-probe Isolation Forests and a multichannel USAD adaptation on the 383 normal training windows. USAD uses independent within-window, stride-one, 12-step patches, clean-training min–max normalization, 12 latent units, alternating Adam updates, and the healthy-validation reconstruction checkpoint with minimum error. It averages direct and cascaded squared error with equal weights and retains each channel before taking the maximum patch score. Isolation Forest uses seven window statistics per probe and 200 trees. See Liu et al. (ICDM 2008) and Audibert et al. (KDD 2020) in the report.

The enhanced alarm combines the frozen GNN's original alarm log-odds with five window summaries in a shared, standardized logistic regression trained only on the training split (L2 penalty, C=1). The ablation fits the same model to the five features alone. Thresholds and probe-specific calibration use validation only. The earlier test breakdown motivated the design, so this follow-up is exploratory on the same split. All previous baselines are retained in `results/followup/comparison.csv`. Bootstrap intervals resample complete windows with the operating points held fixed.

To score raw windows with the saved enhanced model, run:

```sh
python infer_updated.py ../trustfusion_gnn/collected_data/test.npz updated_predictions.npz
```

An input NPZ needs only X with shape (windows, 7, 60, 1), in the original probe order. The output holds calibrated scores, alarm decisions and the four-channel fusion sequences. Reference GNN graph construction averages similarity across an inference minibatch. The script uses ordered batches of 64, matching evaluation. Saved validation calibration and thresholds are in `results/followup/calibration.json`. The comparison, per-fault counts, paired intervals, model parameters and scores are all under `results/followup/`.
