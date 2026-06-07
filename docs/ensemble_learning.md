# Ensemble Learning Workflow

We implemented an ensemble learning workflow for the public CAN dataset X-CANIDS. The dataset contains four normal-operation sets (`dump1` to `dump4`), which are used for training, and multiple anomalous sets starting from `dump6`, such as `test_dump6-fuzz-10.csv`, which are used for evaluation.

The ensemble learning strategy trains separate models on different normal subsets and aggregates their predictions through voting. In this workflow, if at least one model predicts a timestamp as anomalous, the final ensemble prediction is also anomalous.

Our experiments have shown that this approach is more effective than training a single model on one concatenated training set. This is because each model can specialize in a specific type of normal behavior. It also preserves subset-specific temporal and cross-sensor patterns that might be blurred in a single concatenated training set, leading to more robust anomaly detection decisions.

Below, we describe how to locate the preprocessed data and how to run training and testing.

**Note:** To use this ensemble workflow with another CAN dataset, adjust the dataset-specific assumptions in `xcanids_ensemble.py`, especially the dataset validation, default preprocessing paths, expected train/test filename patterns, and the expected number of normal training sets/models.

## Ensemble Files

```text
graph_based_anomaly_detection/
├── xcanids_ensemble.py
└── docs/
    └── ensemble_learning.md

preprocessed_data/
└── xcanids/
    ├── list.txt
    ├── manifest.json
    ├── shared_scaler.pkl
    │
    ├── train_dump1.csv
    ├── train_dump2.csv
    ├── train_dump3.csv
    ├── train_dump4.csv
    │
    ├── test_dump6-fuzz-10.csv
    ├── test_dump6-...
    ├── ...

trained_models_ensemble/
└── <model_type>/
    └── xcanids/
        └── <run_id>/
            ├── manifest.json
            ├── model_1_dump1.pt
            ├── model_2_dump2.pt
            ├── model_3_dump3.pt
            └── model_4_dump4.pt

results/
└── ensemble/
    └── <model_type>/
        └── <test_dataset_name>/
            └── <run_id>/
                ├── predictions.csv
                └── evaluation.json
```

## Train Command

This command trains four models, one for each normal-operation set:

```bash
python3 xcanids_ensemble.py train \
  -model_type GDN_CONV \
  -device cuda \
  --preprocessed-dir ../preprocessed_data/xcanids \
  --feature-list-path ../preprocessed_data/xcanids/list.txt \
  --train-files train_dump1.csv train_dump2.csv train_dump3.csv train_dump4.csv \
  --reference-test-file test_dump6-fabr-2B0h.csv
```

After training, the command prints the `bundle_dir`. This folder contains the four model checkpoints and `manifest.json`.

## Test Command

Use the `bundle_dir` from training and choose one processed test file:

```bash
python3 xcanids_ensemble.py predict \
  --bundle-dir ../trained_models_ensemble/GDN_CONV/xcanids/<run_id> \
  --test-file test_dump6-fabr-2B0h.csv
```

The prediction output is saved in:

```text
results/ensemble/<model_type>/<test_dataset_name>/<run_id>/predictions.csv
results/ensemble/<model_type>/<test_dataset_name>/<run_id>/evaluation.json
```

In `predictions.csv`, the final ensemble decision is stored in:

```text
ensemble_prediction
```

In `evaluation.json`, you can see the evaluation metrics for each model and for the aggregated ensemble prediction.