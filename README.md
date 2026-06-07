
## Installation

```
pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 torchaudio==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric
```

---

## Project Structure

```
├── data/
│   └── <dataset>/
├── preprocessed_data/
│   └── <dataset>/
│       ├── train.csv
│       ├── test.csv
│       └── list.txt
│
├── graph_based_anomaly_detection/
│   ├── Models/
│   │   ├── GDN.py
│   │   ├── GDN_LSTM.py
│   │   ├── GDN_CONV.py
│   │
│   └── main.py
│
├── trained_models/
│   └── <model_type>/
│       └── <dataset>/
│           └── best_YYYY-MM-DD_HH-MM-SS.pt
├── results/
│   ├── <model_type>/
│   │   └── <dataset>/
│   │       └── result_YYYY-MM-DD_HH-MM-SS.json
├── logs/
│   └── <model_type>/
│       └── <dataset>/
│           └── training.log
```

---

## Preprocessing

To preprocess any dataset:

```
python graph_based_anomaly_detection/preprocessing.py <dataset>
```

This generates in `preprocessed_data/<dataset>/`:

- `train.csv`
- `test.csv`
- `list.txt`

### Contents of `train.csv` and `test.csv` (short)

Both contain:
- **timestamp** (incremental integer)
- **signal columns**
- **attack** (0 = normal, 1 = anomaly)

`list.txt` contains the ordered list of signal names.

---

## Training and Evaluation

### Train a model:

```
python graph_based_anomaly_detection/main.py -dataset <dataset> -model_type <model_type>
python graph_based_anomaly_detection/main.py -dataset CAN -model_type GDN
```

### Evaluate a pretrained model:

```
python CAN_GDN_anomaly_detection/main.py -dataset <dataset> -device <cpu|cuda> -load_model_path trained_models/<model_type>/<dataset>/best_YYYY-MM-DD_HH-MM-SS.pt

python CAN_GDN_anomaly_detection/main.py -dataset CAN -device cuda     -load_model_path trained_models/GDN/CAN/best_2025-09-02_15-30-01.pt
```

---

## Output Files

- **Logs** → `logs/<model_type>/<dataset>/`
- **Trained Models** → `trained_models/<model_type>/<dataset>/`
- **Results** → `results/<model_type>/<dataset>/`





python xcanids_ensemble.py predict \ 
  --bundle-dir ../trained_models_ensemble/GDN_LSTM/xcanids/2026-04-14_17-39-08 \                 
  --test-file dump6-fabr-2B0h.csv \
  -device mps                               
  