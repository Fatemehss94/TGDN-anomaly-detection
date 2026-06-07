import argparse
import json
import logging
import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

from datasets.TimeDataset import TimeDataset
from evaluate import (
    get_full_err_scores,
    get_topk_feature_aggregate_scores,
    get_val_performance_data,
    get_window_labels,
)
from models.GDN import GDN
from models.GDN_CONV import GDN_CONV
from models.GDN_LSTM import GDN_LSTM
from models.Autoencoder import Autoencoder
from models.LSTMVAE import LSTMVAE
from models.MTAD_GAT import MTAD_GAT
from test import test
from train import train
from util.env import get_device, set_device
from util.logger import setup_logger
from util.preprocess import build_loc_net, construct_data


REPO_DIR = Path(__file__).resolve().parent
ARTIFACT_ROOT = REPO_DIR.parent
DEFAULT_PREPROCESSED_DIR = ARTIFACT_ROOT / "preprocessed_data" / "xcanids"
DEFAULT_FEATURE_LIST_PATH = DEFAULT_PREPROCESSED_DIR / "list.txt"
DEFAULT_TRAIN_GLOB = "train_*.csv"
DEFAULT_TEST_GLOB = "test_*.csv"
EXPECTED_MODEL_COUNT = 4


def to_builtin(obj):
    if isinstance(obj, dict):
        return {key: to_builtin(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [to_builtin(value) for value in obj]
    if isinstance(obj, tuple):
        return [to_builtin(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def build_run_id():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)


def ensure_xcanids_dataset(dataset_name):
    dataset_name = str(dataset_name).strip().lower()
    if not dataset_name.startswith("xcanids"):
        raise ValueError(f"Ensemble workflow currently supports only xcanids, got: {dataset_name}")
    return "xcanids"


def normalize_csv_name(file_name):
    file_name = str(file_name).strip()
    return file_name if file_name.endswith(".csv") else f"{file_name}.csv"


def read_feature_list(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def read_processed_csv(path):
    df = pd.read_csv(path)
    unnamed_cols = [column for column in df.columns if str(column).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    if "label" in df.columns and "attack" not in df.columns:
        df = df.rename(columns={"label": "attack"})

    if "timestamp" not in df.columns:
        df.insert(0, "timestamp", np.arange(len(df), dtype=np.int64))

    if "attack" not in df.columns:
        raise ValueError(f"Processed CSV is missing the 'attack' column: {path}")

    return df.reset_index(drop=True)


def discover_files(preprocessed_dir, pattern):
    return sorted(path.name for path in Path(preprocessed_dir).glob(pattern) if path.is_file())


def resolve_relative_or_absolute_file(base_dir, file_name, expected_prefix=None):
    file_name = normalize_csv_name(file_name)
    direct_path = Path(file_name)
    if direct_path.is_file():
        return direct_path.resolve()

    candidate = Path(base_dir) / file_name
    if candidate.is_file():
        return candidate.resolve()

    if expected_prefix and not file_name.startswith(expected_prefix):
        prefixed = Path(base_dir) / f"{expected_prefix}{file_name}"
        if prefixed.is_file():
            return prefixed.resolve()

    raise FileNotFoundError(f"Could not find file '{file_name}' in {base_dir}")


def derive_train_label(train_csv_path):
    stem = Path(train_csv_path).stem
    return stem[len("train_"):] if stem.startswith("train_") else stem


def derive_test_dataset_name(test_csv_path):
    stem = Path(test_csv_path).stem
    return stem[len("test_"):] if stem.startswith("test_") else stem


def make_fc_graph_structure(feature_map):
    return {feature: [other for other in feature_map if other != feature] for feature in feature_map}


def build_edge_index(feature_map):
    fc_struc = make_fc_graph_structure(feature_map)
    edge_index = build_loc_net(fc_struc, list(feature_map), feature_map=list(feature_map))
    return torch.tensor(edge_index, dtype=torch.long)


def rolling_mean(values, window):
    values = np.asarray(values, dtype=np.float64)
    window = int(window)
    if window <= 0:
        raise ValueError(f"Window size must be positive, got {window}.")
    if window > values.shape[0]:
        raise ValueError(f"Window size {window} exceeds sequence length {values.shape[0]}.")

    csum = np.cumsum(np.insert(values, 0, 0.0))
    return (csum[window:] - csum[:-window]) / window


def binary_windows_from_timestamp_preds(preds, eval_win):
    preds = np.asarray(preds, dtype=int)
    eval_win = int(eval_win)
    if eval_win <= 0:
        raise ValueError(f"eval_win must be positive, got {eval_win}.")
    if eval_win > preds.shape[0]:
        raise ValueError(f"eval_win ({eval_win}) exceeds number of predictions ({preds.shape[0]}).")

    csum = np.cumsum(np.insert(preds, 0, 0))
    return ((csum[eval_win:] - csum[:-eval_win]) > 0).astype(int)


def binary_metrics(labels, preds, scores=None):
    labels = np.asarray(labels, dtype=int)
    preds = np.asarray(preds, dtype=int)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "f1_score": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "positive_count": int(labels.sum()),
        "predicted_positive_count": int(preds.sum()),
    }

    if scores is not None and np.unique(labels).size > 1:
        metrics["auc"] = float(roc_auc_score(labels, np.asarray(scores, dtype=np.float64)))
    else:
        metrics["auc"] = None

    return metrics


def build_model(feature_map, edge_index_sets, train_config, env_config, device):
    model_type = str(env_config.get("model_type", "GDN")).upper()
    common_kwargs = {
        "dim": train_config["dim"],
        "input_dim": train_config["slide_win"],
        "out_layer_num": train_config["out_layer_num"],
        "out_layer_inter_dim": train_config["out_layer_inter_dim"],
        "topk": train_config["topk"],
    }

    if model_type == "GDN":
        model = GDN(edge_index_sets, len(feature_map), **common_kwargs)
    elif model_type == "GDN_LSTM":
        model = GDN_LSTM(edge_index_sets, len(feature_map), **common_kwargs)
    elif model_type == "GDN_CONV":
        model = GDN_CONV(
            edge_index_sets,
            len(feature_map),
            kernel_size=env_config.get("kernel_size", 3),
            conv_use_bn=env_config.get("conv_use_bn", True),
            **common_kwargs,
        )
    elif model_type == "AUTOENCODER":
        bottleneck_dim = max(1, int(train_config["dim"]) // 2)
        model = Autoencoder(
            node_num=len(feature_map),
            input_dim=train_config["slide_win"],
            enc_hidden_dim=train_config["dim"],
            bottleneck_dim=bottleneck_dim,
            dec_hidden_dim=train_config["dim"],
        )
    elif model_type == "LSTMVAE":
        latent_dim = max(1, int(train_config["dim"]) // 2)
        model = LSTMVAE(
            node_num=len(feature_map),
            input_dim=train_config["slide_win"],
            hidden_dim=train_config["dim"],
            latent_dim=latent_dim,
        )
    elif model_type == "MTAD_GAT":
        model = MTAD_GAT(
            edge_index_sets,
            len(feature_map),
            kernel_size=env_config.get("kernel_size", 3),
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    return model.to(device)


def time_based_split_raw(train_df, val_ratio):
    row_count = len(train_df)
    if row_count < 2:
        raise ValueError("Training CSV must contain at least 2 rows for a train/validation split.")

    cut = int(round(row_count * (1.0 - float(val_ratio))))
    cut = max(1, min(cut, row_count - 1))
    return train_df.iloc[:cut].copy(), train_df.iloc[cut:].copy(), cut


def build_dataloaders(train_df, test_df, feature_map, train_config):
    train_raw, val_raw, cut_index = time_based_split_raw(train_df, train_config["val_ratio"])
    if "attack" in train_raw.columns:
        train_raw = train_raw.drop(columns=["attack"])
    if "attack" in val_raw.columns:
        val_raw = val_raw.drop(columns=["attack"])

    edge_index = build_edge_index(feature_map)
    edge_index_sets = [edge_index]

    cfg = {
        "slide_win": train_config["slide_win"],
        "slide_stride": train_config["slide_stride"],
    }

    train_dataset_indata = construct_data(train_raw, feature_map, labels=0)
    val_dataset_indata = construct_data(val_raw, feature_map, labels=0)
    test_dataset_indata = construct_data(test_df, feature_map, labels=test_df.attack.tolist())

    train_dataset = TimeDataset(train_dataset_indata, edge_index, mode="train", config=cfg)
    val_dataset = TimeDataset(val_dataset_indata, edge_index, mode="train", config=cfg)
    test_dataset = TimeDataset(test_dataset_indata, edge_index, mode="test", config=cfg)

    dataloaders = {
        "train": DataLoader(train_dataset, batch_size=train_config["batch"], shuffle=True, num_workers=0),
        "val": DataLoader(val_dataset, batch_size=train_config["batch"], shuffle=False, num_workers=0),
        "test": DataLoader(test_dataset, batch_size=train_config["batch"], shuffle=False, num_workers=0),
    }

    split_info = {
        "train_rows": int(len(train_raw)),
        "val_rows": int(len(val_raw)),
        "val_cut_index": int(cut_index),
        "test_rows": int(len(test_df)),
    }
    return dataloaders, edge_index_sets, split_info


def get_prediction_timestamps(test_df, slide_win):
    timestamps = test_df["timestamp"].iloc[int(slide_win):].reset_index(drop=True)
    return timestamps.to_list()


def compute_reference_metrics(model, test_result, val_result, train_config, env_config):
    score_topk = int(env_config.get("score_topk", 5))
    thresh_pct = float(env_config.get("thresh_pct", 95.0))
    eval_win = int(train_config["eval_win"])

    np_test_result = np.asarray(test_result, dtype=np.float64)
    test_labels = np.asarray(np_test_result[2, :, 0], dtype=int)

    test_scores, normal_scores = get_full_err_scores(test_result, val_result)
    val_info = get_val_performance_data(
        test_scores,
        normal_scores,
        test_labels,
        score_topk=score_topk,
        thresh_pct=thresh_pct,
    )

    final_scores = np.asarray(val_info["final_scores"], dtype=np.float64)
    normal_final_scores = np.asarray(val_info["normal_final_scores"], dtype=np.float64)
    threshold = float(val_info["threshold"])
    pred_labels = (final_scores > threshold).astype(int)

    window_scores = rolling_mean(final_scores, eval_win)
    normal_window_scores = rolling_mean(normal_final_scores, eval_win)
    window_threshold = float(np.percentile(normal_window_scores, thresh_pct))
    window_labels = np.asarray(get_window_labels(test_labels, eval_win), dtype=int)
    window_preds = (window_scores > window_threshold).astype(int)

    return {
        "thresholds": {
            "timestamp": threshold,
            "window": window_threshold,
        },
        "timestamp_metrics": binary_metrics(test_labels, pred_labels, final_scores),
        "window_metrics": binary_metrics(window_labels, window_preds, window_scores),
        "pred_labels": pred_labels,
        "labels": test_labels,
        "final_scores": final_scores,
    }


def compute_prediction_outputs(model, test_result, threshold_info, train_config, env_config):
    score_topk = int(env_config.get("score_topk", 5))
    eval_win = int(train_config["eval_win"])

    np_test_result = np.asarray(test_result, dtype=np.float64)
    labels = np.asarray(np_test_result[2, :, 0], dtype=int)

    test_scores, _ = get_full_err_scores(test_result, test_result)
    final_scores, _ = get_topk_feature_aggregate_scores(test_scores, topk=score_topk)

    threshold = float(threshold_info["timestamp"])
    pred_labels = (final_scores > threshold).astype(int)

    window_scores = rolling_mean(final_scores, eval_win)
    window_labels = np.asarray(get_window_labels(labels, eval_win), dtype=int)
    window_preds = (window_scores > float(threshold_info["window"])).astype(int)

    return {
        "labels": labels,
        "pred_labels": pred_labels,
        "final_scores": np.asarray(final_scores, dtype=np.float64),
        "timestamp_metrics": binary_metrics(labels, pred_labels, final_scores),
        "window_metrics": binary_metrics(window_labels, window_preds, window_scores),
    }


def build_usual_artifact_paths(model_type, train_label, run_id):
    model_dir = ARTIFACT_ROOT / "trained_models" / model_type / "xcanids" / train_label
    result_dir = ARTIFACT_ROOT / "results" / model_type / "xcanids" / train_label
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    return (
        model_dir / f"best_{run_id}.pt",
        result_dir / f"result_{run_id}.json",
    )


def build_bundle_dir(model_type, run_id, explicit_bundle_dir=""):
    if explicit_bundle_dir:
        bundle_dir = Path(explicit_bundle_dir)
    else:
        bundle_dir = ARTIFACT_ROOT / "trained_models_ensemble" / model_type / "xcanids" / run_id
    bundle_dir.mkdir(parents=True, exist_ok=True)
    return bundle_dir.resolve()


def build_ensemble_result_dir(model_type, test_dataset_name, run_id, explicit_results_root=""):
    base_dir = Path(explicit_results_root) if explicit_results_root else ARTIFACT_ROOT / "results" / "ensemble"
    result_dir = base_dir / model_type / test_dataset_name / run_id
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir.resolve()


def add_shared_model_args(parser):
    parser.add_argument("-epoch", type=int, default=50)
    parser.add_argument("-batch", type=int, default=64)
    parser.add_argument("-dim", type=int, default=64)
    parser.add_argument("-slide_win", type=int, default=40)
    parser.add_argument("-eval_win", type=int, default=5)
    parser.add_argument("-slide_stride", type=int, default=5)
    parser.add_argument("-dataset", type=str, default="xcanids")
    parser.add_argument("-device", type=str, default="cuda")
    parser.add_argument("-random_seed", type=int, default=42)
    parser.add_argument("-comment", type=str, default="")
    parser.add_argument("-out_layer_num", type=int, default=1)
    parser.add_argument("-out_layer_inter_dim", type=int, default=256)
    parser.add_argument("-decay", type=float, default=0.0)
    parser.add_argument("-val_ratio", type=float, default=0.2)
    parser.add_argument("-topk", type=int, default=10)
    parser.add_argument("-report", type=str, default="val")
    parser.add_argument("-model_type", type=str, default="GDN")
    parser.add_argument("-lr", type=float, default=0.001)
    parser.add_argument("-thresh_pct", type=float, default=95.0)
    parser.add_argument("-score_topk", type=int, default=5)
    parser.add_argument("-kernel_size", type=int, default=3)
    parser.add_argument("--conv-bn", dest="conv_use_bn", action="store_true")
    parser.add_argument("--no-conv-bn", dest="conv_use_bn", action="store_false")
    parser.set_defaults(conv_use_bn=True)


def build_train_config(args):
    return {
        "batch": args.batch,
        "epoch": args.epoch,
        "slide_win": args.slide_win,
        "eval_win": args.eval_win,
        "dim": args.dim,
        "slide_stride": args.slide_stride,
        "comment": args.comment,
        "seed": args.random_seed,
        "out_layer_num": args.out_layer_num,
        "out_layer_inter_dim": args.out_layer_inter_dim,
        "decay": args.decay,
        "val_ratio": args.val_ratio,
        "topk": args.topk,
        "lr": args.lr,
    }


def build_env_config(args):
    report = str(args.report)
    if report != "val":
        logging.warning(
            "Ensemble workflow overrides report='%s' to report='val' so thresholds remain deployment-safe.",
            report,
        )
        report = "val"

    dataset = ensure_xcanids_dataset(args.dataset)
    return {
        "dataset": dataset,
        "report": report,
        "device": args.device,
        "model_type": args.model_type,
        "thresh_pct": float(args.thresh_pct),
        "score_topk": int(args.score_topk),
        "kernel_size": args.kernel_size,
        "conv_use_bn": bool(args.conv_use_bn),
    }


def train_single_model(
    model_id,
    train_csv_path,
    reference_test_csv_path,
    feature_map,
    train_config,
    env_config,
    run_id,
    bundle_dir,
):
    train_label = derive_train_label(train_csv_path)
    model_type = str(env_config["model_type"])
    usual_model_path, usual_result_path = build_usual_artifact_paths(model_type, train_label, run_id)
    bundle_model_path = bundle_dir / f"{model_id}_{train_label}.pt"

    seed_everything(int(train_config["seed"]))
    log_dir = ARTIFACT_ROOT / "logs" / "GDN" / "xcanids_ensemble" / run_id
    setup_logger(log_dir=str(log_dir), name_prefix=f"{model_id}_{train_label}")
    logging.info("Training %s on %s", model_id, train_csv_path)
    logging.info("Reference test file for threshold evaluation: %s", reference_test_csv_path)

    train_df = read_processed_csv(train_csv_path)
    reference_test_df = read_processed_csv(reference_test_csv_path)

    dataloaders, edge_index_sets, split_info = build_dataloaders(train_df, reference_test_df, feature_map, train_config)
    set_device(env_config["device"])
    device = get_device()
    model = build_model(feature_map, edge_index_sets, train_config, env_config, device)

    train(
        model=model,
        save_path=str(usual_model_path),
        config=train_config,
        train_dataloader=dataloaders["train"],
        val_dataloader=dataloaders["val"],
        feature_map=feature_map,
        test_dataloader=dataloaders["test"],
        test_dataset=None,
        dataset_name="xcanids",
        train_dataset=None,
    )

    if not usual_model_path.exists():
        torch.save(model.state_dict(), usual_model_path)

    model.load_state_dict(torch.load(usual_model_path, map_location=device))
    model = model.to(device)

    _, reference_test_result = test(model, dataloaders["test"])
    _, val_result = test(model, dataloaders["val"])
    reference_eval = compute_reference_metrics(model, reference_test_result, val_result, train_config, env_config)

    shutil.copy2(usual_model_path, bundle_model_path)

    result_payload = {
        "mode": "xcanids_ensemble_train_reference_eval",
        "created_at_utc": utc_now_iso(),
        "model_id": model_id,
        "train_file": Path(train_csv_path).name,
        "reference_test_file": Path(reference_test_csv_path).name,
        "feature_count": len(feature_map),
        "thresholds": reference_eval["thresholds"],
        "timestamp_metrics": reference_eval["timestamp_metrics"],
        "window_metrics": reference_eval["window_metrics"],
        "split_info": split_info,
        "artifacts": {
            "usual_model_path": str(usual_model_path),
            "bundle_model_path": str(bundle_model_path),
            "usual_result_path": str(usual_result_path),
        },
        "config": {
            "train_config": to_builtin(train_config),
            "env_config": to_builtin(env_config),
        },
    }
    with open(usual_result_path, "w", encoding="utf-8") as handle:
        json.dump(to_builtin(result_payload), handle, indent=2, ensure_ascii=False)

    return {
        "model_id": model_id,
        "train_file": Path(train_csv_path).name,
        "train_label": train_label,
        "thresholds": reference_eval["thresholds"],
        "timestamp_metrics": reference_eval["timestamp_metrics"],
        "window_metrics": reference_eval["window_metrics"],
        "split_info": split_info,
        "artifacts": {
            "usual_model_path": str(usual_model_path),
            "usual_result_path": str(usual_result_path),
            "bundle_model_path": str(bundle_model_path),
        },
    }


def run_train_command(args):
    dataset = ensure_xcanids_dataset(args.dataset)
    run_id = args.run_id or build_run_id()
    preprocessed_dir = Path(args.preprocessed_dir or DEFAULT_PREPROCESSED_DIR).resolve()
    feature_list_path = Path(args.feature_list_path or DEFAULT_FEATURE_LIST_PATH).resolve()

    if not preprocessed_dir.exists():
        raise FileNotFoundError(f"Preprocessed directory does not exist: {preprocessed_dir}")
    if not feature_list_path.exists():
        raise FileNotFoundError(f"Feature list file does not exist: {feature_list_path}")

    train_files = args.train_files or discover_files(preprocessed_dir, DEFAULT_TRAIN_GLOB)
    if len(train_files) != EXPECTED_MODEL_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_MODEL_COUNT} train files for the ensemble, got {len(train_files)}: {train_files}"
        )

    reference_test_file = args.reference_test_file or next(
        iter(discover_files(preprocessed_dir, DEFAULT_TEST_GLOB)),
        None,
    )
    if reference_test_file is None:
        raise FileNotFoundError(f"No processed test files found in {preprocessed_dir}")

    train_csv_paths = [
        resolve_relative_or_absolute_file(preprocessed_dir, file_name, expected_prefix="train_")
        for file_name in train_files
    ]
    reference_test_csv_path = resolve_relative_or_absolute_file(
        preprocessed_dir,
        reference_test_file,
        expected_prefix="test_",
    )

    bundle_dir = build_bundle_dir(args.model_type, run_id, args.bundle_dir)
    setup_logger(
        log_dir=str(ARTIFACT_ROOT / "logs" / "GDN" / "xcanids_ensemble" / run_id),
        name_prefix="train_summary",
    )
    feature_map = read_feature_list(feature_list_path)
    train_config = build_train_config(args)
    env_config = build_env_config(args)

    bundle_manifest = {
        "mode": "xcanids_ensemble_bundle",
        "created_at_utc": utc_now_iso(),
        "run_id": run_id,
        "dataset": dataset,
        "preprocessed_dir": str(preprocessed_dir),
        "feature_list_path": str(feature_list_path),
        "feature_count": len(feature_map),
        "features": feature_map,
        "reference_test_file": Path(reference_test_csv_path).name,
        "config": {
            "train_config": to_builtin(train_config),
            "env_config": to_builtin(env_config),
        },
        "bundle_dir": str(bundle_dir),
        "models": [],
    }

    for index, train_csv_path in enumerate(train_csv_paths, start=1):
        model_meta = train_single_model(
            model_id=f"model_{index}",
            train_csv_path=train_csv_path,
            reference_test_csv_path=reference_test_csv_path,
            feature_map=feature_map,
            train_config=train_config,
            env_config=env_config,
            run_id=run_id,
            bundle_dir=bundle_dir,
        )
        bundle_manifest["models"].append(model_meta)

    manifest_path = bundle_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(to_builtin(bundle_manifest), handle, indent=2, ensure_ascii=False)

    logging.info("Saved ensemble bundle manifest to: %s", manifest_path)
    print(json.dumps({"bundle_dir": str(bundle_dir), "manifest_path": str(manifest_path)}, indent=2))


def instantiate_model_for_prediction(feature_map, train_config, env_config, device):
    edge_index_sets = [build_edge_index(feature_map)]
    return build_model(feature_map, edge_index_sets, train_config, env_config, device)


def build_test_dataloader_only(test_df, feature_map, train_config):
    edge_index = build_edge_index(feature_map)
    cfg = {
        "slide_win": train_config["slide_win"],
        "slide_stride": train_config["slide_stride"],
    }
    test_dataset_indata = construct_data(test_df, feature_map, labels=test_df.attack.tolist())
    test_dataset = TimeDataset(test_dataset_indata, edge_index, mode="test", config=cfg)
    return DataLoader(test_dataset, batch_size=train_config["batch"], shuffle=False, num_workers=0)


def evaluate_aggregation(labels, preds):
    labels = np.asarray(labels, dtype=int)
    preds = np.asarray(preds, dtype=int)
    return binary_metrics(labels, preds, scores=None)


def run_predict_command(args):
    bundle_dir = Path(args.bundle_dir).resolve()
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Could not find ensemble manifest: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    if len(manifest.get("models", [])) != EXPECTED_MODEL_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_MODEL_COUNT} models in the bundle, found {len(manifest.get('models', []))}."
        )

    preprocessed_dir = Path(manifest["preprocessed_dir"])
    feature_map = manifest["features"]
    shared_train_config = manifest["config"]["train_config"]
    shared_env_config = manifest["config"]["env_config"]

    if args.device:
        shared_env_config["device"] = args.device

    test_csv_path = resolve_relative_or_absolute_file(
        preprocessed_dir,
        args.test_file,
        expected_prefix="test_",
    )
    test_df = read_processed_csv(test_csv_path)
    timestamps = get_prediction_timestamps(test_df, shared_train_config["slide_win"])
    test_dataset_name = derive_test_dataset_name(test_csv_path)
    result_run_id = args.run_id or build_run_id()
    result_dir = build_ensemble_result_dir(
        shared_env_config["model_type"],
        test_dataset_name,
        result_run_id,
        explicit_results_root=args.results_root,
    )
    setup_logger(
        log_dir=str(ARTIFACT_ROOT / "logs" / "GDN" / "xcanids_ensemble" / result_run_id),
        name_prefix=f"predict_{test_dataset_name}",
    )

    set_device(shared_env_config["device"])
    device = get_device()
    dataloader = build_test_dataloader_only(test_df, feature_map, shared_train_config)
    eval_win = int(shared_train_config["eval_win"])

    prediction_columns = {"timestamp": timestamps}
    model_outputs = []
    model_window_outputs = []
    labels_reference = None
    per_model_evals = []

    for model_meta in manifest["models"]:
        model = instantiate_model_for_prediction(feature_map, shared_train_config, shared_env_config, device)
        bundle_model_path = Path(model_meta["artifacts"]["bundle_model_path"])
        model.load_state_dict(torch.load(bundle_model_path, map_location=device))
        model = model.to(device)

        _, test_result = test(model, dataloader)
        prediction_output = compute_prediction_outputs(
            model=model,
            test_result=test_result,
            threshold_info=model_meta["thresholds"],
            train_config=shared_train_config,
            env_config=shared_env_config,
        )

        if labels_reference is None:
            labels_reference = prediction_output["labels"]
        elif not np.array_equal(labels_reference, prediction_output["labels"]):
            raise ValueError("Model predictions produced mismatched label sequences on the same test file.")

        prediction_columns[model_meta["model_id"]] = prediction_output["pred_labels"].astype(int).tolist()
        model_outputs.append(prediction_output["pred_labels"].astype(int))
        model_window_outputs.append(binary_windows_from_timestamp_preds(prediction_output["pred_labels"], eval_win))
        per_model_evals.append(
            {
                "model_id": model_meta["model_id"],
                "train_file": model_meta["train_file"],
                "thresholds": model_meta["thresholds"],
                "timestamp_metrics": prediction_output["timestamp_metrics"],
                "window_metrics": prediction_output["window_metrics"],
                "artifacts": model_meta["artifacts"],
            }
        )

    stacked_preds = np.vstack(model_outputs)
    stacked_window_preds = np.vstack(model_window_outputs)
    ensemble_preds = np.any(stacked_preds == 1, axis=0).astype(int)
    ensemble_window_preds = np.any(stacked_window_preds == 1, axis=0).astype(int)
    window_labels_reference = np.asarray(get_window_labels(labels_reference, eval_win), dtype=int)
    prediction_columns["ensemble_prediction"] = ensemble_preds.tolist()
    aggregation_eval = {
        "rule": "anomaly if at least one model predicts anomaly",
        "timestamp_metrics": evaluate_aggregation(labels_reference, ensemble_preds),
        "window_metrics": evaluate_aggregation(window_labels_reference, ensemble_window_preds),
    }

    prediction_columns["true_label"] = labels_reference.astype(int).tolist()
    predictions_df = pd.DataFrame(prediction_columns)
    predictions_csv_path = result_dir / "predictions.csv"
    predictions_df.to_csv(predictions_csv_path, index=False)

    evaluation_payload = {
        "mode": "xcanids_ensemble_predict",
        "created_at_utc": utc_now_iso(),
        "run_id": result_run_id,
        "bundle_dir": str(bundle_dir),
        "test_file": str(test_csv_path),
        "test_dataset_name": test_dataset_name,
        "num_timestamps": int(len(predictions_df)),
        "artifacts": {
            "predictions_csv": str(predictions_csv_path),
            "evaluation_json": str(result_dir / "evaluation.json"),
        },
        "config": {
            "train_config": to_builtin(shared_train_config),
            "env_config": to_builtin(shared_env_config),
        },
        "models": per_model_evals,
        "aggregation": aggregation_eval,
    }

    evaluation_json_path = result_dir / "evaluation.json"
    with open(evaluation_json_path, "w", encoding="utf-8") as handle:
        json.dump(to_builtin(evaluation_payload), handle, indent=2, ensure_ascii=False)

    logging.info("Saved ensemble predictions to: %s", predictions_csv_path)
    logging.info("Saved ensemble evaluation to: %s", evaluation_json_path)
    print(json.dumps({"predictions_csv": str(predictions_csv_path), "evaluation_json": str(evaluation_json_path)}, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(description="XCANIDS ensemble workflow.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train 4 XCANIDS models, one per train_dump CSV.")
    add_shared_model_args(train_parser)
    train_parser.add_argument("--preprocessed-dir", type=str, default=str(DEFAULT_PREPROCESSED_DIR))
    train_parser.add_argument("--feature-list-path", type=str, default=str(DEFAULT_FEATURE_LIST_PATH))
    train_parser.add_argument("--train-files", nargs="+", default=None)
    train_parser.add_argument("--reference-test-file", type=str, default="")
    train_parser.add_argument("--bundle-dir", type=str, default="")
    train_parser.add_argument("--run-id", type=str, default="")

    predict_parser = subparsers.add_parser("predict", help="Run the trained ensemble on any processed XCANIDS test CSV.")
    predict_parser.add_argument("--bundle-dir", type=str, required=True)
    predict_parser.add_argument("--test-file", type=str, required=True)
    predict_parser.add_argument("-device", type=str, default="")
    predict_parser.add_argument("--results-root", type=str, default="")
    predict_parser.add_argument("--run-id", type=str, default="")

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        run_train_command(args)
    elif args.command == "predict":
        run_predict_command(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
