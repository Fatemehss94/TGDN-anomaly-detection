import argparse
import json
import logging
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocessing.preprocess_xcanids import CANONICAL_DATASET, _load_parquet, _split_labels_and_numeric
from util.logger import setup_logger


def _resolve_default_paths(dataset_name):
    root_dir = Path(__file__).resolve().parents[2]
    dataset_key = str(dataset_name or CANONICAL_DATASET).strip().lower()

    data_dir = root_dir / "data" / dataset_key
    artifact_dir = root_dir / "preprocessed_data" / dataset_key
    log_dir = root_dir / "logs" / "GDN" / dataset_key
    return root_dir, dataset_key, data_dir, artifact_dir, log_dir


def _resolve_existing_file(path_or_name, search_dir: Path):
    direct = Path(path_or_name)
    if direct.is_file():
        return direct.resolve()

    candidate = search_dir / str(path_or_name).strip()
    if candidate.is_file():
        return candidate.resolve()

    raise FileNotFoundError(f"Could not find file '{path_or_name}' in {search_dir}")


def _read_feature_list(feature_list_path: Path):
    with open(feature_list_path, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def _read_scaler(scaler_path: Path):
    with open(scaler_path, "rb") as handle:
        scaler = pickle.load(handle)

    if not hasattr(scaler, "transform"):
        raise TypeError(f"Loaded object from {scaler_path} does not look like a scaler.")
    return scaler


def _normalize_output_name(output_name, split_name, input_path: Path):
    if output_name:
        output_name = str(output_name).strip()
        return output_name if output_name.endswith(".csv") else f"{output_name}.csv"
    return f"{split_name}_{input_path.stem}.csv"


def preprocess_single_file(
    input_file,
    *,
    split_name="test",
    data_dir=None,
    artifact_dir=None,
    output_dir=None,
    log_dir=None,
    output_name="",
):
    _, dataset_key, default_data_dir, default_artifact_dir, default_log_dir = _resolve_default_paths(CANONICAL_DATASET)

    data_dir = Path(data_dir) if data_dir else default_data_dir
    artifact_dir = Path(artifact_dir) if artifact_dir else default_artifact_dir
    output_dir = Path(output_dir) if output_dir else artifact_dir
    log_dir = Path(log_dir) if log_dir else default_log_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    setup_logger(log_dir=str(log_dir), name_prefix=f"preprocess_{dataset_key}_{split_name}")

    input_path = _resolve_existing_file(input_file, data_dir)
    feature_list_path = artifact_dir / "list.txt"
    scaler_path = artifact_dir / "shared_scaler.pkl"
    manifest_path = artifact_dir / "manifest.json"

    if not feature_list_path.is_file():
        raise FileNotFoundError(f"Saved feature list not found: {feature_list_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"Saved shared scaler not found: {scaler_path}")

    feature_columns = _read_feature_list(feature_list_path)
    scaler = _read_scaler(scaler_path)

    if hasattr(scaler, "n_features_in_") and int(scaler.n_features_in_) != len(feature_columns):
        raise ValueError(
            f"Scaler expects {int(scaler.n_features_in_)} features, but list.txt contains {len(feature_columns)}."
        )

    logging.info("Using saved feature list: %s", feature_list_path)
    logging.info("Using saved scaler: %s", scaler_path)
    logging.info("Preprocessing new %s file: %s", split_name, input_path)

    labels, numeric = _split_labels_and_numeric(_load_parquet(input_path))
    missing_features = [column for column in feature_columns if column not in numeric.columns]
    aligned = numeric.reindex(columns=feature_columns, fill_value=0.0)

    scaled_values = scaler.transform(aligned.to_numpy(dtype=np.float64, copy=False))
    processed_df = pd.DataFrame(scaled_values, columns=feature_columns)
    processed_df.insert(0, "timestamp", np.arange(len(processed_df), dtype=np.int64))
    processed_df["attack"] = labels.to_numpy(dtype=np.int64, copy=False)

    output_file_name = _normalize_output_name(output_name, split_name, input_path)
    output_path = output_dir / output_file_name
    processed_df.to_csv(output_path, index=False)
    logging.info("Saved processed file to: %s", output_path)

    metadata = {
        "mode": "xcanids_saved_artifacts_transform",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_key,
        "split": split_name,
        "raw_input_file": str(input_path),
        "output_file": str(output_path),
        "rows": int(len(processed_df)),
        "anomaly_rows": int(labels.sum()),
        "feature_count": int(len(feature_columns)),
        "missing_feature_count": int(len(missing_features)),
        "missing_features": missing_features,
        "artifacts": {
            "feature_list_path": str(feature_list_path),
            "scaler_path": str(scaler_path),
            "manifest_path": str(manifest_path) if manifest_path.is_file() else None,
        },
    }

    metadata_path = output_path.with_suffix(".json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    logging.info("Saved transform metadata to: %s", metadata_path)

    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Preprocess one new XCANIDS parquet file using the already saved 107-signal feature list and scaler."
    )
    parser.add_argument("input_file", help="Raw parquet file path or filename.")
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "train"],
        help="Prefix for the output CSV name. Default: test",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="",
        help="Directory to search when input_file is given as a filename. Defaults to ../data/xcanids",
    )
    parser.add_argument(
        "--artifact-dir",
        type=str,
        default="",
        help="Directory containing list.txt and shared_scaler.pkl. Defaults to ../preprocessed_data/xcanids",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Directory where the processed CSV should be written. Defaults to artifact-dir",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="",
        help="Optional output CSV filename. Defaults to <split>_<input_stem>.csv",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="",
        help="Log directory. Defaults to ../logs/GDN/xcanids",
    )
    args = parser.parse_args(argv)

    preprocess_single_file(
        input_file=args.input_file,
        split_name=args.split,
        data_dir=args.data_dir or None,
        artifact_dir=args.artifact_dir or None,
        output_dir=args.output_dir or None,
        log_dir=args.log_dir or None,
        output_name=args.output_name,
    )


if __name__ == "__main__":
    main()
