import argparse
import json
import logging
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from util.logger import setup_logger


CANONICAL_DATASET = "xcanids"
DEFAULT_TRAIN_FILES = [
    "dump1.parquet",
    "dump2.parquet",
    "dump3.parquet",
    "dump4.parquet",
]
DEFAULT_TOP_FEATURES = 107
DEFAULT_LOW_VARIANCE_THRESHOLD = 0.0


def _canonicalize_dataset_name(dataset_name):
    dataset_name = str(dataset_name or CANONICAL_DATASET).strip().lower()
    if not dataset_name.startswith("xcanids"):
        raise ValueError(f"Unsupported XCANIDS dataset name: {dataset_name}")
    return CANONICAL_DATASET


def _normalize_file_list(file_names):
    cleaned = []
    for file_name in file_names:
        if file_name is None:
            continue
        normalized = str(file_name).strip()
        if normalized:
            cleaned.append(normalized)
    return cleaned


def _discover_test_files(data_dir: Path):
    return sorted(
        path.name
        for path in data_dir.glob("dump6-*.parquet")
        if path.is_file()
    )


def _resolve_paths(dataset_name, data_dir=None, output_dir=None, log_dir=None):
    root_dir = Path(__file__).resolve().parents[2]
    dataset_key = _canonicalize_dataset_name(dataset_name)

    raw_dir = Path(data_dir) if data_dir else root_dir / "data" / dataset_key
    pre_dir = Path(output_dir) if output_dir else root_dir / "preprocessed_data" / dataset_key
    log_dir = Path(log_dir) if log_dir else root_dir / "logs" / "GDN" / dataset_key

    pre_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    return root_dir, dataset_key, raw_dir, pre_dir, log_dir


def _validate_file_set(raw_dir: Path, file_names, split_name: str):
    if not file_names:
        raise ValueError(f"No {split_name} files were provided for XCANIDS preprocessing.")

    resolved = []
    missing = []
    for file_name in file_names:
        path = raw_dir / file_name
        if path.is_file():
            resolved.append(path)
        else:
            missing.append(file_name)

    if missing:
        missing_str = ", ".join(missing)
        raise FileNotFoundError(f"Missing {split_name} file(s) under {raw_dir}: {missing_str}")

    return resolved


def _load_parquet(path: Path):
    logging.info("Reading parquet file: %s", path)
    return pd.read_parquet(path).reset_index(drop=True).copy()


def _split_labels_and_numeric(df: pd.DataFrame):
    df = df.copy()

    if "attack" not in df.columns and "label" in df.columns:
        df = df.rename(columns={"label": "attack"})

    if "attack" not in df.columns:
        df["attack"] = 0

    labels = pd.to_numeric(df["attack"], errors="coerce").fillna(0).astype(int).reset_index(drop=True)
    numeric = df.select_dtypes(include=["number"]).copy()
    numeric = numeric.drop(columns=["attack", "label"], errors="ignore")
    numeric = numeric.ffill().bfill().fillna(0)

    if numeric.empty:
        raise ValueError("No numeric signal columns were found after removing label columns.")

    return labels, numeric


def _collect_common_feature_list(file_paths):
    reference_order = None
    common_features = None
    per_file_counts = {}

    for path in file_paths:
        _, numeric = _split_labels_and_numeric(_load_parquet(path))
        numeric_columns = list(numeric.columns)
        per_file_counts[path.name] = len(numeric_columns)

        if reference_order is None:
            reference_order = numeric_columns
            common_features = set(numeric_columns)
        else:
            common_features &= set(numeric_columns)

    if not reference_order or not common_features:
        raise ValueError("Unable to derive a shared feature list for the selected XCANIDS files.")

    ordered_common = [col for col in reference_order if col in common_features]
    logging.info(
        "Derived %d shared numeric features across %d files.",
        len(ordered_common),
        len(file_paths),
    )
    for file_name, count in per_file_counts.items():
        logging.info("Numeric feature count for %s: %d", file_name, count)
    return ordered_common


def _select_high_variance_features(train_paths, candidate_columns, top_feature_count, low_variance_threshold):
    variance_series = []

    for path in train_paths:
        _, numeric = _split_labels_and_numeric(_load_parquet(path))
        aligned = numeric.reindex(columns=candidate_columns, fill_value=0.0)
        variances = aligned.var(axis=0)
        variance_series.append(variances.rename(path.name))
        logging.info(
            "Loaded %s with %d rows and %d numeric candidate signals.",
            path.name,
            len(aligned),
            len(candidate_columns),
        )

    variance_df = pd.concat(variance_series, axis=1)
    mean_variance = variance_df.mean(axis=1)
    eligible = mean_variance[mean_variance > float(low_variance_threshold)].sort_values(ascending=False)
    removed_low_variance = int((mean_variance <= float(low_variance_threshold)).sum())

    if eligible.empty:
        raise ValueError(
            "No XCANIDS features survived the low-variance filter. "
            f"Try lowering --low-variance-threshold from {low_variance_threshold}."
        )

    requested = int(top_feature_count) if top_feature_count is not None else len(eligible)
    if requested <= 0:
        raise ValueError(f"top_feature_count must be positive, got {requested}.")

    selected = eligible.head(requested)
    if len(selected) < requested:
        logging.warning(
            "Requested top %d features, but only %d survived the low-variance filter.",
            requested,
            len(selected),
        )

    logging.info("Selecting top %d variance signals.", len(selected))

    selection_summary = {
        "selection_metric": "mean_variance_across_train_files",
        "candidate_feature_count": int(len(candidate_columns)),
        "eligible_feature_count": int(len(eligible)),
        "selected_feature_count": int(len(selected)),
        "requested_top_feature_count": int(requested),
        "low_variance_threshold": float(low_variance_threshold),
        "removed_low_variance_count": removed_low_variance,
        "selected_variance_min": float(selected.iloc[-1]),
        "selected_variance_max": float(selected.iloc[0]),
    }
    return list(selected.index), selection_summary


def _fit_shared_scaler(train_paths, feature_columns):
    scaler = StandardScaler()
    total_rows = 0

    for path in train_paths:
        _, numeric = _split_labels_and_numeric(_load_parquet(path))
        aligned = numeric.reindex(columns=feature_columns, fill_value=0.0)
        scaler.partial_fit(aligned.to_numpy(dtype=np.float64, copy=False))
        total_rows += len(aligned)
        logging.info(
            "Updated shared scaler with %d rows from %s.",
            len(aligned),
            path.name,
        )

    return scaler, total_rows


def _processed_name_for(path: Path, split_name: str):
    return f"{split_name}_{path.stem}.csv"


def _transform_and_save_file(path: Path, split_name: str, feature_columns, scaler, output_dir: Path):
    labels, numeric = _split_labels_and_numeric(_load_parquet(path))
    missing_features = [col for col in feature_columns if col not in numeric.columns]
    aligned = numeric.reindex(columns=feature_columns, fill_value=0.0)

    scaled_values = scaler.transform(aligned.to_numpy(dtype=np.float64, copy=False))
    processed_df = pd.DataFrame(scaled_values, columns=feature_columns)
    processed_df.insert(0, "timestamp", np.arange(len(processed_df), dtype=np.int64))
    processed_df["attack"] = labels.to_numpy(dtype=np.int64, copy=False)

    output_name = _processed_name_for(path, split_name)
    output_path = output_dir / output_name
    processed_df.to_csv(output_path, index=False)
    logging.info("Saved processed %s CSV to: %s", split_name, output_path)

    if missing_features:
        logging.warning(
            "%s was missing %d shared feature(s); they were filled with 0 before scaling.",
            path.name,
            len(missing_features),
        )

    return {
        "id": path.stem,
        "split": split_name,
        "raw_file": path.name,
        "processed_file": output_name,
        "rows": int(len(processed_df)),
        "anomaly_rows": int(labels.sum()),
        "missing_feature_count": int(len(missing_features)),
    }


def _write_feature_list(feature_columns, feature_list_path: Path):
    with open(feature_list_path, "w", encoding="utf-8") as handle:
        for column in feature_columns:
            handle.write(f"{column}\n")


def _write_scaler(scaler, scaler_path: Path):
    with open(scaler_path, "wb") as handle:
        pickle.dump(scaler, handle)


def preprocess(
    dataset_name=CANONICAL_DATASET,
    data_dir=None,
    output_dir=None,
    log_dir=None,
    train_files=None,
    test_files=None,
    top_feature_count=DEFAULT_TOP_FEATURES,
    low_variance_threshold=DEFAULT_LOW_VARIANCE_THRESHOLD,
):
    root_dir, dataset_key, raw_dir, pre_dir, log_dir = _resolve_paths(
        dataset_name=dataset_name,
        data_dir=data_dir,
        output_dir=output_dir,
        log_dir=log_dir,
    )

    setup_logger(log_dir=str(log_dir), name_prefix=f"preprocessing_{dataset_key}")
    logging.info("Starting shared XCANIDS preprocessing workflow.")
    logging.info("Raw data directory: %s", raw_dir)
    logging.info("Output directory: %s", pre_dir)

    train_file_names = _normalize_file_list(train_files or DEFAULT_TRAIN_FILES)
    test_file_names = _normalize_file_list(test_files) if test_files is not None else _discover_test_files(raw_dir)

    train_paths = _validate_file_set(raw_dir, train_file_names, "train")
    test_paths = _validate_file_set(raw_dir, test_file_names, "test")
    all_paths = train_paths + test_paths

    common_feature_columns = _collect_common_feature_list(all_paths)
    feature_columns, feature_selection = _select_high_variance_features(
        train_paths=train_paths,
        candidate_columns=common_feature_columns,
        top_feature_count=top_feature_count,
        low_variance_threshold=low_variance_threshold,
    )
    scaler, scaler_fit_rows = _fit_shared_scaler(train_paths, feature_columns)

    feature_list_path = pre_dir / "list.txt"
    scaler_path = pre_dir / "shared_scaler.pkl"
    manifest_path = pre_dir / "manifest.json"

    _write_feature_list(feature_columns, feature_list_path)
    _write_scaler(scaler, scaler_path)

    train_entries = [
        _transform_and_save_file(path, "train", feature_columns, scaler, pre_dir)
        for path in train_paths
    ]
    test_entries = [
        _transform_and_save_file(path, "test", feature_columns, scaler, pre_dir)
        for path in test_paths
    ]

    manifest = {
        "dataset": dataset_key,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_data_dir": str(raw_dir),
        "output_dir": str(pre_dir),
        "candidate_feature_count": len(common_feature_columns),
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "artifacts": {
            "feature_list_path": feature_list_path.name,
            "scaler_path": scaler_path.name,
            "manifest_path": manifest_path.name,
        },
        "feature_selection": feature_selection,
        "scaler": {
            "type": "StandardScaler",
            "fit_strategy": "shared_train_only_partial_fit",
            "fit_rows": int(scaler_fit_rows),
            "train_files_used": [path.name for path in train_paths],
        },
        "train_files": train_entries,
        "test_files": test_entries,
    }

    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    logging.info("Saved shared feature list to: %s", feature_list_path)
    logging.info("Saved shared scaler to: %s", scaler_path)
    logging.info("Saved preprocessing manifest to: %s", manifest_path)
    logging.info(
        "Completed XCANIDS preprocessing with %d train file(s), %d test file(s), and %d shared features.",
        len(train_entries),
        len(test_entries),
        len(feature_columns),
    )

    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Shared preprocessing workflow for the XCANIDS parquet files.")
    parser.add_argument("dataset_name", nargs="?", default=CANONICAL_DATASET, help="Use 'xcanids'.")
    parser.add_argument("--data-dir", type=str, default="", help="Raw parquet directory. Defaults to ../data/xcanids")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Preprocessed output directory. Defaults to ../preprocessed_data/xcanids",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="",
        help="Log directory. Defaults to ../logs/GDN/xcanids",
    )
    parser.add_argument(
        "--train-files",
        nargs="+",
        default=None,
        help="Training parquet files. Defaults to dump1.parquet dump2.parquet dump3.parquet dump4.parquet",
    )
    parser.add_argument(
        "--test-files",
        nargs="*",
        default=None,
        help="Test parquet files. Defaults to all dump6-*.parquet files in the raw directory",
    )
    parser.add_argument(
        "--top-feature-count",
        type=int,
        default=DEFAULT_TOP_FEATURES,
        help="Keep the highest-variance train-set signals after removing low-variance ones. Default: 107",
    )
    parser.add_argument(
        "--low-variance-threshold",
        type=float,
        default=DEFAULT_LOW_VARIANCE_THRESHOLD,
        help="Drop signals whose mean train variance is <= this value before top-k selection. Default: 0.0",
    )
    args = parser.parse_args(argv)

    preprocess(
        dataset_name=args.dataset_name,
        data_dir=args.data_dir or None,
        output_dir=args.output_dir or None,
        log_dir=args.log_dir or None,
        train_files=args.train_files,
        test_files=args.test_files,
        top_feature_count=args.top_feature_count,
        low_variance_threshold=args.low_variance_threshold,
    )


if __name__ == "__main__":
    main()
