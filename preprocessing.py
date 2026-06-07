# preprocessing.py (root)
import argparse
import importlib


def main():
    parser = argparse.ArgumentParser(description="Dataset preprocessing entrypoint.")
    parser.add_argument("dataset_name", help="Dataset name, e.g. swat, wadi, smap, msl, xcanids")
    args, extra_args = parser.parse_known_args()

    dataset = args.dataset_name
    dataset_key = dataset.lower()

    try:
        if dataset_key == "swat":
            module = importlib.import_module("preprocessing.preprocess_swat")
            module.preprocess(dataset)
        elif dataset_key == "wadi":
            module = importlib.import_module("preprocessing.preprocess_wadi_127")
            module.preprocess(dataset)
        elif dataset_key.startswith("xcanids"):
            module = importlib.import_module("preprocessing.preprocess_xcanids")
            if extra_args:
                module.main([dataset] + extra_args)
            else:
                module.preprocess(dataset)
        elif dataset_key in {"smap", "msl"}:
            module = importlib.import_module("preprocessing.preprocess_smap_msl")
            module.preprocess(dataset.upper())
        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

        print(f"{dataset} preprocessing complete.")

    except ModuleNotFoundError as exc:
        print(f"Import failed for dataset '{dataset}'. Detail: {exc}")
        raise


if __name__ == "__main__":
    main()
