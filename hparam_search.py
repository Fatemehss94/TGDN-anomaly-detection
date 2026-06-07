import argparse, os, json, itertools, random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import traceback
        
from main import Main

# ---------------- Search Space ----------------
SEARCH_SPACE_DISTS = {
    "slide_win":            {"type": "list", "values": [5, 10, 15, 20, 30, 40]},
    "slide_stride":         {"type": "list", "values": [1, 3, 5]},
    "dim":                  {"type": "list", "values": [16, 32, 64, 128]},
    "topk":                 {"type": "list", "values": [5, 10]},
    "batch":                {"type": "list", "values": [32, 64, 128]},
    "out_layer_num":        {"type": "list", "values": [1]},
    "eval_win":             {"type": "list", "values": [5, 10]},
    "lr":                   {"type": "list", "values": [0.0005]},
    "thresh_pct":           {"type": "list", "values": [95.0]},
    "score_topk":           {"type": "list", "values": [10]},
}


def neighbors_int(value, candidates):
    uniq = sorted(set(candidates))
    if value not in uniq:
        uniq.append(value); uniq = sorted(set(uniq))
    idx = uniq.index(value)
    around = [value]
    if idx - 1 >= 0: around.append(uniq[idx - 1])
    if idx + 1 < len(uniq): around.append(uniq[idx + 1])
    return sorted(set(around))

def neighbors_lr_mult(cur_lr, low, high, multipliers=(0.5, 1.0, 2.0)):
    cand = sorted(set([max(low, min(high, cur_lr * m)) for m in multipliers]))
    return cand

def sample_random_config(rng, base_cfg=None):
    cfg = {}
    for k, spec in SEARCH_SPACE_DISTS.items():
        if base_cfg and k in base_cfg:
            cfg[k] = base_cfg[k]; continue
        if spec["type"] == "list":
            cfg[k] = rng.choice(spec["values"])
        elif spec["type"] == "loguniform":
            log_low, log_high = np.log10(spec["low"]), np.log10(spec["high"])
            cfg[k] = float(10 ** rng.uniform(log_low, log_high))
        else:
            raise ValueError(f"Unknown search space type for {k}: {spec['type']}")
    return cfg

def make_local_grid(best_cfg, budget):
    grids = {}
    for k, spec in SEARCH_SPACE_DISTS.items():
        if spec["type"] == "list":
            grids[k] = neighbors_int(best_cfg[k], spec["values"])
        elif spec["type"] == "loguniform":
            low, high = spec["low"], spec["high"]
            grids[k] = neighbors_lr_mult(best_cfg[k], low, high, multipliers=(0.5, 1.0, 2.0))
        else:
            raise ValueError(f"Unknown search space type for {k}: {spec['type']}")
    keys = list(grids.keys())
    combos = [{k: v for k, v in zip(keys, tup)} for tup in itertools.product(*[grids[k] for k in keys])]
    if len(combos) > budget:
        rng = np.random.default_rng(123)
        idx = rng.choice(len(combos), size=budget, replace=False)
        combos = [combos[i] for i in idx]
    return combos

def ensure_dirs(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def set_all_seeds(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(s)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)



def run_once(train_cfg, env_cfg):
    m = Main(train_cfg, env_cfg, debug=False)
    payload, model_path, result_path = m.run()
    if "window_f1_score" in payload:
        val_f1 = float(payload["window_f1_score"])
    elif "f1_score" in payload:
        val_f1 = float(payload["f1_score"])
    else:
        raise RuntimeError("Validation F1 not found in payload (expected 'window_f1_score' or 'f1_score').")
    return val_f1, payload, result_path


def average_over_seeds(base_train_cfg, base_env_cfg, seeds):
    f1s, payloads = [], []
    for s in seeds:
        tc = dict(base_train_cfg); tc["seed"] = int(s)
        ec = dict(base_env_cfg)   # eval knobs same
        set_all_seeds(int(s))
        val_f1, payload, _ = run_once(tc, ec)
        payloads.append(payload); f1s.append(val_f1)
    return float(np.mean(f1s)), float(np.std(f1s)), payloads


# -------------- helpers to split cfg --------------
def split_trial_cfg(trial_cfg, train_keys, env_keys):
    """Split a joint trial_cfg into train/env updates based on known keys."""
    train_updates, env_updates = {}, {}
    for k, v in trial_cfg.items():
        if k in train_keys:
            train_updates[k] = v
        elif k in env_keys:
            env_updates[k] = v
        # unknown keys are ignored on purpose
    return train_updates, env_updates


def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="e.g., MSL / SMAP / SWAT / CAN / XCANIDS-1 ...")
    parser.add_argument("--model_type", type=str, default="GDN",
                        help="GDN, GDN_LSTM, GDN_MSTCN, ... (must match your main.py choices)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--report", type=str, default="val", choices=["val", "best"])
    parser.add_argument("--n_a", type=int, default=30, help="budget for Stage A (random exploration)")
    parser.add_argument("--n_b", type=int, default=20, help="budget for Stage B (local refinement)")
    parser.add_argument("--topk_keep", type=int, default=5, help="how many top trials from Stage A to refine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final_repeats", type=int, default=0,
                        help="repeat best config with multiple seeds (0 to skip)")

    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)



    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    datestr = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base_out = os.path.join(project_root, "results", "HPO", args.model_type, args.dataset, datestr)
    ensure_dirs(base_out)

    BASE_TRAIN = {
        "epoch": 50,
        "val_ratio": 0.2,
        "out_layer_num": 1,
        "decay": 0.0,
        "slide_win": 5,
        "slide_stride": 5,
        "dim": 64,
        "topk": 15,
        "batch": 64,
        "out_layer_inter_dim": 256,
        "eval_win": 5,
        "lr": 1e-3,
        "seed": args.seed,
        "comment": f"HPO_{datestr}",
    }
    BASE_ENV = {
        "dataset": args.dataset,
        "device": args.device,
        "report": args.report,
        "load_model_path": "",
        "save_path": "",
        "model_type": args.model_type,
        "score_topk": 5,
        "thresh_pct": 95.0,
    }


    TRAIN_KEYS = set(BASE_TRAIN.keys())
    ENV_KEYS   = set(BASE_ENV.keys())


    # -------------------------
    # Stage A
    # -------------------------

    def to_builtin(v):
        import numpy as np
        if isinstance(v, np.integer):  return int(v)
        if isinstance(v, np.floating): return float(v)
        return v
    

    stageA_rows = []
    print(f"[Stage A] Random search: {args.n_a} trials")
    for i in range(1, args.n_a + 1):
        # 1) sample and CAST to Python types (prevents DataLoader batch_size errors)
        trial_cfg = sample_random_config(rng)
        trial_cfg = {k: to_builtin(v) for k, v in trial_cfg.items()}

        # split trial config into train/env parts
        train_cfg = dict(BASE_TRAIN); env_cfg = dict(BASE_ENV)
        train_upd, env_upd = split_trial_cfg(trial_cfg, TRAIN_KEYS, ENV_KEYS)
        train_cfg.update(train_upd)
        env_cfg.update(env_upd)


        s = int(train_cfg.get("seed", args.seed))
        set_all_seeds(s)

        try:
            val_f1, payload, result_path = run_once(train_cfg, env_cfg)
            model_path = payload.get("config", {}).get("artifacts", {}).get("model_path", "")
  
        except Exception as e:
            err = traceback.format_exc()
            val_f1, payload, result_path, model_path = (float("-inf"), {"error": err}, "", "")
            print(f"[TRIAL EXCEPTION]\n{err}")

        row = {**trial_cfg, "trial": i, "seed": s,
               "val_window_f1": val_f1, "result_path": result_path, "model_path": model_path}
        stageA_rows.append(row)
        print(f"  Trial {i:02d} -> F1(val_window): {val_f1:.4f} | cfg={trial_cfg}")

    dfA = pd.DataFrame(stageA_rows).sort_values("val_window_f1", ascending=False)
    dfA_path = os.path.join(base_out, "stageA_trials.csv")
    dfA.to_csv(dfA_path, index=False)
    print(f"[Stage A] Saved trials table → {dfA_path}")

    dfA.head(10).to_csv(os.path.join(base_out, "stageA_top10_preview.csv"), index=False)

    topk_rows = dfA.head(args.topk_keep).to_dict(orient="records")


    # -------------------------
    # Stage B
    # -------------------------
    print(f"[Stage B] Refinement around Top-{args.topk_keep} (budget={args.n_b})")
    stageB_rows = []

    # Honor zero budget
    if args.n_b <= 0 or len(topk_rows) == 0:
        print("[Stage B] Skipped (no budget or no seeds from Stage A).")
        dfB = pd.DataFrame(columns=["val_window_f1"])  # empty but defined
    else:
        budget_each = args.n_b // len(topk_rows)
        if budget_each <= 0:
            print("[Stage B] Computed per-seed budget is 0 → skipping.")
            dfB = pd.DataFrame(columns=["val_window_f1"])
        else:
            trial_id = 0
            for seed_row in topk_rows:
                seed_cfg = {k: seed_row[k] for k in SEARCH_SPACE_DISTS.keys() if k in seed_row}
                local_grid = make_local_grid(seed_cfg, budget_each)
                for cfg in local_grid:
                    trial_id += 1

                    # ensure Python int/float types in cfg 
                    cfg = {k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
                        for k, v in cfg.items()}

                    train_cfg = dict(BASE_TRAIN); env_cfg = dict(BASE_ENV)
                    train_upd, env_upd = split_trial_cfg(cfg, TRAIN_KEYS, ENV_KEYS)
                    train_cfg.update(train_upd); env_cfg.update(env_upd)

                    s = int(train_cfg.get("seed", args.seed))
                    set_all_seeds(s)

                    try:
                        val_f1, payload, result_path = run_once(train_cfg, env_cfg)
                        model_path = payload.get("config", {}).get("artifacts", {}).get("model_path", "")
                    except Exception:
                        import traceback
                        err = traceback.format_exc()
                        print(f"[REF EXCEPTION]\n{err}")
                        val_f1, payload, result_path, model_path = (float("-inf"), {"error": err}, "", "")

                    row = {**cfg, "trial": trial_id, "seed": s,
                        "val_window_f1": val_f1, "result_path": result_path, "model_path": model_path}
                    stageB_rows.append(row)
                    print(f"  Ref {trial_id:02d} -> F1(val_window): {val_f1:.4f} | cfg={cfg}")

            dfB = pd.DataFrame(stageB_rows)
            if len(dfB) > 0:
                dfB = dfB.sort_values("val_window_f1", ascending=False)

    dfB_path = os.path.join(base_out, "stageB_trials.csv")
    dfB.to_csv(dfB_path, index=False)
    print(f"[Stage B] Saved refinement table → {dfB_path}")



 
    # Final pick + optional multi-seed repeats
  
    if len(dfB) > 0:
        best_cfg = dfB.iloc[0][list(SEARCH_SPACE_DISTS.keys())].to_dict()
        best_src = "StageB"
    else:
        best_cfg = dfA.iloc[0][list(SEARCH_SPACE_DISTS.keys())].to_dict()
        best_src = "StageA"

    print(f"[FINAL] Best from {best_src}: {best_cfg}")

    summary = {
        "dataset": args.dataset,
        "model_type": args.model_type,
        "best_source": best_src,
        "best_cfg": best_cfg,
    }

    if args.final_repeats and args.final_repeats > 0:
        seeds = [args.seed + i for i in range(args.final_repeats)]
        base_train_cfg = dict(BASE_TRAIN)
        base_env_cfg   = dict(BASE_ENV)
        # split and apply best config parts
        best_train_upd, best_env_upd = split_trial_cfg(best_cfg, TRAIN_KEYS, ENV_KEYS)
        base_train_cfg.update(best_train_upd)
        base_env_cfg.update(best_env_upd)

        mean_f1, std_f1, payloads = average_over_seeds(base_train_cfg, base_env_cfg, seeds)
        summary["final_repeats"] = args.final_repeats
        summary["final_mean_val_window_f1"] = mean_f1
        summary["final_std_val_window_f1"]  = std_f1
        print(f"[FINAL] F1(val_window) over {args.final_repeats} seeds → {mean_f1:.4f} ± {std_f1:.4f}")

    with open(os.path.join(base_out, "summary_best.json"), "w") as f:
        json.dump(summary, f, indent=2)

    preview_path = os.path.join(base_out, "stageA_sample_table_for_report.csv")
    dfA.head(10).to_csv(preview_path, index=False)
    print(f"[REPORT] Saved Stage-A preview table → {preview_path}")

if __name__ == "__main__":
    main_cli()
