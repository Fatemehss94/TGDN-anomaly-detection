import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from util.env import get_device, set_device
from util.preprocess import build_loc_net, construct_data
from util.net_struct import get_feature_map, get_fc_graph_struc
from util.logger import setup_logger
from datasets.TimeDataset import TimeDataset
from train import train
from test  import test
from evaluate import (
    get_best_performance_data, get_val_performance_data,
    get_full_err_scores, aggregate_final_scores_per_window, get_window_labels,
)
import os
import argparse
from pathlib import Path
import random
import logging
import json
from datetime import datetime
from sklearn.metrics import confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx

# Models
from models.GDN import GDN
from models.GDN_LSTM import GDN_LSTM
from models.GDN_CONV import GDN_CONV
from models.Autoencoder import Autoencoder
from models.LSTMVAE import LSTMVAE
from models.MTAD_GAT import MTAD_GAT

import traceback


def convert_to_builtin_types(obj):
    import numpy as np
    import pandas as pd
    if isinstance(obj, dict):
        return {k: convert_to_builtin_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_builtin_types(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient='records')
    elif isinstance(obj, pd.Series):
        return obj.to_list()
    else:
        return obj


def resolve_dataset_csv_path(data_dir, requested_file, default_name):
    requested_file = str(requested_file or "").strip()
    if not requested_file:
        return os.path.join(data_dir, default_name)
    if os.path.isabs(requested_file):
        return requested_file
    return os.path.join(data_dir, requested_file)


class Main():
    def __init__(self, train_config, env_config, debug=False):
        self.train_config = train_config
        self.env_config   = env_config
        self.datestr = None

        dataset_name = self.env_config['dataset']

        # Logger
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        log_dir  = os.path.join(base_dir, 'logs', 'GDN', dataset_name)
        setup_logger(log_dir=log_dir, name_prefix=f"main_{dataset_name}")
        logging.info("Initialized training for dataset: %s", dataset_name)

        # Data
        data_dir = os.path.join(base_dir, 'preprocessed_data', dataset_name)
        train_csv_path = resolve_dataset_csv_path(
            data_dir,
            self.env_config.get('train_file', ''),
            'train.csv',
        )
        test_csv_path = resolve_dataset_csv_path(
            data_dir,
            self.env_config.get('test_file', ''),
            'test.csv',
        )
        if not os.path.exists(train_csv_path):
            raise FileNotFoundError(f"Train CSV does not exist: {train_csv_path}")
        if not os.path.exists(test_csv_path):
            raise FileNotFoundError(f"Test CSV does not exist: {test_csv_path}")

        self.train_csv_path = train_csv_path
        self.test_csv_path = test_csv_path

        logging.info("Loading train CSV from: %s", train_csv_path)
        logging.info("Loading test CSV from: %s", test_csv_path)
        train_orig = pd.read_csv(train_csv_path, index_col=0)
        test_orig  = pd.read_csv(test_csv_path,  index_col=0)

        

        # Deterministic time-based split on RAW
        train_raw, val_raw = self._time_based_split_raw(
            train_orig, val_ratio=float(self.train_config['val_ratio']), dataset_name=dataset_name
        )
        if 'attack' in train_raw.columns: train_raw = train_raw.drop(columns=['attack'])
        if 'attack' in val_raw.columns:   val_raw   = val_raw.drop(columns=['attack'])

        feature_map = get_feature_map(dataset_name)
        fc_struc    = get_fc_graph_struc(dataset_name)

        set_device(env_config['device'])
        self.device = get_device()

        fc_edge_index = build_loc_net(fc_struc, list(train_raw.columns), feature_map=feature_map)
        fc_edge_index = torch.tensor(fc_edge_index, dtype=torch.long)
        edge_index_sets = [fc_edge_index]

        self.feature_map = feature_map

        cfg = {
            'slide_win':    train_config['slide_win'],
            'slide_stride': train_config['slide_stride'],
        }

        train_dataset_indata = construct_data(train_raw, feature_map, labels=0)
        val_dataset_indata   = construct_data(val_raw,   feature_map, labels=0)
        test_dataset_indata  = construct_data(test_orig, feature_map, labels=test_orig.attack.tolist())

        train_dataset = TimeDataset(train_dataset_indata, fc_edge_index, mode='train', config=cfg)
        val_dataset   = TimeDataset(val_dataset_indata,   fc_edge_index, mode='train', config=cfg)
        test_dataset  = TimeDataset(test_dataset_indata,  fc_edge_index, mode='test',  config=cfg)

        self.train_dataloader = DataLoader(train_dataset, batch_size=self.train_config['batch'], shuffle=True,  num_workers=0)
        self.val_dataloader   = DataLoader(val_dataset,   batch_size=self.train_config['batch'], shuffle=False, num_workers=0)
        self.test_dataloader  = DataLoader(test_dataset,  batch_size=self.train_config['batch'], shuffle=False, num_workers=0)

        self.train_dataset = train_dataset
        self.test_dataset  = test_dataset

        # Model
        model_type = self.env_config.get('model_type', 'GDN').upper()

        if model_type == 'GDN':
            self.model = GDN(edge_index_sets, len(feature_map),
                             dim=train_config['dim'],
                             input_dim=train_config['slide_win'],
                             out_layer_num=train_config['out_layer_num'],
                             out_layer_inter_dim=train_config['out_layer_inter_dim'],
                             topk=train_config['topk']).to(self.device)
        elif model_type == 'GDN_LSTM':
            self.model = GDN_LSTM(edge_index_sets, len(feature_map),
                             dim=train_config['dim'],
                             input_dim=train_config['slide_win'],
                             out_layer_num=train_config['out_layer_num'],
                             out_layer_inter_dim=train_config['out_layer_inter_dim'],
                             topk=train_config['topk']).to(self.device)
        elif model_type == 'GDN_CONV':
            self.model = GDN_CONV(
                edge_index_sets, len(feature_map),
                dim=train_config['dim'],
                input_dim=train_config['slide_win'],
                out_layer_num=train_config['out_layer_num'],
                out_layer_inter_dim=train_config['out_layer_inter_dim'],
                topk=train_config['topk'],
                kernel_size=self.env_config.get('kernel_size', 3),
                conv_use_bn=self.env_config.get('conv_use_bn', True),
            ).to(self.device)
        elif model_type == 'AUTOENCODER':
            bottleneck_dim = max(1, train_config['dim'] // 2)
            self.model = Autoencoder(
                node_num=len(feature_map),
                input_dim=train_config['slide_win'],
                enc_hidden_dim=train_config['dim'],
                bottleneck_dim=bottleneck_dim,
                dec_hidden_dim=train_config['dim'],
            ).to(self.device)
        elif model_type == 'LSTMVAE':
            latent_dim = max(1, train_config['dim'] // 2)
            self.model = LSTMVAE(
                node_num=len(feature_map),
                input_dim=train_config['slide_win'],
                hidden_dim=train_config['dim'],
                latent_dim=latent_dim,
            ).to(self.device)
        elif model_type == 'MTAD_GAT':
            self.model = MTAD_GAT(
                edge_index_sets,
                len(feature_map),
                dim=train_config['dim'],
                input_dim=train_config['slide_win'],
                out_layer_num=train_config['out_layer_num'],
                out_layer_inter_dim=train_config['out_layer_inter_dim'],
                topk=train_config['topk'],
                kernel_size=self.env_config.get('kernel_size', 3),
            ).to(self.device)


        else:
            raise ValueError(f"Unsupported model type: {model_type}")

    # Deterministic time-based raw split 
    def _time_based_split_raw(self, train_df: pd.DataFrame, val_ratio: float, dataset_name: str):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        split_dir = os.path.join(base_dir, 'preprocessed_data', dataset_name)
        meta_path = os.path.join(split_dir, f'val_time_cut_vr{val_ratio:.3f}.json')

        n = len(train_df)
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            cut = int(meta['cut_index'])
            cut = max(1, min(cut, n - 1))
        else:
            cut = int(round(n * (1.0 - val_ratio)))
            cut = max(1, min(cut, n - 1))
            try:
                with open(meta_path, 'w') as f:
                    json.dump({'policy': 'tail', 'val_ratio': val_ratio, 'n_rows': n, 'cut_index': cut}, f, indent=2)
            except OSError as exc:
                logging.warning("Could not write split metadata to %s: %s", meta_path, exc)
                logging.warning("Proceeding with deterministic in-memory split only.")

        train_raw = train_df.iloc[:cut].copy()
        val_raw   = train_df.iloc[cut:].copy()
        logging.info(f"[TimeSplit] n={n}, cut={cut}, train_raw={len(train_raw)}, val_raw={len(val_raw)}")
        return train_raw, val_raw

    def run(self):
        model_path, result_path = self.get_save_path()

        if self.env_config['load_model_path']:
            model_path = self.env_config['load_model_path']
            logging.info("Loading model from: %s", model_path)
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Provided load_model_path does not exist: {model_path}")
        else:
            logging.info("Starting training...")
            self.train_log = train(
                self.model, model_path,
                config=self.train_config,
                train_dataloader=self.train_dataloader,
                val_dataloader=self.val_dataloader,
                feature_map=self.feature_map,
                test_dataloader=self.test_dataloader,
                test_dataset=self.test_dataset,
                train_dataset=self.train_dataset,
                dataset_name=self.env_config['dataset'],
            )
            if not os.path.exists(model_path):
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                torch.save(self.model.state_dict(), model_path)
                logging.info("Model was not saved by train(); saved fallback checkpoint to: %s", model_path)

            logging.info("Training complete. Model saved at: %s", model_path)

        logging.info("Loading model weights from: %s", model_path)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        best_model = self.model.to(self.device)
        logging.info("Model loaded and moved to device: %s", self.device)

        logging.info("Running inference on test set...")
        _, self.test_result = test(best_model, self.test_dataloader)

        logging.info("Running inference on validation set...")
        _, self.val_result = test(best_model, self.val_dataloader)

        logging.info("Evaluating performance metrics...")
        score_dict = convert_to_builtin_types(self.get_score(self.test_result, self.val_result))

        config_block = {
            "env_config": convert_to_builtin_types(self.env_config),
            "train_config": convert_to_builtin_types(self.train_config),
            "artifacts": {
                "model_path": model_path,
                "result_path": result_path,
                "train_csv_path": self.train_csv_path,
                "test_csv_path": self.test_csv_path,
            },
            "meta": {
                "timestamp": getattr(self, "datestr", None),
                "device": str(self.device),
                "feature_count": (len(self.feature_map) if getattr(self, "feature_map", None) is not None else None)
            }
        }
        payload = {**score_dict, "config": config_block}

        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logging.info("Saved results (with config) to: %s", result_path)
        return payload, model_path, result_path
    



    def get_score(self, test_result, val_result):
        dataset = str(self.env_config.get('dataset', '')).upper()
        score_topk  = int(self.env_config.get('score_topk', 5))  # evaluation top-k
        thresh_pct  = float(self.env_config.get('thresh_pct', 95.0))
        eval_win    = int(self.train_config['eval_win'])

        np_test_result = np.array(test_result)
        test_labels = np_test_result[2, :, 0].tolist()

        test_scores, normal_scores = get_full_err_scores(test_result, val_result)
        best_info = get_best_performance_data(
            test_scores, test_labels, topk=score_topk,
        )
        val_info  = get_val_performance_data(
            test_scores, normal_scores, test_labels,
            score_topk=score_topk, thresh_pct=thresh_pct,
        )

        topk_indices = best_info.pop('topk_indices')
        pred_labels  = best_info.pop('pred_labels')
        final_scores = best_info.pop('final_scores')

        info = best_info if self.env_config['report'] == 'best' else val_info

        logging.info("\n=== Timestamp-level Metrics ===")
        for key in ['f1_score','precision','recall','auc','threshold','tp','tn','fp','fn']:
            logging.info(f"{key}: {info[key]}")

        # Window-level evaluation built from prediction-error timestamp scores
        window_scores, _ = aggregate_final_scores_per_window(
            test_scores,
            eval_win=eval_win,
            score_topk=score_topk,
        )
        window_labels = get_window_labels(test_labels, eval_win)

        val_window_scores, _ = aggregate_final_scores_per_window(
            normal_scores,
            eval_win=eval_win,
            score_topk=score_topk,
        )
        threshold = np.percentile(val_window_scores, float(thresh_pct))
        logging.info(f"[Eval] score_topk={score_topk}, eval_win={eval_win}, thresh_pct={thresh_pct}, threshold={threshold:.6f}")

        window_preds = (window_scores > threshold).astype(int)
        cm = confusion_matrix(window_labels, window_preds)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = fp = fn = tp = 0

        window_metrics = {
            'window_f1_score': f1_score(window_labels, window_preds, zero_division=0),
            'window_precision': precision_score(window_labels, window_preds, zero_division=0),
            'window_recall': recall_score(window_labels, window_preds, zero_division=0),
            'window_auc': roc_auc_score(window_labels, window_scores),
            'window_tp': int(tp), 'window_tn': int(tn), 'window_fp': int(fp), 'window_fn': int(fn),
            'window_threshold': threshold,
            'window_thresh_pct': thresh_pct,
            'window_score_topk': score_topk,
        }

        logging.info("\n=== Window-level Metrics ===")
        for k, v in window_metrics.items():
            logging.info(f"{k}: {v}")


        # plot anomaly scores
        threshold = window_metrics['window_threshold'] 

        test_labels_arr = np.array(test_labels)

        # X axis by index instead of datetime 
        x_idx = np.arange(len(final_scores))

        plt.figure(figsize=(18, 9))
        plt.plot(x_idx, final_scores, label='Prediction Error')
        plt.axhline(y=threshold, color='green', linestyle='--',
                    label=f"Threshold = {threshold:.2f}")

        on_idx = np.where(test_labels_arr == 1)[0]
        if len(on_idx) > 0:
            plt.scatter(x_idx[on_idx], final_scores[on_idx],
                        color='red', s=10, label='Known Anomaly')

        plt.title('Aggregated Anomaly Score per Timestamp')
        plt.xlabel('Time') 
        plt.ylabel('Anomaly Score')
        plt.ylim(0, 200); plt.legend(); plt.tight_layout()
        model_name= self.env_config['model_type']
        dataset_name = self.env_config['dataset']
        plot_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', model_name ,dataset_name))
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, 'anomaly_score_plot.png')
        plt.savefig(plot_path)
        logging.info(f"Plot saved at: {plot_path}")



        #Save anomaly contributors
        list_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', 'preprocessed_data', dataset_name, 'list.txt'))
        with open(list_path, 'r') as f:
            signal_names = [line.strip() for line in f.readlines()]

        anomaly_contributors = {}
        for t in range(pred_labels.shape[0]):
            if pred_labels[t] == 1:
                contributing_indices = topk_indices[:, t]
                contributing_names = [signal_names[i] for i in contributing_indices if i < len(signal_names)]
                # store index since no datetime
                anomaly_contributors[t] = {"t": int(x_idx[t]), "signals": contributing_names}

        contrib_path = os.path.join(plot_dir, 'contributing_signals.json')
        with open(contrib_path, 'w') as f:
            json.dump(anomaly_contributors, f, indent=2)
        logging.info(f"Saved contributing signals to: {contrib_path}")

        contributing_signal_indices = np.unique(topk_indices)
        signal_score_sums = {int(idx): float(np.sum(test_scores[idx, :]))
                            for idx in contributing_signal_indices
                            if idx < test_scores.shape[0]}
        top_signal_indices = [idx for idx, _ in
                                sorted(signal_score_sums.items(), key=lambda x: x[1], reverse=True)[:10]]
        top_signal_names = [signal_names[i] for i in top_signal_indices]
        top_signal_scores = test_scores[top_signal_indices, :]


        # Heatmap columns by index instead of datetime 
        T_heat = test_scores.shape[1]  # number of timestamps
        x_index = np.arange(T_heat)

        df_heatmap = pd.DataFrame(data=top_signal_scores, index=top_signal_names, columns=x_index)
        # Color scaling and smoothing 
        H = df_heatmap.values
        vmin = 0.0                               # start color scale at 0
        vmax = float(np.nanmax(H))               # darkest color = true max score
        # Power normalization increases contrast for smaller values (gamma < 1)
        norm = mcolors.PowerNorm(gamma=0.5, vmin=vmin, vmax=vmax)

        plt.figure(figsize=(9, 4))        
        im = plt.imshow(
            H,
            aspect='auto',
            cmap='YlOrRd',
            norm=norm,                    
            interpolation='none'            
        )

        # Draw light horizontal separators between rows
        for y in range(1, len(df_heatmap.index)):
            plt.axhline(y - 0.5, color='gray', linewidth=0.5, alpha=0.4)


        # X ticks every 50,000 
        step = 50000 if T_heat >= 50000 else max(1, T_heat // 10)
        xtick_locs = np.arange(0, T_heat, step, dtype=int)
        plt.xticks(xtick_locs, [str(i) for i in xtick_locs], rotation=45)

        plt.yticks(np.arange(len(df_heatmap.index)), df_heatmap.index)
        plt.colorbar(label="Anomaly Score")
        plt.xlabel("Time")
        plt.ylabel("Signal")
        plt.tight_layout()

        plot_path = os.path.join(plot_dir, 'top_signals_heatmap.png')
        plt.savefig(plot_path)
        logging.info(f"Top_signals_heatmap saved at: {plot_path}")
        return {**info, **window_metrics}


    def get_save_path(self):
        if self.datestr is None:
            self.datestr = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        dataset   = self.env_config['dataset']
        model_name= self.env_config['model_type']
        model_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', 'trained_models', model_name, dataset, f"best_{self.datestr}.pt"))
        result_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', 'results', model_name, dataset, f"result_{self.datestr}.json"))
        Path(os.path.dirname(model_path)).mkdir(parents=True, exist_ok=True)
        Path(os.path.dirname(result_path)).mkdir(parents=True, exist_ok=True)
        return model_path, result_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-epoch', type=int, default=50)
    parser.add_argument('-batch', type=int, default=64)
    parser.add_argument('-dim', type=int, default=64)
    parser.add_argument('-slide_win', type=int, default=5)
    parser.add_argument('-eval_win', type=int, default=5)
    parser.add_argument('-slide_stride', type=int, default=5)
    parser.add_argument('-save_path_pattern', type=str, default='')
    parser.add_argument('-dataset', type=str, default='wadi')
    parser.add_argument('-device', type=str, default='cuda')
    parser.add_argument('-random_seed', type=int, default=42)
    parser.add_argument('-comment', type=str, default='')
    parser.add_argument('-out_layer_num', type=int, default=1)
    parser.add_argument('-out_layer_inter_dim', type=int, default=256)
    parser.add_argument('-decay', type=float, default=0.0)
    parser.add_argument('-val_ratio', type=float, default=0.2)
    parser.add_argument('-topk', type=int, default=10)
    parser.add_argument('-report', type=str, default='val')
    parser.add_argument('-load_model_path', type=str, default='')
    parser.add_argument('-model_type', type=str, default='GDN')
    parser.add_argument(
        '-train_file',
        type=str,
        default='',
        help='Optional train CSV filename under preprocessed_data/<dataset>/ or absolute path. Defaults to train.csv',
    )
    parser.add_argument(
        '-test_file',
        type=str,
        default='',
        help='Optional test CSV filename under preprocessed_data/<dataset>/ or absolute path. Defaults to test.csv',
    )
    parser.add_argument('-lr', type=float, default=0.001)
    parser.add_argument('-thresh_pct', type=float, default=95.0,
                        help='Percentile on normal window scores used as detection threshold')
    parser.add_argument('-score_topk', type=int, default=5,
                        help='Top-k aggregation used in evaluation (keep 5 to match your current logic)')
    parser.add_argument('-kernel_size', type=int, default=3)
    parser.add_argument('--conv-bn',     dest='conv_use_bn', action='store_true', help='Enable BN after Conv1d (default)')
    parser.add_argument('--no-conv-bn',  dest='conv_use_bn', action='store_false', help='Disable BN after Conv1d')
    parser.set_defaults(conv_use_bn=True)

    args = parser.parse_args()

    # Seed everything (CLI)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(args.random_seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)

    train_config = {
        'batch': args.batch,
        'epoch': args.epoch,
        'slide_win': args.slide_win,
        'eval_win': args.eval_win,
        'dim': args.dim,
        'slide_stride': args.slide_stride,
        'comment': args.comment,
        'seed': args.random_seed,
        'out_layer_num': args.out_layer_num,
        'out_layer_inter_dim': args.out_layer_inter_dim,
        'decay': args.decay,
        'val_ratio': args.val_ratio,
        'topk': args.topk,
        'lr': args.lr,
    }

    env_config = {
        'save_path': args.save_path_pattern,
        'dataset': args.dataset,
        'report': args.report,
        'device': args.device,
        'load_model_path': args.load_model_path,
        'model_type': args.model_type,
        'train_file': args.train_file,
        'test_file': args.test_file,
        'thresh_pct': float(args.thresh_pct),
        'score_topk': int(args.score_topk),
        'kernel_size': args.kernel_size,
        'conv_use_bn': args.conv_use_bn,
    }

    main = Main(train_config, env_config, debug=False)
    main.run()
