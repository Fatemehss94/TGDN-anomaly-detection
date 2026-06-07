from util.data import *
import numpy as np
from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score, confusion_matrix
import pandas as pd

def get_topk_feature_aggregate_scores(total_err_scores, topk=5):
    """
    Aggregate feature-wise temporal errors into one timestamp score by summing
    the top-k feature errors at each timestamp.

    Args:
        total_err_scores: np.ndarray with shape [F, T]
        topk: number of highest-error features to keep per timestamp

    Returns:
        timestamp_scores: np.ndarray with shape [T]
        topk_indices: np.ndarray with shape [K, T]
    """
    total_err_scores = np.asarray(total_err_scores, dtype=np.float64)
    if total_err_scores.ndim != 2:
        raise ValueError(f"total_err_scores must have shape [F, T], got {total_err_scores.shape}")

    total_features = total_err_scores.shape[0]
    topk = min(max(1, int(topk)), total_features)

    topk_indices = np.argpartition(total_err_scores, total_features - topk, axis=0)[-topk:]
    timestamp_scores = np.sum(np.take_along_axis(total_err_scores, topk_indices, axis=0), axis=0)
    return timestamp_scores, topk_indices


def get_full_err_scores(test_result, val_result):
    np_test_result = np.array(test_result)
    np_val_result = np.array(val_result)

    all_scores =  None
    all_normals = None
    feature_num = np_test_result.shape[-1]

    labels = np_test_result[2, :, 0].tolist()

    for i in range(feature_num):
        test_re_list = np_test_result[:2,:,i] 
        val_re_list = np_val_result[:2,:,i]

        scores = get_err_scores(test_re_list, val_re_list)       # shape: [T] 
        normal_dist = get_err_scores(val_re_list, val_re_list)

        if all_scores is None:
            all_scores = scores
            all_normals = normal_dist
        else:
            all_scores = np.vstack((
                all_scores,
                scores
            ))                           # shape: [F, T] 
            all_normals = np.vstack((
                all_normals,
                normal_dist
            ))

    return all_scores, all_normals





def get_err_scores(test_res, val_res):
    test_predict, test_gt = test_res
    val_predict, val_gt = val_res

    n_err_mid, n_err_iqr = get_err_median_and_iqr(test_predict, test_gt)

    test_delta = np.abs(np.subtract(
                        np.array(test_predict).astype(np.float64), 
                        np.array(test_gt).astype(np.float64)
                    ))
    epsilon=1e-2

    err_scores = (test_delta - n_err_mid) / ( np.abs(n_err_iqr) +epsilon)

    smoothed_err_scores = np.zeros(err_scores.shape)
    before_num = 3
    for i in range(before_num, len(err_scores)):
        smoothed_err_scores[i] = np.mean(err_scores[i-before_num:i+1])

    
    return smoothed_err_scores



def get_loss(predict, gt):
    return eval_mseloss(predict, gt)

def get_f1_scores(total_err_scores, gt_labels, topk=1):
    print('total_err_scores', total_err_scores.shape)
    total_features = total_err_scores.shape[0]

    # topk_indices = np.argpartition(total_err_scores, range(total_features-1-topk, total_features-1), axis=0)[-topk-1:-1]
    topk_indices = np.argpartition(total_err_scores, range(total_features-topk-1, total_features), axis=0)[-topk:]
    
    topk_indices = np.transpose(topk_indices)

    total_topk_err_scores = []
    topk_err_score_map=[]
 

    for i, indexs in enumerate(topk_indices):
       
        sum_score = sum( score for k, score in enumerate(sorted([total_err_scores[index, i] for j, index in enumerate(indexs)])) )

        total_topk_err_scores.append(sum_score)

    final_topk_fmeas = eval_scores(total_topk_err_scores, gt_labels, 400)

    return final_topk_fmeas





def aggregate_scores_per_window(total_err_scores: np.ndarray, eval_win: int, score_topk: int = 5) -> np.ndarray:
    """
    total_err_scores: [F, T] error matrix (F = #features, T = #timestamps)
    Behavior:
      - For each timestamp: select top-k features (highest error) and SUM them -> 1D timestamp score
      - For each eval_win window (length W): take the MEAN of those timestamp scores -> window score
    Returns:
      window_scores: [T - W + 1]
    """
    total_err_scores = np.asarray(total_err_scores, dtype=np.float64)
    if total_err_scores.ndim != 2:
        raise ValueError(f"total_err_scores must have shape [F, T], got {total_err_scores.shape}")

    F, T = total_err_scores.shape
    W = int(eval_win)
    if W > T:
        raise ValueError(f"eval_win ({W}) cannot exceed number of timesteps ({T}).")

    timestamp_scores, _ = get_topk_feature_aggregate_scores(total_err_scores, topk=score_topk)

    # Mean over windows 
    csum = np.cumsum(np.insert(timestamp_scores, 0, 0.0))
    window_scores = (csum[W:] - csum[:-W]) / W   # [T - W + 1]

    return window_scores


def aggregate_final_scores_per_window(
    total_err_scores,
    eval_win,
    score_topk=5,
):
    """
    Build the prediction-error timestamp score first, then average it over each window.
    """
    final_scores, _ = get_topk_feature_aggregate_scores(total_err_scores, topk=score_topk)

    W = int(eval_win)
    if W > final_scores.shape[0]:
        raise ValueError(f"eval_win ({W}) cannot exceed number of timesteps ({final_scores.shape[0]}).")

    csum = np.cumsum(np.insert(final_scores, 0, 0.0))
    window_scores = (csum[W:] - csum[:-W]) / W
    return window_scores, final_scores




def get_window_labels(gt_labels, eval_win):
    window_labels = []
    for i in range(len(gt_labels) - eval_win + 1):
        window_labels.append(int(np.any(gt_labels[i:i + eval_win])))
    return window_labels

















def get_best_performance_data(
    total_err_scores,
    gt_labels,
    topk=5,
):
    final_scores, topk_indices = get_topk_feature_aggregate_scores(total_err_scores, topk=topk)

    final_topk_fmeas, thresholds = eval_scores(final_scores, gt_labels, 400, return_thresold=True)
    th_i = final_topk_fmeas.index(max(final_topk_fmeas))
    threshold = thresholds[th_i]

    pred_labels = (final_scores > threshold).astype(int)
    gt_labels = np.array(gt_labels).astype(int)

    pre = precision_score(gt_labels, pred_labels)
    rec = recall_score(gt_labels, pred_labels)
    f1 = max(final_topk_fmeas)
    auc = roc_auc_score(gt_labels, final_scores)

    tp = np.sum((pred_labels == 1) & (gt_labels == 1))
    tn = np.sum((pred_labels == 0) & (gt_labels == 0))
    fp = np.sum((pred_labels == 1) & (gt_labels == 0))
    fn = np.sum((pred_labels == 0) & (gt_labels == 1))

    results_df = pd.DataFrame({
        'score': final_scores,
        'pred': pred_labels,
        'gt': gt_labels,
    })


    return {
        'f1_score': f1,
        'precision': pre,
        'recall': rec,
        'auc': auc,
        'threshold': threshold,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'topk_indices': topk_indices,
        'pred_labels': pred_labels,
        'final_scores': final_scores,
    }  


def get_val_performance_data(
    total_err_scores,
    normal_scores,
    gt_labels,
    *,
    score_topk: int = 5,
    thresh_pct: float = 95.0,
):
    """
    Timestamp-level evaluation.
    - score_topk: pick top-K per timestamp (on both test and normal scores)
    - thresh_pct: percentile of normal top-K scores to use as threshold
    """
    # --- TEST: top-K per timestamp, then sum ---
    final_scores, topk_idx_test = get_topk_feature_aggregate_scores(total_err_scores, topk=score_topk)

    # --- NORMAL: same pipeline, then percentile threshold ---
    normal_final_scores, normal_topk_indices = get_topk_feature_aggregate_scores(normal_scores, topk=score_topk)

    threshold = np.percentile(normal_final_scores, float(thresh_pct))

    # predictions + metrics
    pred_labels = (final_scores > threshold).astype(int)
    gt_labels = np.asarray(gt_labels, dtype=int)

    pre = precision_score(gt_labels, pred_labels, zero_division=0)
    rec = recall_score(gt_labels, pred_labels, zero_division=0)
    f1  = f1_score(gt_labels, pred_labels, zero_division=0)
    auc = roc_auc_score(gt_labels, final_scores)

    tp = int(np.sum((pred_labels == 1) & (gt_labels == 1)))
    tn = int(np.sum((pred_labels == 0) & (gt_labels == 0)))
    fp = int(np.sum((pred_labels == 1) & (gt_labels == 0)))
    fn = int(np.sum((pred_labels == 0) & (gt_labels == 1)))

    return {
        "f1_score": f1,
        "precision": pre,
        "recall": rec,
        "auc": auc,
        "threshold": float(threshold),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "final_scores": final_scores,
        "normal_final_scores": normal_final_scores,
    }
