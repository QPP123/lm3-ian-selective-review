"""Unmodified computational functions extracted from current-authority R21A/R22A. No historical orchestration is executed."""

from __future__ import annotations

import math

from typing import Any

import numpy as np

import pandas as pd

from scipy.stats import rankdata


# Source: archived r21a_analysis.py

def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")

def roc_auc_manual(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    score = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy(dtype=float)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

def average_precision_manual(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    score = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y[order]
    score_sorted = score[order]
    distinct_end = np.where(np.diff(score_sorted) != 0)[0]
    threshold_end = np.r_[distinct_end, len(score_sorted) - 1]
    cumulative_tp = np.cumsum(y_sorted)[threshold_end].astype(float)
    cumulative_fp = 1 + threshold_end.astype(float) - cumulative_tp
    precision = cumulative_tp / (cumulative_tp + cumulative_fp)
    recall = cumulative_tp / n_pos
    previous = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - previous) * precision))

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None = None) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=bool)
    pred = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(y & pred))
    fn = int(np.sum(y & ~pred))
    tn = int(np.sum(~y & ~pred))
    fp = int(np.sum(~y & pred))
    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    values: dict[str, Any] = {
        "TP": tp,
        "FN": fn,
        "TN": tn,
        "FP": fp,
        "accuracy": safe_div(tp + tn, len(y)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (
            (sensitivity + specificity) / 2.0
            if math.isfinite(sensitivity) and math.isfinite(specificity)
            else float("nan")
        ),
        "PPV": safe_div(tp, tp + fp),
        "NPV": safe_div(tn, tn + fn),
    }
    if scores is not None:
        values["AUROC"] = roc_auc_manual(y.astype(int), np.asarray(scores, dtype=float))
        values["AUPRC"] = average_precision_manual(y.astype(int), np.asarray(scores, dtype=float))
    return values

def choose_threshold(training: pd.DataFrame) -> dict[str, Any]:
    if training.empty:
        raise RuntimeError("Threshold training population is empty")
    distances = training["raw_predicted_minimum_distance_mm"].to_numpy(dtype=float)
    y = training["reference_contact"].eq("Yes").to_numpy(dtype=bool)
    candidates = np.sort(np.unique(distances))
    rows: list[dict[str, Any]] = []
    for threshold in candidates:
        metrics = classification_metrics(y, distances <= threshold)
        rows.append({"threshold_mm": float(threshold), **metrics})
    qualifying = [r for r in rows if math.isfinite(r["sensitivity"]) and r["sensitivity"] >= 0.90]
    if not qualifying:
        raise RuntimeError("No threshold candidate reaches 0.90 source sensitivity")
    selected = sorted(qualifying, key=lambda r: (-r["specificity"], r["threshold_mm"]))[0]
    return {
        "threshold_mm": selected["threshold_mm"],
        "training_total_finite": int(len(training)),
        "training_contact_yes": int(y.sum()),
        "training_contact_no": int((~y).sum()),
        "candidate_unique_threshold_count": int(len(candidates)),
        "qualifying_candidate_count": int(len(qualifying)),
        "selected_training_metrics": {k: selected[k] for k in ["TP", "FN", "TN", "FP", "accuracy", "sensitivity", "specificity", "balanced_accuracy", "PPV", "NPV"]},
    }

def quantile_linear(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q, method="linear"))


# Source: archived r22a_analysis.py

def safe_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        return float("nan")
    if np.var(x) <= 0 or np.var(y) <= 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.var(x) <= 0 or np.var(y) <= 0:
        return float("nan")
    return safe_correlation(rankdata(x), rankdata(y))

def icc_2_1(reference: np.ndarray, prediction: np.ndarray) -> float:
    """ICC(A,1) = ICC(2,1): two-way random, absolute agreement, single measure."""
    ratings = np.column_stack([reference, prediction]).astype(float)
    if ratings.ndim != 2 or ratings.shape[1] != 2 or not np.all(np.isfinite(ratings)):
        return float("nan")
    n, k = ratings.shape
    if n < 2:
        return float("nan")
    grand = float(np.mean(ratings))
    row_means = np.mean(ratings, axis=1)
    col_means = np.mean(ratings, axis=0)
    ss_rows = k * float(np.sum((row_means - grand) ** 2))
    ss_cols = n * float(np.sum((col_means - grand) ** 2))
    residual = ratings - row_means[:, None] - col_means[None, :] + grand
    ss_error = float(np.sum(residual**2))
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    if not np.isfinite(denominator) or abs(denominator) <= np.finfo(float).eps:
        return float("nan")
    return float((ms_rows - ms_error) / denominator)

def lin_ccc(reference: np.ndarray, prediction: np.ndarray) -> tuple[float, float, float]:
    if len(reference) < 2 or not np.all(np.isfinite(reference)) or not np.all(np.isfinite(prediction)):
        return float("nan"), float("nan"), float("nan")
    mean_r = float(np.mean(reference))
    mean_p = float(np.mean(prediction))
    var_r = float(np.mean((reference - mean_r) ** 2))
    var_p = float(np.mean((prediction - mean_p) ** 2))
    cov = float(np.mean((reference - mean_r) * (prediction - mean_p)))
    denominator = var_r + var_p + (mean_r - mean_p) ** 2
    if denominator <= np.finfo(float).eps:
        return float("nan"), float("nan"), float("nan")
    ccc = 2.0 * cov / denominator
    pearson = safe_correlation(reference, prediction)
    bias_correction = ccc / pearson if np.isfinite(pearson) and abs(pearson) > np.finfo(float).eps else float("nan")
    return float(ccc), float(pearson), float(bias_correction)

def proportional_bias_slope(reference: np.ndarray, prediction: np.ndarray) -> float:
    pair_mean = (reference + prediction) / 2.0
    difference = prediction - reference
    centered = pair_mean - float(np.mean(pair_mean))
    denominator = float(np.sum(centered**2))
    if denominator <= np.finfo(float).eps:
        return float("nan")
    return float(np.sum(centered * (difference - float(np.mean(difference)))) / denominator)

def agreement_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    error = prediction - reference
    absolute_error = np.abs(error)
    bias = float(np.mean(error))
    error_sd = float(np.std(error, ddof=1)) if len(error) > 1 else float("nan")
    ccc, pearson_precision, ccc_bias_correction = lin_ccc(reference, prediction)
    return {
        "mae_mm": float(np.mean(absolute_error)),
        "rmse_mm": float(np.sqrt(np.mean(error**2))),
        "median_absolute_error_mm": float(np.median(absolute_error)),
        "p90_absolute_error_mm": float(np.quantile(absolute_error, 0.90, method="linear")),
        "maximum_absolute_error_mm": float(np.max(absolute_error)),
        "absolute_error_gt_1mm_count": int(np.sum(absolute_error > 1.0)),
        "absolute_error_gt_1mm_proportion": float(np.mean(absolute_error > 1.0)),
        "absolute_error_gt_2mm_count": int(np.sum(absolute_error > 2.0)),
        "absolute_error_gt_2mm_proportion": float(np.mean(absolute_error > 2.0)),
        "mean_error_mm": bias,
        "median_error_mm": float(np.median(error)),
        "error_sd_mm": error_sd,
        "bland_altman_lower_loa_mm": bias - 1.96 * error_sd,
        "bland_altman_upper_loa_mm": bias + 1.96 * error_sd,
        "proportional_bias_slope": proportional_bias_slope(reference, prediction),
        "pearson_correlation": safe_correlation(reference, prediction),
        "spearman_correlation": spearman_correlation(reference, prediction),
        "icc_2_1": icc_2_1(reference, prediction),
        "lin_ccc": ccc,
        "lin_pearson_precision_component": pearson_precision,
        "lin_bias_correction_component": ccc_bias_correction,
    }
