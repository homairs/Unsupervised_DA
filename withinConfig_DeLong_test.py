#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 14:24:08 2026

@author: hrashi4
"""

import os
import re
import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_RESULTS_PATH = "/Volumes/Rashidisabet/Homa/Glaucoma_prediction/4.DA_project/prediction/results/"
DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "best_models_per_experiment.yaml",
)


def compute_midrank(x):
    """Computes midranks for DeLong test."""
    x = np.asarray(x)
    sorted_idx = np.argsort(x)
    sorted_x = x[sorted_idx]
    n = len(x)

    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j

    out = np.empty(n, dtype=float)
    out[sorted_idx] = midranks
    return out


def fast_delong(predictions_sorted_transposed, n_positive):
    """
    Fast DeLong implementation.

    Parameters
    ----------
    predictions_sorted_transposed : array, shape (n_models, n_samples)
        Predictions sorted so that positive samples come first.
    n_positive : int
        Number of positive samples.

    Returns
    -------
    aucs : array
        AUCs for each model.
    covariance : array
        DeLong covariance matrix.
    """
    m = n_positive
    n = predictions_sorted_transposed.shape[1] - m

    positive_preds = predictions_sorted_transposed[:, :m]
    negative_preds = predictions_sorted_transposed[:, m:]

    k = predictions_sorted_transposed.shape[0]

    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))

    for r in range(k):
        tx[r, :] = compute_midrank(positive_preds[r, :])
        ty[r, :] = compute_midrank(negative_preds[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])

    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n

    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)

    covariance = sx / m + sy / n
    return aucs, covariance


def delong_roc_test(y_true, pred_1, pred_2):
    """
    Two-sided DeLong test comparing two correlated ROC AUCs.

    Parameters
    ----------
    y_true : array-like, shape (n_samples,)
        Binary labels, 0 or 1.
    pred_1 : array-like, shape (n_samples,)
        Predicted probabilities or scores from model 1.
    pred_2 : array-like, shape (n_samples,)
        Predicted probabilities or scores from model 2.

    Returns
    -------
    auc_1, auc_2, auc_diff, p_value
    """
    y_true = np.asarray(y_true).astype(int)
    pred_1 = np.asarray(pred_1)
    pred_2 = np.asarray(pred_2)

    if len(y_true) == 0:
        raise ValueError("DeLong test received 0 samples after merging the prediction files.")

    assert set(np.unique(y_true)).issubset({0, 1}), "y_true must be binary."
    assert len(y_true) == len(pred_1) == len(pred_2)

    class_counts = np.bincount(y_true, minlength=2)
    if class_counts[0] == 0 or class_counts[1] == 0:
        raise ValueError(
            "DeLong test requires both negative and positive samples. "
            f"Found class counts: 0 -> {class_counts[0]}, 1 -> {class_counts[1]}"
        )

    order = np.argsort(-y_true)
    y_sorted = y_true[order]
    preds_sorted = np.vstack((pred_1, pred_2))[:, order]

    n_positive = int(y_sorted.sum())
    aucs, covariance = fast_delong(preds_sorted, n_positive)

    auc_diff = aucs[0] - aucs[1]
    var = covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1]

    if var <= 0:
        p_value = np.nan
    else:
        z = auc_diff / np.sqrt(var)
        p_value = 2 * stats.norm.sf(abs(z))

    return aucs[0], aucs[1], auc_diff, p_value


def normalize_experiment_name(name):
    """Normalizes experiment names to match YAML keys."""
    normalized = re.sub(r"\s*-\s*", "-", str(name).strip())
    normalized = re.sub(r"\s+", "_", normalized)
    normalized = normalized.upper()
    return normalized.replace("RIMEONE-DL", "RIMONE-DL")


def load_experiment_config(config_path):
    """
    Loads a simple YAML mapping:

    EXPERIMENT_NAME:
      standard_dl: file.csv
      uda: file.csv
      ideal: file.csv
    """
    config = {}
    current_experiment = None

    with open(config_path, "r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n")
            stripped = line.strip()

            if not stripped or stripped.startswith("#"):
                continue

            if not line.startswith((" ", "\t")):
                if not stripped.endswith(":"):
                    raise ValueError(
                        f"Invalid top-level YAML entry at line {line_number}: {raw_line!r}"
                    )
                current_experiment = stripped[:-1].strip()
                config[current_experiment] = {}
                continue

            if current_experiment is None:
                raise ValueError(
                    f"Found nested YAML entry before an experiment name at line {line_number}."
                )

            key, separator, value = stripped.partition(":")
            if separator != ":":
                raise ValueError(
                    f"Invalid nested YAML entry at line {line_number}: {raw_line!r}"
                )

            config[current_experiment][key.strip()] = value.strip()

    required_fields = {"standard_dl", "uda", "ideal"}
    for experiment_name, experiment_config in config.items():
        missing_fields = required_fields.difference(experiment_config)
        if missing_fields:
            missing_fields_str = ", ".join(sorted(missing_fields))
            raise ValueError(
                f"Experiment '{experiment_name}' is missing YAML fields: {missing_fields_str}"
            )

    return config


def get_experiment_filenames(experiment_name, config_path):
    config = load_experiment_config(config_path)
    normalized_experiment = normalize_experiment_name(experiment_name)

    if normalized_experiment not in config:
        available_experiments = ", ".join(sorted(config))
        raise KeyError(
            f"Experiment '{experiment_name}' was not found in {config_path}. "
            f"Available experiments: {available_experiments}"
        )

    return config[normalized_experiment]


def get_DL_UDA_Ideal_results(path, dl_csvname, uda_csvname, idl_csvname):
    dl_df   = pd.read_csv(os.path.join(path, dl_csvname))
    dl_df["fileName"] = dl_df["img_path"].apply(lambda x: os.path.basename(str(x)))
    dl_df = dl_df.rename(columns={'class1_prob' : 'dl_class1_prob', 'label':'dl_label'})
    
    uda_df = pd.read_csv(os.path.join(path, uda_csvname))
    uda_df = uda_df.rename(columns={'class1_prob' : 'trgt_class1_prob'})
    
    idl_df   = pd.read_csv(os.path.join(path, idl_csvname))    
    idl_df["fileName"] = idl_df["img_path"].apply(lambda x: os.path.basename(str(x)))
    idl_df = idl_df.rename(columns={'class1_prob' : 'idl_class1_prob', 'label':'idl_label'})


    merged_df = (uda_df
                 .merge(dl_df, on="fileName", how="inner", validate="1:1")
                 .merge(idl_df, on="fileName", how="inner", validate="1:1"))

    if merged_df.empty:
        raise ValueError(
            "No overlapping samples were found across the selected Standard DL, UDA, "
            "and Ideal CSV files after matching on 'fileName'."
        )

    
    gt_label = merged_df['dl_label']
    dl_prob  = merged_df['dl_class1_prob']
    uda_prob = merged_df['trgt_class1_prob']
    idl_prob = merged_df['idl_class1_prob']

    label_diff = (
                  (merged_df["dl_label"] != merged_df["trgt_label"]) |
                  (merged_df["dl_label"] != merged_df["idl_label"]) |
                  (merged_df["trgt_label"] != merged_df["idl_label"])
                  )
    
    if label_diff.any():
        print("There is at least one difference in label column!")
    return dl_prob, uda_prob, idl_prob, gt_label





if __name__=="__main__": 
    path = '/Volumes/Rashidisabet/Homa/Glaucoma_prediction/4.DA_project/prediction/results/'
    config_path = '/Volumes/Rashidisabet/Homa/Glaucoma_prediction/4.DA_project/Code/DomainAdaptation_BMCV/best_models_per_experiment.yaml'

    experiment_name = input(
        "Insert the experiment name (e.g., UIC-RIMONE-DL, UIC-RIMEONE-DL, LAG-UIC, UIC-REFUGE): "
    )
    experiment_files = get_experiment_filenames(experiment_name, config_path)

    csvfname_dl = experiment_files["standard_dl"]
    csvfname_uda = experiment_files["uda"]
    csvfname_idl = experiment_files["ideal"]

    print("-" * 50)
    print(f"Experiment: {normalize_experiment_name(experiment_name)}")
    print(f"Standard DL file: {csvfname_dl}")
    print(f"UDA file: {csvfname_uda}")
    print(f"Ideal file: {csvfname_idl}")

    y_prob_standard_dl, y_prob_uda, y_prob_idl, y_test = get_DL_UDA_Ideal_results(
        path, csvfname_dl, csvfname_uda, csvfname_idl
    )
    
    #%%#  UDA vs Standard DL
    auc_dl, auc_uda, diff, p = delong_roc_test(y_true=y_test, pred_1=y_prob_standard_dl, pred_2=y_prob_uda)
    
    print('-'*50); print('------->>>>>>>> UDA vs Standard DL:\n')
    print(f"Standard DL AUC: {auc_dl:.3f}")
    print(f"UDA AUC: {auc_uda:.3f}")
    print(f"AUC difference: {diff:.3f}")
    print(f"DeLong p-value: {p:.4e}")
    
    #%%#  UDA vs Ideal
    auc_uda, auc_idl, diff, p = delong_roc_test(y_true=y_test, pred_1=y_prob_uda, pred_2=y_prob_idl)

    print('-'*50); print('------->>>>>>>> UDA vs Ideal:\n')    
    print(f"UDA AUC: {auc_uda:.3f}")
    print(f"Ideal AUC: {auc_idl:.3f}")
    print(f"AUC difference: {diff:.3f}")
    print(f"DeLong p-value: {p:.4e}")
    
    #%%#  DL vs Ideal
    auc_dl, auc_idl, diff, p = delong_roc_test(y_true=y_test, pred_1=y_prob_standard_dl, pred_2=y_prob_idl)
    
    print('-'*50); print('------->>>>>>>> DL vs Ideal:\n')
    print(f"Standard DL AUC: {auc_dl:.3f}")
    print(f"Ideal AUC: {auc_idl:.3f}")
    print(f"AUC difference: {diff:.3f}")
    print(f"DeLong p-value: {p:.4e}")
    
    
    
