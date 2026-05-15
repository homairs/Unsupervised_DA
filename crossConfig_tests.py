#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 14:26:07 2026

@author: hrashi4
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, roc_auc_score

from withinConfig_DeLong_test import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_RESULTS_PATH,
    get_experiment_filenames,
    load_experiment_config,
    normalize_experiment_name,
)


def _add_filename_column(df):
    """Ensures a shared filename key exists for merging result files."""
    if "fileName" in df.columns:
        out = df.copy()
        out["fileName"] = out["fileName"].astype(str)
        return out

    if "img_path" in df.columns:
        out = df.copy()
        out["fileName"] = out["img_path"].apply(lambda x: os.path.basename(str(x)))
        return out

    raise ValueError("Result file must contain either 'fileName' or 'img_path'.")


def _validate_binary_labels(y_true):
    y_true = np.asarray(y_true).astype(int)
    unique_labels = np.unique(y_true)
    if not set(unique_labels).issubset({0, 1}):
        raise ValueError(f"Labels must be binary. Found labels: {unique_labels}")
    if len(unique_labels) < 2:
        raise ValueError(
            "Both classes are required for these tests, but only one class is present."
        )
    return y_true


def load_paired_experiment_results(path, dl_csvname, uda_csvname, idl_csvname):
    """
    Loads and aligns the three result files for a single experiment.

    Returns
    -------
    y_true : ndarray
        Shared ground-truth labels after aligning on fileName.
    model_outputs : dict
        Per-model predictions and probabilities.
    """
    dl_df = _add_filename_column(pd.read_csv(os.path.join(path, dl_csvname)))
    dl_df = dl_df.rename(
        columns={
            "label": "dl_label",
            "pred": "dl_pred",
            "class1_prob": "dl_class1_prob",
        }
    )

    uda_df = _add_filename_column(pd.read_csv(os.path.join(path, uda_csvname)))
    uda_df = uda_df.rename(
        columns={
            "trgt_label": "uda_label",
            "trgt_pred": "uda_pred",
            "class1_prob": "uda_class1_prob",
        }
    )

    idl_df = _add_filename_column(pd.read_csv(os.path.join(path, idl_csvname)))
    idl_df = idl_df.rename(
        columns={
            "label": "idl_label",
            "pred": "idl_pred",
            "class1_prob": "idl_class1_prob",
        }
    )

    merged_df = (
        uda_df.merge(dl_df, on="fileName", how="inner", validate="1:1")
        .merge(idl_df, on="fileName", how="inner", validate="1:1")
    )

    if merged_df.empty:
        raise ValueError(
            "No overlapping samples were found across the selected Standard DL, UDA, "
            "and Ideal CSV files after matching on 'fileName'."
        )

    label_columns = ["dl_label", "uda_label", "idl_label"]
    if not all(col in merged_df.columns for col in label_columns):
        raise ValueError(
            f"Expected label columns {label_columns}, but found {list(merged_df.columns)}"
        )

    label_diff = (
        (merged_df["dl_label"] != merged_df["uda_label"])
        | (merged_df["dl_label"] != merged_df["idl_label"])
        | (merged_df["uda_label"] != merged_df["idl_label"])
    )
    if label_diff.any():
        raise ValueError(
            "At least one matched sample has inconsistent labels across the three files."
        )

    y_true = _validate_binary_labels(merged_df["dl_label"].to_numpy())

    model_outputs = {
        "standard_dl": {
            "pred": merged_df["dl_pred"].to_numpy().astype(int),
            "score": merged_df["dl_class1_prob"].to_numpy(dtype=float),
        },
        "uda": {
            "pred": merged_df["uda_pred"].to_numpy().astype(int),
            "score": merged_df["uda_class1_prob"].to_numpy(dtype=float),
        },
        "ideal": {
            "pred": merged_df["idl_pred"].to_numpy().astype(int),
            "score": merged_df["idl_class1_prob"].to_numpy(dtype=float),
        },
    }

    return y_true, model_outputs


def compute_model_metrics(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_score),
    }


def paired_bootstrap_difference(
    y_true,
    y_pred_1,
    y_pred_2,
    metric_func,
    n_bootstrap=2000,
    seed=42,
):
    """
    Paired bootstrap for a metric difference on shared samples.

    Resamples paired observations with replacement and recomputes the metric
    difference. This works for metrics like accuracy and AUC.
    """
    rng = np.random.default_rng(seed)

    y_true = np.asarray(y_true)
    y_pred_1 = np.asarray(y_pred_1)
    y_pred_2 = np.asarray(y_pred_2)

    if not (len(y_true) == len(y_pred_1) == len(y_pred_2)):
        raise ValueError("y_true, y_pred_1, and y_pred_2 must have the same length.")

    n = len(y_true)
    observed_diff = metric_func(y_true, y_pred_1) - metric_func(y_true, y_pred_2)
    diffs = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)

        try:
            m1 = metric_func(y_true[idx], y_pred_1[idx])
            m2 = metric_func(y_true[idx], y_pred_2[idx])
        except ValueError:
            # For example, ROC AUC is undefined if a bootstrap sample contains
            # only one class.
            continue

        diff = m1 - m2
        if np.isfinite(diff):
            diffs.append(diff)

    diffs = np.asarray(diffs, dtype=float)
    if diffs.size == 0:
        raise ValueError(
            "All bootstrap resamples were invalid for this metric. "
            "This can happen when the resamples do not contain both classes."
        )

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_value = min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))

    return {
        "observed_diff": observed_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "n_valid_bootstrap": diffs.size,
    }


def wilcoxon_correctness_test(y_true, y_pred_1, y_pred_2):
    """
    Wilcoxon signed-rank test on paired per-sample correctness indicators.

    This compares the correctness vectors of two models on the exact same
    matched samples. It is not an AUC test.
    """
    correctness_1 = (np.asarray(y_pred_1).astype(int) == np.asarray(y_true).astype(int)).astype(int)
    correctness_2 = (np.asarray(y_pred_2).astype(int) == np.asarray(y_true).astype(int)).astype(int)
    paired_diff = correctness_1 - correctness_2

    if np.all(paired_diff == 0):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "accuracy_diff": float(correctness_1.mean() - correctness_2.mean()),
            "n_nonzero_pairs": 0,
        }

    stat, p_value = wilcoxon(
        correctness_1,
        correctness_2,
        alternative="two-sided",
        zero_method="pratt",
        method="auto",
    )

    return {
        "statistic": float(stat),
        "p_value": float(p_value),
        "accuracy_diff": float(correctness_1.mean() - correctness_2.mean()),
        "n_nonzero_pairs": int(np.count_nonzero(paired_diff)),
    }


def compute_experiment_summary(path, experiment_name, experiment_files):
    y_true, model_outputs = load_paired_experiment_results(
        path,
        experiment_files["standard_dl"],
        experiment_files["uda"],
        experiment_files["ideal"],
    )

    metrics = {}
    for model_name in ["standard_dl", "uda", "ideal"]:
        metrics[model_name] = compute_model_metrics(
            y_true,
            model_outputs[model_name]["pred"],
            model_outputs[model_name]["score"],
        )

    paired_bootstrap_results = {}
    for model_1_key, model_2_key, pair_name in [
        ("uda", "standard_dl", "uda_vs_standard_dl"),
        ("ideal", "uda", "ideal_vs_uda"),
        ("ideal", "standard_dl", "ideal_vs_standard_dl"),
    ]:
        paired_bootstrap_results[pair_name] = {
            "accuracy": paired_bootstrap_difference(
                y_true=y_true,
                y_pred_1=model_outputs[model_1_key]["pred"],
                y_pred_2=model_outputs[model_2_key]["pred"],
                metric_func=accuracy_score,
            ),
            "auc": paired_bootstrap_difference(
                y_true=y_true,
                y_pred_1=model_outputs[model_1_key]["score"],
                y_pred_2=model_outputs[model_2_key]["score"],
                metric_func=roc_auc_score,
            ),
            "wilcoxon_correctness": wilcoxon_correctness_test(
                y_true,
                model_outputs[model_1_key]["pred"],
                model_outputs[model_2_key]["pred"],
            ),
        }

    return {
        "experiment": normalize_experiment_name(experiment_name),
        "n_samples": len(y_true),
        "metrics": metrics,
        "paired_bootstrap": paired_bootstrap_results,
    }


def build_results_tables(experiment_summaries):
    metrics_rows = []
    bootstrap_rows = []

    for summary in experiment_summaries:
        metrics_row = {
            "experiment": summary["experiment"],
            "n_samples": summary["n_samples"],
            "standard_dl_accuracy": summary["metrics"]["standard_dl"]["accuracy"],
            "standard_dl_auc": summary["metrics"]["standard_dl"]["auc"],
            "uda_accuracy": summary["metrics"]["uda"]["accuracy"],
            "uda_auc": summary["metrics"]["uda"]["auc"],
            "ideal_accuracy": summary["metrics"]["ideal"]["accuracy"],
            "ideal_auc": summary["metrics"]["ideal"]["auc"],
        }
        metrics_rows.append(metrics_row)

        for pair_name, pair_results in summary["paired_bootstrap"].items():
            bootstrap_rows.append(
                {
                    "experiment": summary["experiment"],
                    "comparison": pair_name,
                    "n_samples": summary["n_samples"],
                    "accuracy_observed_diff": pair_results["accuracy"]["observed_diff"],
                    "accuracy_ci_low": pair_results["accuracy"]["ci_low"],
                    "accuracy_ci_high": pair_results["accuracy"]["ci_high"],
                    "accuracy_p_value": pair_results["accuracy"]["p_value"],
                    "accuracy_n_valid_bootstrap": pair_results["accuracy"]["n_valid_bootstrap"],
                    "auc_observed_diff": pair_results["auc"]["observed_diff"],
                    "auc_ci_low": pair_results["auc"]["ci_low"],
                    "auc_ci_high": pair_results["auc"]["ci_high"],
                    "auc_p_value": pair_results["auc"]["p_value"],
                    "auc_n_valid_bootstrap": pair_results["auc"]["n_valid_bootstrap"],
                    "within_config_wilcoxon_p_value": pair_results["wilcoxon_correctness"]["p_value"],
                }
            )

    return pd.DataFrame(metrics_rows), pd.DataFrame(bootstrap_rows)


def run_across_configuration_wilcoxon(metrics_df):
    comparisons = [
        ("uda", "standard_dl", "UDA vs Standard DL"),
        ("ideal", "uda", "Ideal vs UDA"),
        ("ideal", "standard_dl", "Ideal vs Standard DL"),
    ]
    metric_names = ["accuracy", "auc"]
    results = []

    for model_1_key, model_2_key, comparison_label in comparisons:
        for metric_name in metric_names:
            values_1 = metrics_df[f"{model_1_key}_{metric_name}"].to_numpy(dtype=float)
            values_2 = metrics_df[f"{model_2_key}_{metric_name}"].to_numpy(dtype=float)
            paired_diff = values_1 - values_2

            if np.allclose(paired_diff, 0):
                statistic = 0.0
                p_value = 1.0
                n_nonzero_configs = 0
            else:
                statistic, p_value = wilcoxon(
                    values_1,
                    values_2,
                    alternative="two-sided",
                    zero_method="pratt",
                    method="auto",
                )
                statistic = float(statistic)
                p_value = float(p_value)
                n_nonzero_configs = int(np.count_nonzero(paired_diff))

            results.append(
                {
                    "comparison": comparison_label,
                    "metric": metric_name,
                    "mean_diff": float(np.mean(paired_diff)),
                    "median_diff": float(np.median(paired_diff)),
                    "q1_diff": float(np.percentile(paired_diff, 25)),
                    "q3_diff": float(np.percentile(paired_diff, 75)),
                    "iqr_diff": float(np.percentile(paired_diff, 75) - np.percentile(paired_diff, 25)),
                    "wilcoxon_statistic": statistic,
                    "p_value": p_value,
                    "n_configurations": int(len(paired_diff)),
                    "n_nonzero_config_diffs": n_nonzero_configs,
                }
            )

    return pd.DataFrame(results)


def print_across_configuration_summary(wilcoxon_df):
    print("-" * 50)
    print("Across-configuration Wilcoxon summary:\n")

    for _, row in wilcoxon_df.iterrows():
        print(f"{row['comparison']} | {row['metric']}")
        print(f"Mean difference: {row['mean_diff']:.2f}")
        print(f"Median difference: {row['median_diff']:.2f}")
        print(
            f"IQR: {row['iqr_diff']:.2f} "
            f"(Q1={row['q1_diff']:.2f}, Q3={row['q3_diff']:.2f})"
        )
        print(f"Wilcoxon statistic: {row['wilcoxon_statistic']:.2f}")
        print(f"p-value: {row['p_value']:.4f}")
        print(f"Configurations: {int(row['n_configurations'])}")
        print(f"Non-zero configuration differences: {int(row['n_nonzero_config_diffs'])}")
        print("-" * 25)


def print_per_configuration_bootstrap_summary(bootstrap_df):
    print("-" * 50)
    print("Per-configuration paired bootstrap summary:\n")

    for comparison in [
        "uda_vs_standard_dl",
        "ideal_vs_uda",
        "ideal_vs_standard_dl",
    ]:
        print(f"{comparison}:")
        subset = bootstrap_df.loc[bootstrap_df["comparison"] == comparison].copy()
        subset = subset.sort_values("experiment")

        for _, row in subset.iterrows():
            print(
                f"{row['experiment']}: "
                f"acc diff={row['accuracy_observed_diff']:.2f}, "
                f"acc 95% CI=[{row['accuracy_ci_low']:.2f}, {row['accuracy_ci_high']:.2f}], "
                f"acc p={row['accuracy_p_value']:.4f}, "
                f"auc diff={row['auc_observed_diff']:.2f}, "
                f"auc 95% CI=[{row['auc_ci_low']:.2f}, {row['auc_ci_high']:.2f}], "
                f"auc p={row['auc_p_value']:.4f}"
            )
        print("-" * 25)


if __name__ == "__main__":
    path = '/Volumes/Rashidisabet/Homa/Glaucoma_prediction/4.DA_project/prediction/results/'
    config_path = '/Volumes/Rashidisabet/Homa/Glaucoma_prediction/4.DA_project/Code/DomainAdaptation_BMCV/best_models_per_experiment.yaml'

    config = load_experiment_config(config_path)

    experiment_summaries = []
    for experiment_name, experiment_files in config.items():
        print("-" * 50)
        print(f"Processing experiment: {normalize_experiment_name(experiment_name)}")
        print(f"Standard DL file: {experiment_files['standard_dl']}")
        print(f"UDA file: {experiment_files['uda']}")
        print(f"Ideal file: {experiment_files['ideal']}")

        experiment_summaries.append(
            compute_experiment_summary(path, experiment_name, experiment_files)
        )

    metrics_df, bootstrap_df = build_results_tables(experiment_summaries)
    wilcoxon_df = run_across_configuration_wilcoxon(metrics_df)

    print_per_configuration_bootstrap_summary(bootstrap_df)
    print_across_configuration_summary(wilcoxon_df)
    
    
    
    
