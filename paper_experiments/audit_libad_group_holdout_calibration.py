#!/usr/bin/env python
"""Audit frozen LIBAD directory-holdout scores for branch and calibration shift.

This is a post-hoc descriptive audit. It does not train, infer, or change the
frozen group-holdout experiment. The held-out-normal recalibration output is a
diagnostic counterfactual only and must not be reported as test performance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_json(path: Path, value):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty table: " + str(path))
    fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def verify_stage_receipt(folder: Path, expected_signature: str):
    """Check a frozen stage receipt and every file digest it records."""
    receipt = read_json(folder / "complete.json")
    if receipt.get("signature") != expected_signature:
        raise ValueError("Frozen stage signature mismatch: " + str(folder))
    recorded = receipt.get("files")
    if not isinstance(recorded, dict):
        raise ValueError("Frozen stage receipt has no file inventory: " + str(folder))
    actual_names = {str(path.relative_to(folder)).replace("\\", "/")
                    for path in folder.rglob("*") if path.is_file() and path.name != "complete.json"}
    if actual_names != set(recorded):
        raise ValueError("Frozen stage file inventory changed: " + str(folder))
    for name, expected_hash in recorded.items():
        actual_hash = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("Frozen stage file hash mismatch: " + str(folder / name))
    return receipt


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def robust_parameters(values):
    values = np.asarray(values, dtype=np.float64)
    center = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75], method="linear")
    mad = float(np.median(np.abs(values - center)))
    scale = max(1.4826 * mad, float(q75 - q25) / 1.349)
    fallback = "none"
    if scale <= 1e-12:
        scale = float(values.std(ddof=0))
        fallback = "population_std"
    if scale <= 1e-12:
        scale = 1.0
        fallback = "constant_scale_one"
    return {"center": center, "scale": scale, "fallback": fallback}


def scores_metrics(labels, scores, threshold):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid labels/scores")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("Each fold must contain normal and anomaly examples")
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    at_threshold = scores >= float(threshold)
    normal = labels == 0
    anomaly = labels == 1
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "fpr95": float(fpr[np.flatnonzero(tpr >= 0.95)[0]]),
        "fixed_fpr": float(np.mean(at_threshold[normal])),
        "fixed_recall": float(np.mean(at_threshold[anomaly])),
        "threshold": float(threshold),
    }


def quantile_pack(values):
    q = np.quantile(np.asarray(values, dtype=np.float64),
                    [0.10, 0.25, 0.50, 0.75, 0.90], method="linear")
    return {"p10": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p90": float(q[4])}


def load_feature_moments(source_run: Path, expected_plan_id: str):
    """Cache per-entity raw token moments for the three input feature streams."""
    source_plan = read_json(source_run / "plan.json")
    if source_plan.get("plan_id") != expected_plan_id:
        raise ValueError("Primary source plan differs from group-holdout provenance")
    paths = source_plan["paths"]
    inventory = {}
    roots = ((Path(paths["normal_cache"]), ("train", "val")),
             (Path(paths["test_cache"]), ("test",)))
    for root, parts in roots:
        index = read_json(root / "index.json")
        for part in parts:
            records = index["rows"][part] if isinstance(index.get("rows"), dict) else index["rows"]
            for row_id, record in enumerate(records):
                key = record["sample_key"]
                if key in inventory:
                    raise ValueError("Duplicate source-cache entity: " + key)
                inventory[key] = {"root": root, "part": part, "row": row_id,
                                  "source": record["source"], "class_name": record["class_name"]}
    if len(inventory) != 744 or sum(v["source"] == "normal" for v in inventory.values()) != 361:
        raise ValueError("Expected the frozen source cache with 744 entities and 361 normals")

    arrays = {}
    moments = {}
    for key, item in inventory.items():
        if item["source"] != "normal":
            continue
        part_key = (str(item["root"]), item["part"])
        if part_key not in arrays:
            arrays[part_key] = {mod: np.load(item["root"] / f"{item['part']}_{mod}.npy",
                                                mmap_mode="r", allow_pickle=False)
                                for mod in ("vis_a", "vis_b", "xray_l")}
        moments[key] = {}
        for mod, array in arrays[part_key].items():
            tokens = np.asarray(array[item["row"]], dtype=np.float64)
            moments[key][mod] = (tokens.mean(axis=0), np.square(tokens).mean(axis=0))
    return inventory, moments


def normalized_feature_row(fold_name, stream, partition, keys, stat_mean, stat_std, moments):
    if not keys:
        raise ValueError(f"No normal entities in {fold_name}/{partition}/{stream}")
    means, seconds = [], []
    for key in keys:
        mean, second = moments[key][stream]
        means.append(mean)
        seconds.append(second)
    raw_mean = np.mean(np.stack(means), axis=0)
    raw_second = np.mean(np.stack(seconds), axis=0)
    normalized_mean = (raw_mean - stat_mean) / stat_std
    normalized_var = np.maximum(raw_second - np.square(raw_mean), 0.0) / np.square(stat_std)
    normalized_std = np.sqrt(normalized_var)
    abs_mean = np.abs(normalized_mean)
    return {
        "fold": fold_name, "feature_stream": stream, "partition": partition,
        "normal_entities": len(keys),
        "normalized_channel_mean_abs_avg": float(abs_mean.mean()),
        "normalized_channel_mean_rms": float(np.sqrt(np.square(normalized_mean).mean())),
        "normalized_channel_mean_abs_p90": float(np.quantile(abs_mean, 0.90)),
        "normalized_channel_std_avg": float(normalized_std.mean()),
        "normalized_channel_std_p10": float(np.quantile(normalized_std, 0.10)),
        "normalized_channel_std_p90": float(np.quantile(normalized_std, 0.90)),
    }


def mean_sd(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "n_folds": int(len(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True,
                        help="Completed group_holdout_v1 directory")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output directory for this read-only audit")
    parser.add_argument("--server-run", action="store_true", required=True)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    output = args.output.resolve()
    if run_root == output or run_root in output.parents or output in run_root.parents:
        raise ValueError("Audit output must be separate from the source run")
    required = [run_root / "complete.json", run_root / "plan.json",
                run_root / "calibration_barrier.json", run_root / "per_fold_metrics.csv"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete group-holdout run: " + ", ".join(missing))
    receipt = read_json(run_root / "complete.json")
    barrier = read_json(run_root / "calibration_barrier.json")
    plan = read_json(run_root / "plan.json")
    if receipt.get("status") != "complete" or len(plan.get("folds", [])) != 11:
        raise ValueError("Expected a completed 11-fold group-holdout run")
    if receipt.get("plan_id") != plan.get("plan_id") or barrier.get("plan_id") != plan.get("plan_id"):
        raise ValueError("Run, plan, and calibration barrier identities differ")
    if not barrier.get("all_folds_fitted") or barrier.get("test_scored_before_barrier"):
        raise ValueError("Calibration freeze barrier is invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output exists and is nonempty; preserve it: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    source_run = Path(plan["source_run"]).resolve()
    if source_run == output or source_run in output.parents or output in source_run.parents:
        raise ValueError("Audit output must also be separate from the primary source run")
    source_plan_path = source_run / "plan.json"
    source_plan_hash = hashlib.sha256(source_plan_path.read_bytes()).hexdigest()
    if source_plan_hash != plan.get("source_plan_sha256"):
        raise ValueError("Primary source plan hash differs from frozen holdout provenance")

    fold_rows = []
    shift_rows = []
    group_rows = []
    counterfactual_rows = []
    calibration_rows = []
    feature_rows = []
    expected_folds = {fold["fold"] for fold in plan["folds"]}
    if set(barrier.get("fit_receipts", {})) != expected_folds:
        raise ValueError("Freeze barrier does not contain all 11 folds")
    inventory, feature_moments = load_feature_moments(source_run, plan["source_plan_id"])

    for fold in plan["folds"]:
        name = fold["fold"]
        fit_dir = run_root / "fits" / name
        score_dir = run_root / "scores" / name
        paths = [fit_dir / "calibration.json", fit_dir / "val_scores.npz",
                 fit_dir / "complete.json", score_dir / "test_scores.npz",
                 score_dir / "sample_scores.json", score_dir / "complete.json"]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing frozen fold artifact(s): " + ", ".join(missing))
        verify_stage_receipt(
            fit_dir, fingerprint({"plan_id": plan["plan_id"], "fold": name, "stage": "fit"}))
        if hashlib.sha256((fit_dir / "complete.json").read_bytes()).hexdigest() != barrier["fit_receipts"][name]:
            raise ValueError("Fit receipt differs from calibration barrier: " + name)
        if hashlib.sha256((fit_dir / "calibration.json").read_bytes()).hexdigest() != barrier.get(
                "calibration_sha256", {}).get(name):
            raise ValueError("Calibration differs from frozen barrier: " + name)
        score_receipt = verify_stage_receipt(
            score_dir, fingerprint({"plan_id": plan["plan_id"], "fold": name, "stage": "score"}))
        if score_receipt.get("test_scored") is not True:
            raise ValueError("Fold score receipt is not complete: " + name)
        cal = read_json(fit_dir / "calibration.json")
        samples = read_json(score_dir / "sample_scores.json")
        with np.load(fit_dir / "val_scores.npz", allow_pickle=False) as val_data:
            val_d = np.asarray(val_data["dacore"], dtype=np.float64)
            val_x = np.asarray(val_data["xvis"], dtype=np.float64)
        with np.load(score_dir / "test_scores.npz", allow_pickle=False) as test_data:
            test_d = np.asarray(test_data["dacore"], dtype=np.float64)
            test_m = np.asarray(test_data["mcpf"], dtype=np.float64)
            test_x = np.asarray(test_data["xvis"], dtype=np.float64)

        keys = fold["test"]
        if len(samples) != len(keys) or [row["sample_key"] for row in samples] != keys:
            raise ValueError("Frozen sample-score order does not match plan: " + name)
        labels = np.asarray([int(row["label"]) for row in samples], dtype=np.int64)
        groups = np.asarray([row["class_name"] for row in samples], dtype=object)
        if any(len(x) != len(keys) for x in (test_d, test_m, test_x)):
            raise ValueError("Test score length mismatch: " + name)
        saved_d = np.asarray([float(row["dacore_score"]) for row in samples], dtype=np.float64)
        saved_m = np.asarray([float(row["mcpf_score"]) for row in samples], dtype=np.float64)
        if not np.allclose(saved_d, test_d, rtol=0, atol=2e-5) or not np.allclose(
                saved_m, test_m, rtol=0, atol=2e-5):
            raise ValueError("CSV/NPZ frozen score mismatch: " + name)
        if any(len(x) != len(fold["val"]) for x in (val_d, val_x)):
            raise ValueError("Validation score length mismatch: " + name)

        with np.load(fit_dir / "mcpf_head" / "stats.npz", allow_pickle=False) as stat_data:
            feature_stats = {key: np.asarray(stat_data[key], dtype=np.float64) for key in stat_data.files}
        partition_keys = {
            "train": fold["train"],
            "val": fold["val"],
            "heldout_normal": [key for key in fold["test"] if inventory[key]["source"] == "normal"],
        }
        for stream, stat_group in (("vis_a", "vis"), ("vis_b", "vis"), ("xray_l", "x")):
            for part_name, part_keys in partition_keys.items():
                feature_rows.append(normalized_feature_row(
                    name, stream, part_name, part_keys,
                    feature_stats[stat_group + "_mean"], feature_stats[stat_group + "_std"],
                    feature_moments))

        d_params = robust_parameters(val_d)
        x_params = robust_parameters(val_x)
        params = {"dacore": d_params, "xvis": x_params}
        val_norm = {"dacore": (val_d - d_params["center"]) / d_params["scale"],
                    "xvis": (val_x - x_params["center"]) / x_params["scale"]}
        test_norm = {"dacore": (test_d - d_params["center"]) / d_params["scale"],
                     "xvis": (test_x - x_params["center"]) / x_params["scale"]}
        val_norm["mcpf"] = (val_norm["dacore"] + val_norm["xvis"]) / 2.0
        test_norm["mcpf"] = (test_norm["dacore"] + test_norm["xvis"]) / 2.0
        if not np.allclose(test_norm["mcpf"], test_m, rtol=0, atol=2e-5):
            raise ValueError("Reconstructed MCPF score differs from saved score: " + name)

        threshold_d = float(cal["threshold_dacore"])
        threshold_x = float(np.quantile(val_x, float(cal["quantile"]), method="linear"))
        threshold_m = float(cal["threshold_mcpf"])
        frozen_threshold = {"dacore": threshold_d,
                            "xvis": (threshold_x - x_params["center"]) / x_params["scale"],
                            "mcpf": threshold_m}
        val_norm_q95 = {"dacore": float(np.quantile(val_d, cal["quantile"], method="linear")),
                        "xvis": threshold_x,
                        "mcpf": float(np.quantile(val_norm["mcpf"], cal["quantile"], method="linear"))}
        # Validate the stored normal-only calibration parameters and threshold.
        calibration_rows.append({
            "fold": name, "val_n": len(val_d),
            "dacore_center_saved": cal["d"]["center"], "dacore_center_rebuilt": d_params["center"],
            "dacore_scale_saved": cal["d"]["scale"], "dacore_scale_rebuilt": d_params["scale"],
            "xvis_center_saved": cal["x"]["center"], "xvis_center_rebuilt": x_params["center"],
            "xvis_scale_saved": cal["x"]["scale"], "xvis_scale_rebuilt": x_params["scale"],
            "mcpf_q95_saved": threshold_m, "mcpf_q95_rebuilt": val_norm_q95["mcpf"],
            "mcpf_q95_abs_diff": abs(threshold_m - val_norm_q95["mcpf"]),
            "test_scores_reconstruction_max_abs": float(np.max(np.abs(test_norm["mcpf"] - test_m))),
            "interpretation": "compare calibration agreement; held-out labels are not used here",
        })

        score_vectors = {"DA-Core": (test_d, threshold_d, val_d, "dacore"),
                         "Conditional-XVIS": (test_norm["xvis"], frozen_threshold["xvis"], val_norm["xvis"], "xvis"),
                         "MCPF-AD": (test_m, threshold_m, val_norm["mcpf"], "mcpf")}
        for method, (values, threshold, val_values, branch) in score_vectors.items():
            result = scores_metrics(labels, values, threshold)
            fold_rows.append({"fold": name, "method": method,
                              "train_groups": ";".join(fold["train_groups"]),
                              "val_groups": ";".join(fold["val_groups"]),
                              "test_groups": ";".join(fold["test_groups"]),
                              "normal_n": int(np.sum(labels == 0)),
                              "anomaly_n": int(np.sum(labels == 1)), **result})

            # Held-out-normal q95 is deliberately an invalid test-set calibration
            # counterfactual. It diagnoses distribution shift only.
            normal_values = values[labels == 0]
            anomaly_values = values[labels == 1]
            test_normal_q95 = float(np.quantile(normal_values, cal["quantile"], method="linear"))
            cf = scores_metrics(labels, values, test_normal_q95)
            counterfactual_rows.append({
                "fold": name, "method": method,
                "frozen_val_threshold": threshold,
                "test_normal_q95_diagnostic_only": test_normal_q95,
                "threshold_shift_in_val_scale": (test_normal_q95 - threshold)
                    if branch != "dacore" else (test_normal_q95 - threshold) / d_params["scale"],
                "frozen_threshold_normal_fpr": float(np.mean(normal_values >= threshold)),
                "test_normal_q95_counterfactual_fpr": cf["fixed_fpr"],
                "test_normal_q95_counterfactual_anomaly_recall": cf["fixed_recall"],
                "warning": "diagnostic counterfactual only; do not report as test performance",
            })

        for branch, val_values, test_values, center, scale, threshold in (
            ("DA-Core", val_d, test_d, d_params["center"], d_params["scale"], threshold_d),
            ("Conditional-XVIS", val_x, test_x, x_params["center"], x_params["scale"], threshold_x),
            ("MCPF-AD", val_norm["mcpf"], test_m, 0.0, 1.0, threshold_m),
        ):
            val_z = (val_values - center) / scale
            test_normal = test_values[labels == 0]
            test_z = (test_normal - center) / scale
            val_q = quantile_pack(val_z)
            test_q = quantile_pack(test_z)
            shift_rows.append({"fold": name, "branch": branch,
                "val_n": len(val_z), "heldout_normal_n": len(test_normal),
                "val_center": float(center), "val_scale": float(scale),
                "val_normal_p50_z": val_q["p50"], "val_normal_p90_z": val_q["p90"],
                "heldout_normal_p10_z": test_q["p10"], "heldout_normal_p25_z": test_q["p25"],
                "heldout_normal_p50_z": test_q["p50"], "heldout_normal_p75_z": test_q["p75"],
                "heldout_normal_p90_z": test_q["p90"],
                "heldout_minus_val_median_z": test_q["p50"] - val_q["p50"],
                "heldout_minus_val_q90_z": test_q["p90"] - val_q["p90"],
                "heldout_normal_fpr_at_frozen_threshold": float(np.mean(test_normal >= threshold)),
            })

        for group in fold["test_groups"]:
            mask = groups == group
            gy = labels[mask]
            for method, (values, threshold, _, _) in score_vectors.items():
                if len(np.unique(gy)) != 2:
                    continue
                gm = scores_metrics(gy, values[mask], threshold)
                group_rows.append({"fold": name, "test_group": group, "method": method,
                    "normal_n": int(np.sum(gy == 0)), "anomaly_n": int(np.sum(gy == 1)),
                    "auroc": gm["auroc"], "ap": gm["ap"],
                    "fixed_fpr": gm["fixed_fpr"], "fixed_recall": gm["fixed_recall"],
                    "threshold": gm["threshold"]})

    write_csv(output / "fold_branch_metrics.csv", fold_rows)
    write_csv(output / "normal_distribution_shift.csv", shift_rows)
    write_csv(output / "group_branch_metrics.csv", group_rows)
    write_csv(output / "calibration_reconstruction.csv", calibration_rows)
    write_csv(output / "feature_normalization_shift.csv", feature_rows)
    write_csv(output / "heldout_normal_recalibration_counterfactual.csv", counterfactual_rows)

    summary = {"status": "complete", "run_root": str(run_root),
               "plan_id": plan.get("plan_id"), "n_overlapping_folds": 11,
               "shared_anomalies_across_folds": True,
               "claim_scope": "descriptive diagnosis of the frozen internal directory-holdout protocol",
               "heldout_normal_recalibration_is_diagnostic_only": True,
               "metrics": {}}
    for method in ("DA-Core", "Conditional-XVIS", "MCPF-AD"):
        subset = [row for row in fold_rows if row["method"] == method]
        summary["metrics"][method] = {
            metric: mean_sd([row[metric] for row in subset])
            for metric in ("auroc", "ap", "fpr95", "fixed_fpr", "fixed_recall")}
    for method in ("DA-Core", "Conditional-XVIS", "MCPF-AD"):
        subset = [row for row in counterfactual_rows if row["method"] == method]
        summary["metrics"][method]["test_normal_fpr_frozen_threshold"] = mean_sd(
            [row["frozen_threshold_normal_fpr"] for row in subset])
        summary["metrics"][method]["test_normal_fpr_counterfactual"] = mean_sd(
            [row["test_normal_q95_counterfactual_fpr"] for row in subset])
        summary["metrics"][method]["anomaly_recall_counterfactual"] = mean_sd(
            [row["test_normal_q95_counterfactual_anomaly_recall"] for row in subset])
    for branch in ("DA-Core", "Conditional-XVIS", "MCPF-AD"):
        subset = [row for row in shift_rows if row["branch"] == branch]
        summary["metrics"].setdefault("normal_shift", {})[branch] = {
            "heldout_minus_val_median_z": mean_sd([row["heldout_minus_val_median_z"] for row in subset]),
            "heldout_minus_val_q90_z": mean_sd([row["heldout_minus_val_q90_z"] for row in subset]),
            "heldout_normal_fpr_at_frozen_threshold": mean_sd(
                [row["heldout_normal_fpr_at_frozen_threshold"] for row in subset]),
        }
    write_json(output / "summary.json", summary)

    lines = [
        "# LIBAD directory-holdout branch and calibration audit",
        "",
        "This report summarizes cached scores from the already completed 11-fold run. It does not retrain or alter models.",
        "The folds overlap and reuse entities; all means and standard deviations are descriptive.",
        "",
        "## Frozen-threshold metrics",
        "",
        "| Branch/method | AUROC | AP | FPR95 | Fixed FPR | Fixed recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in ("DA-Core", "Conditional-XVIS", "MCPF-AD"):
        m = summary["metrics"][method]
        def cell(key):
            item = m[key]
            return f"{100*item['mean']:.2f} +/- {100*item['sample_sd']:.2f}"
        lines.append(f"| {method} | {cell('auroc')} | {cell('ap')} | {cell('fpr95')} | {cell('fixed_fpr')} | {cell('fixed_recall')} |")
    lines += [
        "",
        "## Normal-score shift",
        "",
        "The CSV reports held-out-normal quantiles in units of the clean validation calibration scale. Read median and upper-tail shifts together with the frozen-threshold false-positive rate.",
        "The feature-level table compares train-, validation-, and held-out-normal feature moments after applying the saved training-only channel normalization. It can reveal input-distribution shift, but does not alone prove that normalization caused a detection change.",
        "",
        "## Calibration counterfactual",
        "",
        "`heldout_normal_recalibration_counterfactual.csv` recomputes a threshold from held-out test normals solely to diagnose score-distribution shift. It uses the evaluated cohort and is not a valid performance estimate, deployable calibration, or paper result.",
        "",
        "## Interpretation boundary",
        "",
        "If conditional-branch AUROC/AP degrades while its held-out-normal distribution remains aligned with validation, the evidence points toward ranking/representation failure. If ranking remains similar but the held-out-normal median or upper tail shifts and frozen-threshold FPR rises, calibration/domain shift is implicated. If both change, both mechanisms may contribute. This audit alone does not establish causality or production-batch generalization.",
        "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("COMPLETE:", output)
    print("Files: report.md, summary.json, fold_branch_metrics.csv, feature_normalization_shift.csv, normal_distribution_shift.csv, group_branch_metrics.csv, calibration_reconstruction.csv, heldout_normal_recalibration_counterfactual.csv")


if __name__ == "__main__":
    main()
