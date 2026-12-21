"""Audit a pre-fixed conservative fusion on the completed LIBAD group holdout.

No model is trained or re-scored. The script reuses each fold's frozen clean-VAL
branch scores, calibration parameters, and held-out branch scores. Lambda is the
conditional-XVIS weight in (1-lambda)*z_DA-Core + lambda*z_XVIS.

lambda=0.00 is the DA-Core control; lambda=0.50 is the original MCPF-AD fusion;
lambda=0.25 is the pre-fixed conservative candidate. All three are reported.
The 11 folds overlap and are post-hoc internal diagnostics, not independent data.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

SCRIPT_VERSION = "conservative-fusion-audit-20261210-v1"
LAMBDAS = (0.00, 0.25, 0.50)
TARGET_LAMBDA = 0.25


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Required table is empty: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_row(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape or not np.isfinite(s).all():
        raise ValueError("Invalid labels or scores")
    if len(np.unique(y)) != 2:
        raise ValueError("Both normal and anomaly labels are required")
    pred = s >= float(threshold)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    tn = int(np.sum((~pred) & (y == 0)))
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "ap": float(average_precision_score(y, s)),
        "fpr95": float(fpr[np.flatnonzero(tpr >= 0.95)[0]]),
        "fixed_fpr": fp / (fp + tn),
        "fixed_recall": tp / (tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "threshold": float(threshold),
    }


def summary_rows(rows: list[dict]) -> list[dict]:
    result = []
    for method in sorted({row["method"] for row in rows}):
        selected = [row for row in rows if row["method"] == method]
        if len(selected) != 11:
            raise ValueError(f"Expected 11 folds for {method}; found {len(selected)}")
        for metric in ("auroc", "ap", "fpr95", "fixed_fpr", "fixed_recall"):
            values = np.asarray([float(row[metric]) for row in selected], dtype=np.float64)
            result.append({
                "method": method, "metric": metric,
                "n_overlapping_folds": len(values),
                "mean": float(values.mean()),
                "fold_sd_descriptive": float(values.std(ddof=1)),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "inference": "descriptive; folds overlap and reuse entities",
            })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-run", type=Path, required=True,
                        help="Completed outputs/group_holdout_v1")
    parser.add_argument("--output", type=Path, required=True,
                        help="New output directory")
    parser.add_argument("--server-run", action="store_true", required=True)
    args = parser.parse_args()

    group_run = args.group_run
    if not (group_run / "complete.json").is_file():
        raise FileNotFoundError("Completed group-holdout receipt is required: " + str(group_run))
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output must be new and empty: " + str(args.output))
    args.output.mkdir(parents=True, exist_ok=True)

    plan = read(group_run / "plan.json")
    if plan.get("fold_design") != "11 cyclic overlapping rotations; 6 train groups, 3 normal-calibration groups, 2 held-out test groups":
        raise ValueError("Unexpected group-holdout plan; refusing to reuse it")
    folds = plan.get("folds", [])
    if len(folds) != 11:
        raise ValueError("Expected exactly 11 frozen folds")

    dump(args.output / "plan.json", {
        "version": SCRIPT_VERSION,
        "source_group_run": str(group_run.resolve()),
        "source_group_plan_id": plan.get("plan_id"),
        "lambda_definition": "score=(1-lambda)*z_dacore+lambda*z_xvis",
        "lambdas_reported": list(LAMBDAS),
        "target_lambda": TARGET_LAMBDA,
        "lambda_0_control": "DA-Core ranking control",
        "lambda_0_5_control": "original equal-weight MCPF-AD ranking control",
        "threshold": "linear q95 estimated separately from each fold clean normal VAL score",
        "no_retraining": True,
        "no_test_tuning": True,
        "scope": "post-hoc internal group-stratified diagnostic; overlapping folds are descriptive",
    })

    per_fold = []
    paired = []
    started = time.perf_counter()
    for fold in folds:
        fold_id = fold["fold"]
        fit_dir = group_run / "fits" / fold_id
        score_dir = group_run / "scores" / fold_id
        cal_path = fit_dir / "calibration.json"
        val_path = fit_dir / "val_scores.npz"
        test_path = score_dir / "test_scores.npz"
        sample_path = score_dir / "sample_scores.json"
        for path in (cal_path, val_path, test_path, sample_path):
            if not path.is_file():
                raise FileNotFoundError("Missing frozen fold artifact: " + str(path))

        cal = read(cal_path)
        with np.load(val_path, allow_pickle=False) as val:
            d_val = np.asarray(val["dacore"], dtype=np.float64)
            x_val = np.asarray(val["xvis"], dtype=np.float64)
        with np.load(test_path, allow_pickle=False) as test:
            d_test = np.asarray(test["dacore"], dtype=np.float64)
            x_test = np.asarray(test["xvis"], dtype=np.float64)
            original_mcpf = np.asarray(test["mcpf"], dtype=np.float64)
        samples = read(sample_path)
        y = np.asarray([int(row["label"]) for row in samples], dtype=np.int64)
        keys = [row["sample_key"] for row in samples]
        if len(y) != len(d_test) or len(set(keys)) != len(keys):
            raise ValueError("Frozen test score/sample receipt mismatch: " + fold_id)
        if len(d_val) != int(cal["normal_val_n"]) or not np.isfinite(d_val).all() or not np.isfinite(x_val).all():
            raise ValueError("Invalid clean-VAL scores: " + fold_id)
        if not np.isfinite(d_test).all() or not np.isfinite(x_test).all():
            raise ValueError("Invalid TEST scores: " + fold_id)

        zd_val = (d_val - float(cal["d"]["center"])) / float(cal["d"]["scale"])
        zx_val = (x_val - float(cal["x"]["center"])) / float(cal["x"]["scale"])
        zd_test = (d_test - float(cal["d"]["center"])) / float(cal["d"]["scale"])
        zx_test = (x_test - float(cal["x"]["center"])) / float(cal["x"]["scale"])
        reconstructed = (zd_test + zx_test) / 2.0
        if not np.allclose(reconstructed, original_mcpf, rtol=0, atol=1e-10):
            raise ValueError("Frozen MCPF-AD score reconstruction failed: " + fold_id)

        fold_rows = {}
        for lam in LAMBDAS:
            val_score = (1.0 - lam) * zd_val + lam * zx_val
            test_score = (1.0 - lam) * zd_test + lam * zx_test
            threshold = float(np.quantile(val_score, float(cal["quantile"]), method="linear"))
            method = f"conservative_lambda_{lam:.2f}"
            row = {"fold": fold_id, "lambda": lam, "method": method,
                   **metric_row(y, test_score, threshold)}
            per_fold.append(row)
            fold_rows[lam] = row

        base = fold_rows[0.0]
        for lam in (0.25, 0.50):
            current = fold_rows[lam]
            paired.append({"fold": fold_id, "lambda": lam,
                           "method": current["method"],
                           **{metric: float(current[metric] - base[metric])
                              for metric in ("auroc", "ap", "fpr95", "fixed_fpr", "fixed_recall")}})

    summaries = summary_rows(per_fold)
    write_csv(args.output / "per_fold_metrics.csv", per_fold)
    write_csv(args.output / "paired_deltas_vs_dacore.csv", paired)
    write_csv(args.output / "summary.csv", summaries)

    lookup = {(row["method"], row["metric"]): row for row in summaries}
    target = "conservative_lambda_0.25"
    control = "conservative_lambda_0.00"
    target_auroc = lookup[(target, "auroc")]["mean"]
    target_ap = lookup[(target, "ap")]["mean"]
    control_auroc = lookup[(control, "auroc")]["mean"]
    control_ap = lookup[(control, "ap")]["mean"]
    target_fpr = lookup[(target, "fixed_fpr")]["mean"]
    control_fpr = lookup[(control, "fixed_fpr")]["mean"]
    pass_gate = (target_auroc >= control_auroc and target_ap >= control_ap and
                 target_fpr <= control_fpr + 0.05)
    dump(args.output / "decision.json", {
        "target_method": target,
        "predeclared_gate": {
            "target_mean_auroc_at_least_dacore": True,
            "target_mean_ap_at_least_dacore": True,
            "target_mean_fixed_fpr_excess_at_most_5pp": True,
        },
        "target_mean_auroc": target_auroc,
        "dacore_mean_auroc": control_auroc,
        "target_mean_ap": target_ap,
        "dacore_mean_ap": control_ap,
        "target_mean_fixed_fpr": target_fpr,
        "dacore_mean_fixed_fpr": control_fpr,
        "target_passes_gate": bool(pass_gate),
        "interpretation": "A pass supports conservative fusion as a bounded group-holdout candidate; a failure does not invalidate the matched-directory primary result.",
        "scope": "11 overlapping post-hoc folds; not independent cross-production validation",
    })
    dump(args.output / "run_receipt.json", {
        "status": "complete", "script_version": SCRIPT_VERSION,
        "folds": len(folds), "test_tuning": False, "retraining": False,
        "seconds": time.perf_counter() - started,
    })
    print("COMPLETE", args.output, "target_passes_gate", bool(pass_gate), flush=True)


if __name__ == "__main__":
    main()
