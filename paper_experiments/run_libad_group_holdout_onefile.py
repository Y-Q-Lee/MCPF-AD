"""Server-only, frozen-protocol group-stratified holdout for LIBAD.

Uses the existing raw DINOv3 feature caches. It does not alter the 30-partition
primary experiment. Six normal cohorts fit each fold, three disjoint normal
cohorts calibrate it, and two cohorts are held out for scoring. The 11 cyclic
folds overlap and are descriptive, not independent replicates.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_VERSION = "group-holdout-import-fix-20261208"


def add_project(project_root: Path) -> None:
    src = (project_root / "libad-complementary" / "src").resolve()
    if not (src / "libad_complementary" / "__init__.py").is_file():
        raise FileNotFoundError("Expected project package source: " + str(src))
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import libad_complementary
    if Path(libad_complementary.__file__).resolve().parent != src / "libad_complementary":
        raise ValueError("A different libad_complementary package was already imported")


def natural_group_key(value: str):
    match = re.match(r"^(\d+)_", value)
    return (int(match.group(1)), value) if match else (10**9, value)


def make_folds(pool):
    groups = sorted({r["class_name"] for r in pool.records.values()}, key=natural_group_key)
    if len(groups) != 11:
        raise ValueError("Expected 11 directory strata; found " + str(len(groups)))
    by_group = {g: {"normal": [], "anomaly": []} for g in groups}
    for key, record in pool.records.items():
        source = record["source"]
        by_group[record["class_name"]][source].append(key)
    if any(not by_group[g]["normal"] or not by_group[g]["anomaly"] for g in groups):
        raise ValueError("Every directory stratum must have normal and anomaly entities")
    folds = []
    n = len(groups)
    for i in range(n):
        test_groups = [groups[i], groups[(i + 1) % n]]
        val_groups = [groups[(i + j) % n] for j in (2, 3, 4)]
        train_groups = [g for g in groups if g not in test_groups and g not in val_groups]
        train = sorted(k for g in train_groups for k in by_group[g]["normal"])
        val = sorted(k for g in val_groups for k in by_group[g]["normal"])
        test = sorted(k for g in test_groups for source in ("normal", "anomaly")
                      for k in by_group[g][source])
        if len(train_groups) != 6 or len(val_groups) != 3 or len(test_groups) != 2:
            raise AssertionError("Invalid fold group allocation")
        if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
            raise AssertionError("Entity leakage across group partitions")
        folds.append({"fold": f"g{i + 1:02d}", "train_groups": train_groups,
                      "val_groups": val_groups, "test_groups": test_groups,
                      "train": train, "val": val, "test": test})
    return groups, by_group, folds


def robust_parameters(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Calibration needs at least two finite normal scores")
    center = float(np.median(x))
    q25, q75 = np.quantile(x, [0.25, 0.75])
    mad = float(np.median(np.abs(x - center)))
    scale = max(1.4826 * mad, float(q75 - q25) / 1.349)
    fallback = "none"
    if scale <= 1e-12:
        scale = float(x.std(ddof=0))
        fallback = "population_std"
    if scale <= 1e-12:
        scale = 1.0
        fallback = "constant_scale_one"
    return {"center": center, "scale": scale, "fallback": fallback}


def metrics(y, score, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    if y.ndim != 1 or score.shape != y.shape or not np.isfinite(score).all():
        raise ValueError("Invalid test labels or scores")
    if len(np.unique(y)) != 2:
        raise ValueError("Each fold test set must contain both labels")
    pred = score >= float(threshold)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum((~pred) & (y == 1)))
    tn = int(np.sum((~pred) & (y == 0)))
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return {"auroc": float(roc_auc_score(y, score)),
            "ap": float(average_precision_score(y, score)),
            "fpr95": float(fpr[np.flatnonzero(tpr >= 0.95)[0]]),
            "fixed_fpr": fp / (fp + tn), "fixed_recall": tp / (tp + fn),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "threshold": float(threshold)}


def load_context(a):
    add_project(a.project_root)
    from libad_complementary.artifacts import digest, read
    from libad_complementary.data import FeaturePool, cache_hashes
    source_plan_path = a.source_run / "plan.json"
    if not source_plan_path.is_file():
        raise FileNotFoundError("Missing completed primary plan: " + str(source_plan_path))
    source_plan = read(source_plan_path)
    if not (a.source_run / "suite_complete.json").is_file():
        raise FileNotFoundError("Completed primary suite receipt required: " + str(a.source_run))
    package = a.project_root / "libad-complementary"
    required = ["src/libad_complementary/" + name + ".py" for name in
                ("artifacts", "conditional", "dacore", "data")]
    required += ["vendor/" + name for name in
                 ("memory_bank.py", "decision_fusion.py", "provenance.json")]
    for name in required:
        expected = source_plan.get("source_hashes", {}).get(name)
        if expected is None or digest(package / name) != expected:
            raise ValueError("Primary source differs or is not recorded in plan: " + name)
    paths = source_plan["paths"]
    if cache_hashes(paths) != source_plan["cache_sha256"]:
        raise ValueError("Frozen source feature cache hash mismatch")
    pool = FeaturePool(paths)
    print("PREFLIGHT PASSED", SCRIPT_VERSION, "package", package / "src",
          "entities", len(pool.records), flush=True)
    return source_plan, paths, pool, digest


def build_plan(a, source_plan, pool, groups, by_group, folds):
    from libad_complementary.artifacts import digest, fingerprint
    group_counts = []
    for group in groups:
        group_counts.append({"group": group, "normal_n": len(by_group[group]["normal"]),
                             "anomaly_n": len(by_group[group]["anomaly"]),
                             "total_n": len(by_group[group]["normal"]) + len(by_group[group]["anomaly"])})
    fold_counts = []
    serialized = []
    for fold in folds:
        part_counts = {}
        for part in ("train", "val", "test"):
            keys = fold[part]
            part_counts[part] = {"n": len(keys),
                                 "normal_n": sum(pool.records[k]["source"] == "normal" for k in keys),
                                 "anomaly_n": sum(pool.records[k]["source"] == "anomaly" for k in keys)}
        fold_counts.append({"fold": fold["fold"], "train_groups": fold["train_groups"],
                            "val_groups": fold["val_groups"], "test_groups": fold["test_groups"],
                            "counts": part_counts})
        serialized.append(fold)
    plan = {"version": SCRIPT_VERSION, "source_run": str(a.source_run.resolve()),
            "script_sha256": digest(Path(__file__)),
            "source_plan_sha256": digest(a.source_run / "plan.json"),
            "source_receipt_sha256": digest(a.source_run / "suite_complete.json"),
            "protocol": source_plan["protocol"],
            "source_hashes": source_plan["source_hashes"],
            "source_plan_id": source_plan.get("plan_id"), "n_groups": len(groups),
            "group_semantics": "directory strata linked to defect category / normal sampling context; not verified production batches",
            "fold_design": "11 cyclic overlapping rotations; 6 train groups, 3 normal-calibration groups, 2 held-out test groups",
            "seed": 7345, "head_epochs": 50, "head_checkpoint": "last epoch",
            "calibration": "clean normal validation groups; robust median/MAD/IQR scaling; linear q95; alarm >= threshold",
            "models": ["DA-Core", "MCPF-AD"],
            "test_blindness": "post-hoc internal group-stratified analysis; entity results from prior 30-partition study have been inspected",
            "group_counts": group_counts, "folds": serialized, "fold_counts": fold_counts}
    plan["plan_id"] = fingerprint(plan)
    return plan


def fit_stage(a):
    add_project(a.project_root)
    import torch
    from libad_complementary.artifacts import complete, dump, fingerprint, read, verified
    from libad_complementary import conditional, dacore
    from libad_complementary.data import FeaturePool

    source_plan, paths, pool, digest = load_context(a)
    groups, by_group, folds = make_folds(pool)
    plan = build_plan(a, source_plan, pool, groups, by_group, folds)
    out = a.output
    if (out / "plan.json").exists():
        existing = read(out / "plan.json")
        if existing != plan:
            raise ValueError("Frozen plan differs; preserve prior output and use a new output root")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Nonempty output without a frozen plan; preserve and inspect it")
        out.mkdir(parents=True, exist_ok=True)
        dump(out / "plan.json", plan)
        from libad_complementary.artifacts import table
        table(out / "group_counts.csv", plan["group_counts"])
        table(out / "fold_counts.csv", plan["fold_counts"])

    protocol = source_plan["protocol"]
    fit_receipts = {}
    calibrations = {}
    for fold in folds:
        fold_dir = out / "fits" / fold["fold"]
        signature = fingerprint({"plan_id": plan["plan_id"], "fold": fold["fold"], "stage": "fit"})
        if verified(fold_dir, signature):
            cal = read(fold_dir / "calibration.json")
            fit_receipts[fold["fold"]] = digest(fold_dir / "complete.json")
            calibrations[fold["fold"]] = digest(fold_dir / "calibration.json")
            print("VERIFIED FIT", fold["fold"], flush=True)
            continue
        fold_dir.mkdir(parents=True, exist_ok=False)
        (fold_dir / "dacore").mkdir()
        (fold_dir / "mcpf_head").mkdir()
        conditional.configure(7345, True)
        tr, va = pool.view(fold["train"]), pool.view(fold["val"])
        print("START FIT", fold["fold"], "train", len(fold["train"]),
              "val", len(fold["val"]), "held-out", len(fold["test"]), flush=True)
        start = time.perf_counter()
        d_val = dacore.fit(tr, va, protocol, fold_dir / "dacore")
        x_val = conditional.fit(tr, va, fold["train"], "real", 7345, protocol,
                                fold_dir / "mcpf_head")
        d_cal = robust_parameters(d_val)
        x_cal = robust_parameters(x_val)
        d_z = (np.asarray(d_val, dtype=np.float64) - d_cal["center"]) / d_cal["scale"]
        x_z = (np.asarray(x_val, dtype=np.float64) - x_cal["center"]) / x_cal["scale"]
        combined_val = (d_z + x_z) / 2.0
        q = float(protocol["threshold_quantile"])
        cal = {"d": d_cal, "x": x_cal,
               "threshold_dacore": float(np.quantile(d_val, q, method="linear")),
               "threshold_mcpf": float(np.quantile(combined_val, q, method="linear")),
               "normal_val_n": len(d_val), "quantile": q, "quantile_method": "linear",
               "alarm_rule": ">=", "test_scored": False}
        np.savez(fold_dir / "val_scores.npz", dacore=np.asarray(d_val), xvis=np.asarray(x_val))
        dump(fold_dir / "calibration.json", cal)
        dump(fold_dir / "fold.json", {k: fold[k] for k in
             ("fold", "train_groups", "val_groups", "test_groups")})
        dump(fold_dir / "fit_timing.json", {"seconds": time.perf_counter() - start,
             "train_normal_n": len(fold["train"]), "calibration_normal_n": len(fold["val"]),
             "test_scored": False})
        complete(fold_dir, signature, {"test_scored": False})
        fit_receipts[fold["fold"]] = digest(fold_dir / "complete.json")
        calibrations[fold["fold"]] = digest(fold_dir / "calibration.json")
        print("FIT COMPLETE", fold["fold"], "train", len(fold["train"]),
              "val", len(fold["val"]), flush=True)

    if len(fit_receipts) != 11:
        raise ValueError("All 11 folds must be fitted before the scoring barrier")
    barrier = {"plan_id": plan["plan_id"], "all_folds_fitted": True,
               "test_scored_before_barrier": False, "fit_receipts": fit_receipts,
               "calibration_sha256": calibrations}
    dump(out / "calibration_barrier.json", barrier)
    print("ALL GROUP FITS AND CLEAN NORMAL CALIBRATIONS FROZEN; scoring stage may start", flush=True)


def score_stage(a):
    add_project(a.project_root)
    import torch
    from libad_complementary import conditional, dacore
    from libad_complementary.artifacts import complete, dump, fingerprint, read, table, verified
    from libad_complementary.data import FeaturePool

    source_plan, paths, pool, digest = load_context(a)
    conditional.configure(7345, source_plan["protocol"]["strict_determinism"])
    plan = read(a.output / "plan.json")
    groups, by_group, folds = make_folds(pool)
    if plan != build_plan(a, source_plan, pool, groups, by_group, folds):
        raise ValueError("Frozen plan/source changed; TEST not scored")
    barrier = read(a.output / "calibration_barrier.json")
    if barrier.get("plan_id") != plan.get("plan_id") or not barrier.get("all_folds_fitted"):
        raise ValueError("Missing clean-calibration freeze barrier; TEST not scored")
    expected_folds = {fold["fold"] for fold in folds}
    if set(barrier.get("fit_receipts", {})) != expected_folds or set(barrier.get("calibration_sha256", {})) != expected_folds:
        raise ValueError("All 11 fit and calibration receipts are required before TEST")
    for fold_name, sha in barrier["fit_receipts"].items():
        fit_signature = fingerprint({"plan_id": plan["plan_id"], "fold": fold_name, "stage": "fit"})
        if not verified(a.output / "fits" / fold_name, fit_signature):
            raise ValueError("Unverified fit: " + fold_name)
        if digest(a.output / "fits" / fold_name / "complete.json") != sha:
            raise ValueError("Fit receipt changed after barrier")
        if digest(a.output / "fits" / fold_name / "calibration.json") != barrier["calibration_sha256"][fold_name]:
            raise ValueError("Calibration changed after barrier")

    per_fold, per_group, sample_rows = [], [], []
    folds = plan["folds"]
    for fold in folds:
        name = fold["fold"]
        score_dir = a.output / "scores" / name
        signature = fingerprint({"plan_id": plan["plan_id"], "fold": name, "stage": "score"})
        if verified(score_dir, signature):
            saved = read(score_dir / "metrics.json")
            per_fold.extend(saved["per_fold"])
            per_group.extend(saved["per_group"])
            sample_rows.extend(read(score_dir / "sample_scores.json"))
            print("VERIFIED SCORE", name, flush=True)
            continue
        score_dir.mkdir(parents=True, exist_ok=False)
        fit_dir = a.output / "fits" / name
        cal = read(fit_dir / "calibration.json")
        head = conditional.load(fit_dir / "mcpf_head", 7345)
        stats = conditional.load_stats(fit_dir / "mcpf_head")
        constant = conditional.constant_from(fit_dir / "mcpf_head")
        # Check frozen clean-VAL scores again before accessing held-out features.
        va = pool.view(fold["val"])
        d_val = dacore.score(va, fit_dir / "dacore")
        x_val, _ = conditional.score(head, va, stats, constant, protocol_batch_size(source_plan))
        tolerance = float(source_plan["protocol"]["val_reload_tolerance"])
        with np.load(fit_dir / "val_scores.npz", allow_pickle=False) as saved:
            differences = {}
            for label, values in (("dacore", d_val), ("xvis", x_val)):
                if values.shape != saved[label].shape or not np.isfinite(values).all():
                    raise ValueError("Invalid reloaded normal-VAL scores: " + label)
                differences[label] = float(np.max(np.abs(values - saved[label])))
        dump(score_dir / "val_reload.json", {"max_abs": differences, "tolerance": tolerance,
             "passed": all(v <= tolerance for v in differences.values()), "test_scored": False})
        if any(v > tolerance for v in differences.values()):
            raise ValueError("Normal-VAL reload differs; TEST not scored. See " + str(score_dir / "val_reload.json"))
        test = pool.view(fold["test"])
        d = dacore.score(test, fit_dir / "dacore")
        x, _ = conditional.score(head, test, stats, constant, protocol_batch_size(source_plan))
        y = np.asarray([pool.records[k]["source"] == "anomaly" for k in fold["test"]], dtype=np.int64)
        combined = ((d - cal["d"]["center"]) / cal["d"]["scale"] +
                    (x - cal["x"]["center"]) / cal["x"]["scale"]) / 2.0
        md = metrics(y, d, cal["threshold_dacore"])
        mm = metrics(y, combined, cal["threshold_mcpf"])
        fold_meta = {"fold": name, "train_groups": ";".join(fold["train_groups"]),
                     "val_groups": ";".join(fold["val_groups"]),
                     "test_groups": ";".join(fold["test_groups"]),
                     "train_normal_n": len(fold["train"]), "val_normal_n": len(fold["val"]),
                     "test_normal_n": int(np.sum(y == 0)), "test_anomaly_n": int(np.sum(y == 1))}
        rows = [{**fold_meta, "method": method, **result}
                for method, result in (("DA-Core", md), ("MCPF-AD", mm))]
        per_fold.extend(rows)
        for group in fold["test_groups"]:
            ix = np.asarray([pool.records[k]["class_name"] == group for k in fold["test"]])
            for method, values, threshold in (("DA-Core", d, cal["threshold_dacore"]),
                                               ("MCPF-AD", combined, cal["threshold_mcpf"])):
                ni = ix & (y == 0)
                ai = ix & (y == 1)
                per_group.append({"fold": name, "group": group, "method": method,
                    "normal_n": int(ni.sum()), "anomaly_n": int(ai.sum()),
                    "normal_fpr": float(np.mean(values[ni] >= threshold)) if ni.any() else "",
                    "anomaly_recall": float(np.mean(values[ai] >= threshold)) if ai.any() else ""})
        np.savez(score_dir / "test_scores.npz", dacore=d, mcpf=combined, xvis=x)
        fold_samples = []
        for key, label, sd, sm in zip(fold["test"], y, d, combined):
            row = {"fold": name, "sample_key": key, "class_name": pool.records[key]["class_name"],
                   "label": int(label), "dacore_score": float(sd), "mcpf_score": float(sm),
                   "dacore_threshold": cal["threshold_dacore"],
                   "mcpf_threshold": cal["threshold_mcpf"]}
            fold_samples.append(row)
        dump(score_dir / "metrics.json", {"per_fold": rows,
             "per_group": [r for r in per_group if r["fold"] == name]})
        dump(score_dir / "sample_scores.json", fold_samples)
        complete(score_dir, signature, {"test_scored": True})
        sample_rows.extend(fold_samples)
        print("SCORED", name, "test", len(fold["test"]), flush=True)

    table(a.output / "per_fold_metrics.csv", per_fold)
    table(a.output / "per_group_metrics.csv", per_group)
    table(a.output / "sample_scores.csv", sample_rows)
    summary = []
    for method in ("DA-Core", "MCPF-AD"):
        rr = [r for r in per_fold if r["method"] == method]
        for metric in ("auroc", "ap", "fpr95", "fixed_fpr", "fixed_recall"):
            values = np.asarray([float(r[metric]) for r in rr], dtype=np.float64)
            summary.append({"method": method, "metric": metric, "n_overlapping_folds": len(values),
                            "mean": float(values.mean()), "fold_sd_descriptive": float(values.std(ddof=1)),
                            "minimum": float(values.min()), "maximum": float(values.max()),
                            "inference": "descriptive; overlapping folds and reused entities"})
    table(a.output / "summary.csv", summary)
    dump(a.output / "complete.json", {"status": "complete", "plan_id": plan["plan_id"],
         "folds": 11, "groups": 11, "shared_anomaly_entities_across_folds": True,
         "claim_scope": "post-hoc internal defect-associated directory-stratum holdout; not production-batch or external-domain validation"})
    print("COMPLETE", a.output, flush=True)


def protocol_batch_size(source_plan):
    return int(source_plan["protocol"].get("batch_size", 8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True,
                   help="D:/LIBAD_FromScratch")
    p.add_argument("--source-run", type=Path, required=True,
                   help="Existing outputs/complementary30_fix2 feature-cache plan")
    p.add_argument("--output", type=Path, required=True,
                   help="New, initially empty result directory")
    p.add_argument("--stage", choices=("fit", "score"), required=True)
    p.add_argument("--server-run", action="store_true", required=True)
    a = p.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Must precede either stage's imports of libad_complementary.
    add_project(a.project_root)
    print("SCRIPT VERSION:", SCRIPT_VERSION, flush=True)
    if a.stage == "fit":
        fit_stage(a)
    else:
        score_stage(a)


if __name__ == "__main__":
    main()
