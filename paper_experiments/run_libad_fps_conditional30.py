"""Server-only saved-score sensitivity study: FPS memory + existing condition head.

No training, feature extraction, model loading, downloads, or weight search.
Requires original score artifacts, not just summary tables. All 30 validation
calibrations are frozen before any new TEST metric is calculated. This is a
follow-up on an already explored benchmark, not an independent blind test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

VERSION = "fps-existing-condition-30-v1.1"
METRICS = ("auroc", "ap", "fpr95", "fixed_fpr", "fixed_recall", "fixed_precision", "fixed_f1")
METHODS = ("dacore", "fps_memory", "dacore_conditional", "fps_conditional")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing an empty result table: " + str(path))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def unique_keys(keys, expected, label):
    if not isinstance(keys, list) or len(keys) != len(set(keys)) or set(keys) != set(expected):
        raise ValueError("Entity identity mismatch: " + label)


def checked(folder, names, manifest, expected_receipt=None):
    receipt_path = folder / "complete.json"
    receipt_hash = sha(receipt_path)
    if expected_receipt is not None and receipt_hash != expected_receipt:
        raise ValueError("Changed completion receipt: " + str(folder))
    manifest[str(receipt_path.resolve())] = receipt_hash
    receipt = read(receipt_path)
    hashes = {k.replace("\\", "/"): v for k, v in receipt["files"].items()}
    for name in names:
        digest = sha(folder / name)
        if hashes.get(name.replace("\\", "/")) != digest:
            raise ValueError("Artifact checksum mismatch: " + str(folder / name))
        manifest[str((folder / name).resolve())] = digest
    return receipt


def checked_fps(folder, partition, suite_files, manifest):
    """Legacy FPS suite hashes payloads but excludes every complete.json.

    Bind each payload to BOTH manifests. If a newer suite also includes the
    child receipt, check that digest too; the legacy absence is expected.
    """
    names = ["keys.json", "val_scores.npy", "test_scores.npy", "threshold.json", "metrics.json"]
    prefix = partition + "/fps_memory/"
    receipt = checked(folder, names, manifest, suite_files.get(prefix + "complete.json"))
    child_files = {k.replace("\\", "/"): v for k, v in receipt["files"].items()}
    for name in names:
        expected = suite_files.get(prefix + name)
        actual = manifest[str((folder / name).resolve())]
        if expected is None or expected != actual or child_files.get(name) != expected:
            raise ValueError("FPS payload differs from suite/child manifests: " + prefix + name)
    if receipt.get("status") != "complete" or receipt.get("normal_only") is not True:
        raise ValueError("Completed normal-only FPS receipt required: " + partition)
    metric = receipt["metric"]
    if metric["partition"] != partition or metric["method"] != "fps_memory":
        raise ValueError("Wrong FPS child receipt identity: " + partition)
    if read(folder / "metrics.json") != metric:
        raise ValueError("FPS metrics payload differs from child receipt: " + partition)
    return receipt


def vector(path, keys, expected):
    values = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if values.shape != (len(keys),) or not np.isfinite(values).all():
        raise ValueError("Invalid finite score vector: " + str(path))
    unique_keys(keys, expected, str(path))
    lookup = dict(zip(keys, values))
    return np.asarray([lookup[key] for key in expected], dtype=np.float64)


def robust(values):
    if values.shape != (55,) or not np.isfinite(values).all():
        raise ValueError("Exactly 55 finite normal validation scores required")
    center = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75], method="linear")
    scale = max(1.4826 * float(np.median(np.abs(values - center))), float(q75 - q25) / 1.349)
    fallback = "none"
    if scale <= 1e-12:
        scale = float(values.std(ddof=0))
        fallback = "population_std"
    if scale <= 1e-12:
        scale, fallback = 1.0, "constant_scale_one"
    return {"center": center, "scale": scale, "fallback": fallback}


def standardize(values, parameters):
    return (values - parameters["center"]) / parameters["scale"]


def assert_close(actual, expected, label, tolerance=1e-10):
    if not np.isfinite(actual) or not np.isfinite(expected) or abs(actual - expected) > tolerance:
        raise ValueError(f"Reconstruction mismatch {label}: {actual!r} vs {expected!r}")


def metric_row(labels, scores, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    predictions = scores >= threshold
    tp = int(np.sum(predictions & (labels == 1)))
    fp = int(np.sum(predictions & (labels == 0)))
    fn = int(np.sum(~predictions & (labels == 1)))
    tn = int(np.sum(~predictions & (labels == 0)))
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return dict(auroc=float(roc_auc_score(labels, scores)), ap=float(average_precision_score(labels, scores)),
                fpr95=float(fpr[np.flatnonzero(tpr >= .95)[0]]), fixed_fpr=fp / (fp + tn),
                fixed_recall=tp / (tp + fn), fixed_precision=tp / (tp + fp) if tp + fp else 0.0,
                fixed_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                tp=tp, fp=fp, fn=fn, tn=tn, threshold=float(threshold))


def run(args):
    started = time.perf_counter()
    source, fps_run, out = args.source_run.resolve(), args.fps_run.resolve(), args.output.resolve()
    if out == source or out == fps_run or source in out.parents or fps_run in out.parents:
        raise ValueError("Output must be separate from both immutable source runs")
    for folder, required in ((source, "suite_complete.json"), (fps_run, "complete.json")):
        if not (folder / required).is_file():
            raise FileNotFoundError("Completed source run required: " + str(folder / required))
    inputs = {}
    for path in (source / "plan.json", source / "splits.json", source / "suite_complete.json",
                 source / "calibration_barrier.json", fps_run / "protocol.json", fps_run / "complete.json"):
        inputs[str(path)] = sha(path)
    plan, splits = read(source / "plan.json"), read(source / "splits.json")
    fps_protocol = read(fps_run / "protocol.json")
    fps_top = read(fps_run / "complete.json")
    if fps_top.get("status") != "complete":
        raise ValueError("FPS suite is not complete")
    fps_top_files = {k.replace("\\", "/"): v for k, v in fps_top["files"].items()}
    if fps_top_files.get("protocol.json") != sha(fps_run / "protocol.json"):
        raise ValueError("FPS protocol no longer matches its completion receipt")
    identity = fps_protocol["identity"]
    if identity["plan_sha256"] != sha(source / "plan.json") or identity["splits_sha256"] != sha(source / "splits.json"):
        raise ValueError("FPS and conditional runs were not made from the same plan/splits")
    if "fps_memory" not in identity["methods"]:
        raise ValueError("FPS method missing from baseline protocol")
    reference_csv = fps_run / "per_partition.csv"
    if fps_top_files.get("per_partition.csv") != sha(reference_csv):
        raise ValueError("Original comparison table checksum mismatch")
    inputs[str(reference_csv)] = sha(reference_csv)
    with reference_csv.open(encoding="utf-8-sig", newline="") as stream:
        original_rows = list(csv.DictReader(stream))
    reference_metrics = {}
    for row in original_rows:
        key = (row["partition"], row["method"])
        if key in reference_metrics:
            raise ValueError("Duplicate original metric identity")
        reference_metrics[key] = row
    if len(splits) != 30 or len({s["id"] for s in splits}) != 30:
        raise ValueError("Exactly 30 unique original splits required")
    protocol = plan["protocol"]
    if (protocol["normal_train_count"], protocol["normal_val_count"], protocol["normal_test_count"],
        protocol["anomaly_test_count"]) != (197, 55, 109, 383):
        raise ValueError("Unexpected primary partition sizes")
    if protocol["threshold_quantile"] != .95 or protocol["threshold_quantile_method"] != "linear" or protocol["alarm_rule"] != ">=":
        raise ValueError("Unexpected threshold protocol")
    barrier = read(source / "calibration_barrier.json")
    if barrier["plan_id"] != plan["plan_id"] or barrier["all_normal_fits_frozen"] is not True:
        raise ValueError("Invalid original calibration barrier")
    if read(source / "suite_complete.json")["plan_id"] != plan["plan_id"]:
        raise ValueError("Main suite completion belongs to another plan")
    work = []
    anomaly_keys_reference = None
    print(f"PREFLIGHT {VERSION}: checking 30 saved-score partitions; no models or feature caches", flush=True)
    for split in splits:
        partition = split["id"]
        if not partition or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in partition):
            raise ValueError("Unsafe partition identifier")
        for subset, n in (("train", 197), ("val", 55), ("test", 492)):
            if len(split[subset]) != n:
                raise ValueError("Incorrect subset size: " + partition + "/" + subset)
            unique_keys(split[subset], split[subset], partition + "/" + subset)
        if any(set(split[a]) & set(split[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise ValueError("Overlapping identities within partition: " + partition)
        rid = f"{partition}__real__t{protocol['train_seed']}"
        fps = fps_run / partition / "fps_memory"
        checked_fps(fps, partition, fps_top_files, inputs)
        score = source / "scores" / rid
        checked(score, ["identity.json", "test_records.json", "dacore.npy", "xvis.npy"], inputs)
        job = read(score / "identity.json")
        if any(job[k] != v for k, v in {"run_id": rid, "partition": partition, "condition": "real",
                                       "train_seed": protocol["train_seed"], "cohort": "main30"}.items()):
            raise ValueError("Wrong conditional checkpoint identity: " + rid)
        for name, needed in ((rid, ["val.npy", "val_keys.json"]),
                             (partition + "__bank", ["val.npy", "val_keys.json"])):
            checked(source / "fits" / name, needed, inputs, barrier["fit_receipts"][name])
        cal_path = source / "calibrations" / (rid + ".json")
        inputs[str(cal_path)] = sha(cal_path)
        if inputs[str(cal_path)] != barrier["calibration_sha256"][rid]:
            raise ValueError("Original calibration changed: " + rid)
        # Bind the reused main scores to those seen by the completed FPS suite.
        for filename in ("dacore.npy", "xvis.npy", "test_records.json", "identity.json"):
            suffix = "/scores/" + rid + "/" + filename
            recorded = [v for k, v in identity["reference_hashes"].items() if k.replace("\\", "/").endswith(suffix)]
            if len(recorded) != 1 or recorded[0] != sha(score / filename):
                raise ValueError("FPS/main reference provenance mismatch: " + rid + "/" + filename)
        keys = read(fps / "keys.json")
        for subset in ("train", "val", "test"):
            unique_keys(keys[subset], split[subset], partition + "/FPS/" + subset)
        records = read(score / "test_records.json")
        test_keys = [r["sample_key"] for r in records]
        unique_keys(test_keys, split["test"], partition + "/conditional/test")
        if any(r["source"] not in ("normal", "anomaly") for r in records):
            raise ValueError("Unknown test label source")
        anomalies = {r["sample_key"] for r in records if r["source"] == "anomaly"}
        if len(anomalies) != 383 or sum(r["source"] == "normal" for r in records) != 109:
            raise ValueError("Unexpected TEST label counts")
        if anomaly_keys_reference is None:
            anomaly_keys_reference = anomalies
        elif anomalies != anomaly_keys_reference:
            raise ValueError("Expected the original shared 383 anomaly identities")
        work.append(dict(split=split, rid=rid, fps=fps, fps_keys=keys, records=records, score=score,
                         original_cal=read(cal_path), fps_metrics=read(fps / "metrics.json")))
    # Freeze every calibration using normal validation scores before TEST loading.
    calibrations = {}
    for item in work:
        split, rid = item["split"], item["rid"]
        val_keys = sorted(split["val"])
        dfit, xfit = source / "fits" / (split["id"] + "__bank"), source / "fits" / rid
        vals = {
            "d": vector(dfit / "val.npy", read(dfit / "val_keys.json"), val_keys),
            "x": vector(xfit / "val.npy", read(xfit / "val_keys.json"), val_keys),
            "fps": vector(item["fps"] / "val_scores.npy", item["fps_keys"]["val"], val_keys),
        }
        parameters = {name: robust(v) for name, v in vals.items()}
        original = item["original_cal"]
        unique_keys(original["keys"], val_keys, rid + "/original calibration")
        for name in ("d", "x"):
            for field in ("center", "scale"):
                assert_close(parameters[name][field], original[name][field], rid + "/" + name + "/" + field)
        values = dict(dacore=vals["d"], fps_memory=vals["fps"],
                      dacore_conditional=(standardize(vals["d"], parameters["d"]) + standardize(vals["x"], parameters["x"])) / 2,
                      fps_conditional=(standardize(vals["fps"], parameters["fps"]) + standardize(vals["x"], parameters["x"])) / 2)
        thresholds = {m: float(np.quantile(v, .95, method="linear")) for m, v in values.items()}
        for m, original_name in (("dacore", "dacore"), ("dacore_conditional", "robust_mean")):
            assert_close(thresholds[m], original["thresholds"][original_name], rid + "/threshold/" + m)
        assert_close(thresholds["fps_memory"], read(item["fps"] / "threshold.json")["value"], rid + "/FPS threshold")
        calibrations[split["id"]] = dict(keys=val_keys, parameters=parameters, thresholds=thresholds,
                                          normal_validation_scores={k: v.tolist() for k, v in vals.items()})
    run_identity = dict(version=VERSION, script_sha256=sha(__file__), input_sha256=inputs,
                        source_run=str(source), fps_run=str(fps_run), seed=protocol["train_seed"],
                        partitions=[s["id"] for s in splits], conditional_weight=.5, normal_quantile=.95,
                        post_hoc_sensitivity=True, method_selection="report all four configurations; no search")
    if (out / "protocol.json").exists():
        if read(out / "protocol.json")["identity"] != run_identity:
            raise ValueError("Resume input/code identity changed; use a new output directory")
        if (out / "complete.json").exists():
            completion = read(out / "complete.json")
            for name, digest in completion["files"].items():
                if sha(out / name) != digest:
                    raise ValueError("Completed output changed: " + name)
            print("ALREADY COMPLETE:", out, flush=True)
            return
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError("Output is not an empty study directory: " + str(out))
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "protocol.json", dict(identity=run_identity, created_utc=datetime.now(timezone.utc).isoformat(),
         scope="main30 repeated normal allocation; shared anomaly cohort; no cross-group generalization claim",
         units="metric fractions 0-1; summary also percent; differences percentage points",
         environment=dict(python=sys.version, numpy=np.__version__, platform=platform.platform())))
    dump(out / "calibrations.json", calibrations)
    dump(out / "calibration_barrier.json", dict(calibrations_sha256=sha(out / "calibrations.json"),
         protocol_sha256=sha(out / "protocol.json"), all30_normal_calibrations_frozen=True,
         test_metrics_computed_before_this_barrier=False))
    dump(out / "status.json", dict(status="calibrated", completed_partitions=0, total=30))
    print("ALL30 CALIBRATIONS FROZEN; evaluating existing TEST scores", flush=True)
    rows, class_rows, entity_rows, transitions = [], [], [], []
    for index, item in enumerate(work, 1):
        split = item["split"]
        pid = split["id"]
        keys = split["test"]
        record_map = {r["sample_key"]: r for r in item["records"]}
        source_keys = [r["sample_key"] for r in item["records"]]
        d = vector(item["score"] / "dacore.npy", source_keys, keys)
        x = vector(item["score"] / "xvis.npy", source_keys, keys)
        fps = vector(item["fps"] / "test_scores.npy", item["fps_keys"]["test"], keys)
        cal = calibrations[pid]
        par = cal["parameters"]
        values = dict(dacore=d, fps_memory=fps,
                      dacore_conditional=(standardize(d, par["d"]) + standardize(x, par["x"])) / 2,
                      fps_conditional=(standardize(fps, par["fps"]) + standardize(x, par["x"])) / 2)
        labels = np.asarray([record_map[k]["source"] == "anomaly" for k in keys], dtype=np.int64)
        folder = out / "partitions" / pid
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "scores.npz", **values)
        dump(folder / "keys.json", keys)
        for method, scores in values.items():
            threshold = cal["thresholds"][method]
            metrics = metric_row(labels, scores, threshold)
            if method == "fps_memory":
                for field in METRICS + ("threshold", "tp", "fp", "fn", "tn"):
                    assert_close(metrics[field], item["fps_metrics"][field], pid + "/FPS original metric/" + field)
            if method in ("dacore", "dacore_conditional"):
                original_method = "dacore" if method == "dacore" else "robust_mean"
                expected = reference_metrics[pid, original_method]
                for field in METRICS + ("threshold", "tp", "fp", "fn", "tn"):
                    assert_close(metrics[field], float(expected[field]), pid + "/main original metric/" + field)
            rows.append(dict(partition=pid, method=method, **metrics))
            for cls in sorted({r["class_name"] for r in item["records"] if r["source"] == "anomaly"}):
                ix = np.asarray([labels[j] == 1 and record_map[k]["class_name"] == cls for j, k in enumerate(keys)])
                class_rows.append(dict(partition=pid, method=method, class_name=cls, n=int(ix.sum()),
                                       recall=float(np.mean(scores[ix] >= threshold))))
            for j, key in enumerate(keys):
                entity_rows.append(dict(partition=pid, method=method, sample_key=key, class_name=record_map[key]["class_name"],
                                        label=int(labels[j]), score=float(scores[j]), threshold=threshold,
                                        alarm=int(scores[j] >= threshold)))
        for base, fusion in (("dacore", "dacore_conditional"), ("fps_memory", "fps_conditional")):
            before = values[base] >= cal["thresholds"][base]
            after = values[fusion] >= cal["thresholds"][fusion]
            for label in (0, 1):
                ix = labels == label
                transitions.append(dict(partition=pid, reference=base, candidate=fusion, label=label,
                     n=int(ix.sum()), newly_alarmed=int(np.sum(ix & ~before & after)),
                     no_longer_alarmed=int(np.sum(ix & before & ~after)),
                     both_alarmed=int(np.sum(ix & before & after)), neither_alarmed=int(np.sum(ix & ~before & ~after))))
        write_csv(out / "per_partition_metrics.csv", rows)
        dump(out / "status.json", dict(status="evaluating", completed_partitions=index, total=30))
        print(f"COMPLETE {index}/30 {pid}", flush=True)
    summary = []
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        if len(selected) != 30:
            raise ValueError("Incomplete result method: " + method)
        row = dict(method=method, n_partitions=30)
        for metric in METRICS:
            v = np.asarray([r[metric] for r in selected])
            row[metric + "_mean_percent"] = float(v.mean() * 100)
            row[metric + "_sd_pp"] = float(v.std(ddof=1) * 100)
        summary.append(row)
    lookup = {(r["partition"], r["method"]): r for r in rows}
    deltas = []
    for candidate, reference in (("fps_conditional", "fps_memory"), ("dacore_conditional", "dacore"),
                                 ("fps_conditional", "dacore_conditional"), ("fps_memory", "dacore")):
        for split in splits:
            pid = split["id"]
            deltas.append(dict(partition=pid, candidate=candidate, reference=reference,
                          **{m + "_delta_pp": 100 * (lookup[pid, candidate][m] - lookup[pid, reference][m]) for m in METRICS}))
    delta_summary = []
    for candidate, reference in sorted({(r["candidate"], r["reference"]) for r in deltas}):
        selected = [r for r in deltas if (r["candidate"], r["reference"]) == (candidate, reference)]
        for metric in METRICS:
            v = np.asarray([r[metric + "_delta_pp"] for r in selected])
            oriented = -v if metric in ("fpr95", "fixed_fpr") else v
            delta_summary.append(dict(candidate=candidate, reference=reference, metric=metric,
                 mean_delta_pp=float(v.mean()), descriptive_sd_pp=float(v.std(ddof=1)),
                 wins=int(np.sum(oriented > 1e-10)), ties=int(np.sum(np.abs(oriented) <= 1e-10)), losses=int(np.sum(oriented < -1e-10))))
    interactions = []
    for split in splits:
        pid = split["id"]
        interactions.append(dict(partition=pid, **{m + "_gain_difference_pp": 100 * (
             lookup[pid, "fps_conditional"][m] - lookup[pid, "fps_memory"][m]
             - lookup[pid, "dacore_conditional"][m] + lookup[pid, "dacore"][m]) for m in METRICS}))
    write_csv(out / "summary_percent.csv", summary)
    write_csv(out / "paired_deltas_pp.csv", deltas)
    write_csv(out / "paired_delta_summary.csv", delta_summary)
    write_csv(out / "fusion_gain_difference_pp.csv", interactions)
    write_csv(out / "per_class_recall.csv", class_rows)
    write_csv(out / "entity_scores.csv", entity_rows)
    write_csv(out / "alarm_transitions.csv", transitions)
    dump(out / "status.json", dict(status="complete", completed_partitions=30, total=30))
    output_hashes = {p.relative_to(out).as_posix(): sha(p) for p in out.rglob("*")
                     if p.is_file() and p.name not in ("complete.json", "failed.json")}
    dump(out / "complete.json", dict(status="complete", version=VERSION, files=output_hashes,
         seconds=time.perf_counter() - started, partitions=30, methods=list(METHODS),
         interpretation="descriptive follow-up, shared anomaly cohort; no independent-split inference; all four methods reported"))
    if (out / "failed.json").exists():
        (out / "failed.json").unlink()
    print("COMPLETE:", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("D:/LIBAD_FromScratch"))
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--fps-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--server-run", action="store_true", required=True)
    args = parser.parse_args()
    args.source_run = args.source_run or args.project_root / "outputs/complementary30_fix2"
    args.fps_run = args.fps_run or args.project_root / "outputs/baselines30_fps_padim64_v1"
    args.output = args.output or args.project_root / "outputs/fps_conditional30_v1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        import numpy as np
        import sklearn
        run(args)
    except Exception:
        # Never write into an immutable source run, even on a preflight error.
        out = args.output.resolve()
        protected = (args.source_run.resolve(), args.fps_run.resolve())
        if (out / "protocol.json").exists() and all(out != p and p not in out.parents for p in protected):
            dump(out / "failed.json", dict(status="failed", traceback=traceback.format_exc()))
        raise
