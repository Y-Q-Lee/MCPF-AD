"""Server-only X-ray/VIS misalignment stress test for frozen group-holdout fits.

Only low-resolution X-ray L is translated after the official 640x512 resize;
the image is then re-encoded by the same frozen local DINOv3 teacher. VIS inputs,
all fitted models, validation normalization, and alarm thresholds remain fixed.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


SCRIPT_VERSION = "xray-misalignment-cached-reload-gate-20261208"
OFFSETS = [(0, 0)] + [(dx, 0) for dx in (-4, -2, -1, 1, 2, 4)] + \
          [(0, dy) for dy in (-4, -2, -1, 1, 2, 4)]


def add_project(project_root: Path) -> None:
    src = project_root / "libad-complementary" / "src"
    if not (src / "libad_complementary" / "__init__.py").is_file():
        raise FileNotFoundError("Expected project package source: " + str(src))
    sys.path.insert(0, str(src))
    import libad_complementary
    if Path(libad_complementary.__file__).resolve().parent != src.resolve() / "libad_complementary":
        raise ValueError("Another libad_complementary package was already imported")


def reflect_translate(image, dx: int, dy: int):
    h, w = image.shape
    px, py = abs(dx), abs(dy)
    padded = np.pad(image, ((py, py), (px, px)), mode="reflect")
    x0, y0 = px - dx, py - dy
    result = padded[y0:y0 + h, x0:x0 + w]
    if result.shape != image.shape:
        raise ValueError("Translation output shape changed")
    return np.ascontiguousarray(result)


def robust_scores(d, x, cal):
    return ((np.asarray(d, dtype=np.float64) - cal["d"]["center"]) / cal["d"]["scale"] +
            (np.asarray(x, dtype=np.float64) - cal["x"]["center"]) / cal["x"]["scale"]) / 2.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, required=True,
                   help="D:/LIBAD_FromScratch")
    p.add_argument("--source-run", type=Path, required=True,
                   help="Existing outputs/complementary30_fix2 run with raw features")
    p.add_argument("--group-run", type=Path, required=True,
                   help="Completed output from run_libad_group_holdout_onefile.py")
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="D:/ElectrodeResearch/LIBAD")
    p.add_argument("--weights-dir", type=Path, required=True,
                   help="Local DINOv3 ViT-S/16 directory; no online download")
    p.add_argument("--output", type=Path, required=True,
                   help="New output directory; shifted feature scratch data is kept on failure")
    p.add_argument("--server-run", action="store_true", required=True)
    a = p.parse_args()
    for field in ("project_root", "source_run", "group_run", "dataset_root", "weights_dir", "output"):
        setattr(a, field, getattr(a, field).resolve())
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    add_project(a.project_root)

    from libad_complementary.artifacts import digest, dump, fingerprint, read, rows, table, verified, environment
    from libad_complementary.data import FeaturePool, IndexedArray, cache_hashes
    from libad_complementary import conditional, dacore
    from libad_complementary.extraction import image_path, local_teacher
    from libad_complementary.evaluation import metrics

    source_plan_path = a.source_run / "plan.json"
    group_plan_path = a.group_run / "plan.json"
    group_complete_path = a.group_run / "complete.json"
    for path in (source_plan_path, group_plan_path, group_complete_path):
        if not path.is_file():
            raise FileNotFoundError("Required frozen input missing: " + str(path))
    source_plan, group_plan = read(source_plan_path), read(group_plan_path)
    package = (a.project_root / "libad-complementary").resolve()
    # The primary runner resolves relative split paths against its package ROOT,
    # not the terminal cwd. Preserve the frozen plan and resolve only at use sites.
    split_dir = Path(source_plan["paths"]["historical_split_dir"])
    if not split_dir.is_absolute():
        split_dir = package / split_dir
    manifest_path = split_dir.resolve() / "LIBAD_normal70base_val15normal_seed7345.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError("Historical split manifest missing from package: " + str(manifest_path))
    records = rows(manifest_path)
    if len(records) != 744 or len({r["sample_key"] for r in records}) != 744:
        raise ValueError("Historical manifest must contain 744 unique entities")
    if not a.dataset_root.is_dir():
        raise FileNotFoundError("Dataset root missing: " + str(a.dataset_root))
    for record in records:
        image_path(a.dataset_root, record, "L")
    print("PREFLIGHT SPLIT", manifest_path, "entities", len(records), flush=True)
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError("Output directory is nonempty; preserve it and choose a new path")
    # Inspect cheap teacher metadata BEFORE hashing the multi-GiB feature caches.
    provenance = read(Path(source_plan["paths"]["normal_cache"]) / "index.json")
    if digest(manifest_path) != provenance.get("split_sha256"):
        raise ValueError("Raw image manifest differs from frozen cache provenance")
    weight_audit = []
    for filename, field in (("model.safetensors", "model_sha256"), ("config.json", "weight_config_sha256"),
                            ("preprocessor_config.json", "processor_sha256")):
        q = a.weights_dir / filename
        if not q.is_file():
            raise FileNotFoundError("Manually provide local teacher file: " + str(q))
        expected = provenance.get(field)
        # Some original caches predate recording processor_sha256.
        plan_expected = source_plan.get("extractor_provenance", {}).get("normal", {}).get(field)
        if expected and plan_expected and expected != plan_expected:
            raise ValueError("Primary plan and cache disagree on teacher provenance: " + field)
        expected = expected or plan_expected
        actual = digest(q)
        status = "matched" if expected == actual else ("historical_hash_not_recorded" if not expected else "mismatch")
        weight_audit.append({"filename": filename, "path": str(q), "field": field,
                             "expected_sha256":expected, "actual_sha256":actual, "status":status})
        print("TEACHER FILE", filename, status, "expected=", expected, "actual=", actual, flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    dump(a.output / "teacher_file_audit.json", {"version": SCRIPT_VERSION, "files":weight_audit,
         "missing_hash_policy":"Only absent processor hash may proceed to exact original-batch raw-feature reproduction; known mismatches stop"})
    invalid_weights = [r for r in weight_audit if r["status"] == "mismatch" or
                       (r["status"] == "historical_hash_not_recorded" and r["filename"] != "preprocessor_config.json")]
    if invalid_weights:
        raise ValueError("Teacher provenance failed; inspect " + str(a.output / "teacher_file_audit.json") +
                         ". Use original local teacher files; no hash bypass is enabled.")
    if fingerprint({k:v for k,v in group_plan.items() if k != "plan_id"}) != group_plan.get("plan_id"):
        raise ValueError("Group plan fingerprint differs")
    if read(group_complete_path).get("status") != "complete":
        raise ValueError("Group-holdout scoring must be complete before the stress test")
    if len(group_plan.get("folds", [])) != 11:
        raise ValueError("Expected exactly 11 frozen group folds")
    if group_plan.get("source_plan_sha256") != digest(source_plan_path):
        raise ValueError("Group experiment used a different primary plan")
    primary_receipt = a.source_run / "suite_complete.json"
    if not primary_receipt.is_file() or group_plan.get("source_receipt_sha256") != digest(primary_receipt):
        raise ValueError("Primary completion receipt differs from frozen group plan")
    required_sources = ["src/libad_complementary/" + name + ".py" for name in
                        ("artifacts", "conditional", "dacore", "data")]
    required_sources += ["vendor/" + name for name in ("memory_bank.py", "decision_fusion.py", "provenance.json")]
    for name in required_sources:
        expected = source_plan.get("source_hashes", {}).get(name)
        if expected is None or digest(package / name) != expected:
            raise ValueError("Frozen primary source missing or changed: " + name)
    teacher_provenance = next(r for r in read(package / "vendor/provenance.json")["files"]
                              if r["destination"] == "feature_extractor.py")
    if digest(package / "vendor/feature_extractor.py") != teacher_provenance["destination_sha256"]:
        raise ValueError("Frozen teacher implementation differs from vendor provenance")
    barrier = read(a.group_run / "calibration_barrier.json")
    if barrier.get("plan_id") != group_plan["plan_id"] or barrier.get("all_folds_fitted") is not True:
        raise ValueError("Group calibration freeze barrier differs")
    if read(group_complete_path).get("plan_id") != group_plan["plan_id"]:
        raise ValueError("Group completion receipt and plan differ")
    for fold in group_plan["folds"]:
        name = fold["fold"]
        fit_dir = a.group_run / "fits" / name
        score_dir = a.group_run / "scores" / name
        for folder, stage in ((fit_dir, "fit"), (score_dir, "score")):
            signature = fingerprint({"plan_id": group_plan["plan_id"], "fold": name, "stage": stage})
            if not verified(folder, signature):
                raise ValueError("Missing frozen group artifact: " + str(folder))
        if digest(fit_dir / "complete.json") != barrier.get("fit_receipts", {}).get(name):
            raise ValueError("Fit changed after calibration barrier: " + name)
        if digest(fit_dir / "calibration.json") != barrier.get("calibration_sha256", {}).get(name):
            raise ValueError("Calibration changed after freeze: " + name)
    paths = source_plan["paths"]
    if cache_hashes(paths) != source_plan["cache_sha256"]:
        raise ValueError("Frozen source feature cache hash mismatch")
    pool = FeaturePool(paths)
    if len(pool.records) != 744:
        raise ValueError("Expected all 744 LIBAD entities")
    if not a.dataset_root.is_dir():
        raise FileNotFoundError("Dataset root missing: " + str(a.dataset_root))
    for filename in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (a.weights_dir / filename).is_file():
            raise FileNotFoundError("Manually provide exact local DINOv3 ViT-S/16 files; missing " +
                                    str(a.weights_dir / filename))

    plan = {"version": SCRIPT_VERSION, "source_plan_id": source_plan.get("plan_id"),
            "script_sha256": digest(Path(__file__)), "source_plan_sha256": digest(source_plan_path),
            "group_plan_sha256": digest(group_plan_path), "group_complete_sha256": digest(group_complete_path),
            "historical_manifest_resolved": str(manifest_path), "historical_manifest_sha256": digest(manifest_path),
            "extraction_source_sha256": digest(package / "src/libad_complementary/extraction.py"),
            "extractor_sha256": digest(package / "vendor/feature_extractor.py"),
            "weights_sha256": {n:digest(a.weights_dir / n) for n in ("config.json","preprocessor_config.json","model.safetensors")},
            "teacher_file_audit": weight_audit,
            "group_plan_id": group_plan["plan_id"], "dataset_root": str(a.dataset_root),
            "weights_dir": str(a.weights_dir), "resize_hw": [640, 512], "grid_hw": [40,32],
            "translation_coordinates": "dx horizontal width axis512; dy vertical height axis640; pixels after resize",
            "baseline": "fresh zero-shift X-ray extraction with same sorted entities and batch2 as every shift; VIS/fits/calibration frozen",
            "original_cached_comparison": "reported separately; never mixed with fresh-zero shift deltas",
            "offsets_xy_pixels_after_resize": [{"dx": dx, "dy": dy} for dx, dy in OFFSETS],
            "boundary": "reflect padding, fixed 640x512 crop; no circular wrap",
            "fixed_state": "fitted model, clean normal-validation normalization and q95 threshold; no recalibration",
            "scope": "synthetic test-time X-ray L to VIS translation; not measured line displacement",
            "group_overlap": "inherits overlapping post-hoc group-holdout folds"}
    plan["plan_id"] = fingerprint(plan)
    dump(a.output / "plan.json", plan)

    by_key = {r["sample_key"]: r for r in records}
    all_keys = sorted(pool.records)
    if set(all_keys) != set(by_key):
        raise ValueError("Raw image manifest and cached feature entities differ")
    for record in records:
        record["label_idx"] = int(record["label_idx"])
        record["source_idx"] = int(record["source_idx"])
    # Verify and record the exact low-resolution X-ray inputs used.
    image_hashes = []
    for i, key in enumerate(all_keys):
        rec = by_key[key]
        path = image_path(a.dataset_root, rec, "L")
        image_hashes.append({"sample_key": key, "path": str(path), "sha256": digest(path)})
        if i % 100 == 0:
            print("HASH X-RAY", i, "/", len(all_keys), flush=True)
    table(a.output / "xray_l_input_hashes.csv", image_hashes)

    import torch
    import tifffile
    from torchvision.transforms import v2

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA server required; no precision fallback")
    conditional.configure(7345, True)
    dump(a.output / "environment.json", environment())
    teacher = local_teacher(a.weights_dir)
    resize = v2.Resize((640, 512), interpolation=v2.InterpolationMode.BICUBIC,
                       antialias=False)
    # Recreate original cache batch membership (including final singleton).
    # This is a bounded server inference gate, not a file-hash equivalence claim.
    original_parts = dict(pool.original_normal_index["rows"])
    original_parts["test"] = read(Path(paths["test_cache"]) / "index.json")["rows"]
    probe_rows = []
    probe_passed = True
    for part in ("train", "val", "test"):
        ordered = original_parts[part]
        starts = sorted({0, ((len(ordered)//2)//2)*2, ((len(ordered)-1)//2)*2})
        for start in starts:
            chunk = ordered[start:start+2]
            images = []
            for rec in chunk:
                raw = tifffile.imread(image_path(a.dataset_root, rec, "L")).astype(np.float32)
                if raw.ndim != 2 or not np.isfinite(raw).all():
                    raise ValueError("Invalid original-batch X-ray image")
                images.append(resize(torch.from_numpy(raw).unsqueeze(0)))
            with torch.inference_mode():
                output = teacher(torch.stack(images))
            values = output.float().cpu().numpy().astype(np.float16)
            for i,rec in enumerate(chunk):
                cache_array, cache_pos = pool.locations["xray_l"][rec["sample_key"]]
                expected = np.asarray(cache_array[cache_pos])
                valid = values[i].shape == expected.shape and np.isfinite(values[i]).all()
                exact = bool(valid and np.array_equal(values[i],expected))
                probe_passed = probe_passed and exact
                probe_rows.append({"part":part,"batch_start":start,"batch_n":len(chunk),
                    "sample_key":rec["sample_key"],"exact_fp16_tokens":exact,
                    "max_abs":float(np.max(np.abs(values[i].astype(np.float32)-expected.astype(np.float32)))) if valid else None})
            print("ORIGINAL CACHE BATCH PROBE",part,start,"/",len(ordered),flush=True)
    table(a.output / "original_batch_feature_probes.csv",probe_rows)
    dump(a.output / "teacher_reproduction_gate.json",{
        "passed":probe_passed,"scope":"first/middle/final original batch per historical cache part; X-ray only; exact FP16 stored tokens",
        "processor_mean":teacher.image_mean.detach().cpu().flatten().tolist(),
        "processor_std":teacher.image_std.detach().cpu().flatten().tolist(),
        "file_hash_equivalence_claim":all(r["status"]=="matched" for r in weight_audit),
        "full_cache_equivalence_claim":False})
    if not probe_passed:
        raise ValueError("Original-batch feature reproduction failed; no shifted experiment started. Inspect original_batch_feature_probes.csv and teacher_reproduction_gate.json")
    key_index = {key: i for i, key in enumerate(all_keys)}
    batch_size = 2
    per_fold = []
    zero_scores = {}
    started_all = time.perf_counter()

    for dx, dy in OFFSETS:
        offset_name = f"dx{dx:+03d}_dy{dy:+03d}"
        offset_dir = a.output / offset_name
        offset_dir.mkdir(exist_ok=False)
        scratch = offset_dir / "xray_l_tokens.npy"
        signature = fingerprint({"plan_id": plan["plan_id"], "offset": [dx, dy], "stage": "extract_and_score"})
        tokens = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.float16,
                                           shape=(len(all_keys), 1280, 384))
        offset_started = time.perf_counter()
        for start in range(0, len(all_keys), batch_size):
            chunk = all_keys[start:start + batch_size]
            images = []
            for key in chunk:
                rec = by_key[key]
                raw = tifffile.imread(image_path(a.dataset_root, rec, "L")).astype(np.float32)
                if raw.ndim != 2 or not np.isfinite(raw).all():
                    raise ValueError("Expected finite 2D X-ray L TIFF: " + key)
                resized = resize(torch.from_numpy(raw).unsqueeze(0)).squeeze(0).numpy()
                shifted = reflect_translate(resized, dx, dy)
                images.append(torch.from_numpy(shifted).unsqueeze(0))
            with torch.inference_mode():
                output = teacher(torch.stack(images))
            if tuple(output.shape) != (len(chunk), 1280, 384) or tuple(teacher.last_grid_size) != (40, 32):
                raise ValueError("DINOv3 output shape changed during shifted extraction")
            values = output.float().cpu().numpy().astype(np.float16)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite shifted X-ray features")
            tokens[start:start + len(chunk)] = values
            if start % 100 == 0 or start + len(chunk) == len(all_keys):
                print("EXTRACT", offset_name, start + len(chunk), "/", len(all_keys), flush=True)
        tokens.flush()
        shifted_hash = digest(scratch)

        offset_rows = []
        for fold in group_plan["folds"]:
            name = fold["fold"]
            fit_dir = a.group_run / "fits" / name
            clean_dir = a.group_run / "scores" / name
            cal = read(fit_dir / "calibration.json")
            keys = fold["test"]
            saved_order = [r["sample_key"] for r in read(clean_dir / "sample_scores.json")]
            if saved_order != keys:
                raise ValueError("Saved held-group score order differs: " + name)
            arr = pool.view(keys)
            arr["xray_l"] = IndexedArray([(tokens, key_index[key]) for key in keys])
            d = dacore.score(arr, fit_dir / "dacore")
            head = conditional.load(fit_dir / "mcpf_head", 7345)
            stats = conditional.load_stats(fit_dir / "mcpf_head")
            constant = conditional.constant_from(fit_dir / "mcpf_head")
            x, _ = conditional.score(head, arr, stats, constant,
                                     int(source_plan["protocol"]["batch_size"]))
            mcpf = robust_scores(d, x, cal)
            y = np.asarray([pool.records[k]["source"] == "anomaly" for k in keys], dtype=np.int64)
            if (dx,dy) == (0,0):
                with np.load(clean_dir / "test_scores.npz", allow_pickle=False) as saved:
                    historical_d, historical_m, historical_x = (saved[k].copy() for k in ("dacore","mcpf","xvis"))
                if d.shape != historical_d.shape or not np.isfinite(d).all() or not np.isfinite(x).all():
                    raise ValueError("Invalid zero-control score arrays: " + name)
                tolerance = float(source_plan["protocol"]["val_reload_tolerance"])
                max_d = float(np.max(np.abs(d-historical_d)))
                comparison = {
                    "dacore_max_abs": max_d, "tolerance": tolerance,
                    "xvis_max_abs":float(np.max(np.abs(x-historical_x))),
                    "mcpf_max_abs":float(np.max(np.abs(mcpf-historical_m))),
                    "fresh_zero_equivalent_to_historical":False,
                    "note":"Fresh zero uses newly batched X-ray features. Historical equivalence is checked separately by reloading ORIGINAL cached inputs, not by imposing its tolerance on fresh-zero scores."}
                dump(offset_dir / (name + "_cached_control.json"), comparison)
                # Reproduce the historical scores with their original cached
                # inputs. Fresh-zero vs old-cache differences are descriptive;
                # translation deltas always use the fresh-zero control.
                original_arr = pool.view(keys)
                reloaded_d = dacore.score(original_arr, fit_dir / "dacore")
                reloaded_x, _ = conditional.score(head, original_arr, stats, constant,
                                                  int(source_plan["protocol"]["batch_size"]))
                reload_diffs = {}
                for label, actual, expected in (("dacore",reloaded_d,historical_d), ("xvis",reloaded_x,historical_x)):
                    if actual.shape != expected.shape or not np.isfinite(actual).all():
                        raise ValueError("Invalid original-cache reload: " + name + "/" + label)
                    reload_diffs[label] = float(np.max(np.abs(actual-expected)))
                reload_passed = all(v <= tolerance for v in reload_diffs.values())
                comparison.update(original_cached_reload_max_abs=reload_diffs,
                                  original_cached_reload_passed=reload_passed,
                                  fresh_zero_within_historical_tolerance=all(comparison[k] <= tolerance for k in
                                      ("dacore_max_abs","xvis_max_abs","mcpf_max_abs")),
                                  historical_dacore_alarm_changes=int(np.sum((d>=cal["threshold_dacore"]) != (historical_d>=cal["threshold_dacore"]))),
                                  historical_mcpf_alarm_changes=int(np.sum((mcpf>=cal["threshold_mcpf"]) != (historical_m>=cal["threshold_mcpf"]))))
                dump(offset_dir / (name + "_cached_control.json"), comparison)
                table(offset_dir / (name + "_fresh_zero_vs_historical.csv"),[
                    {"sample_key":key,"historical_dacore":float(historical_d[i]),"fresh_zero_dacore":float(d[i]),
                     "historical_xvis":float(historical_x[i]),"fresh_zero_xvis":float(x[i]),
                     "historical_mcpf":float(historical_m[i]),"fresh_zero_mcpf":float(mcpf[i])}
                    for i,key in enumerate(keys)])
                if not reload_passed:
                    raise ValueError("ORIGINAL cached inputs fail historical score reload; inspect " + str(offset_dir / (name + "_cached_control.json")))
                print("CACHED RELOAD PASSED",name,"fresh-zero historical max abs",max_d,flush=True)
                del original_arr, reloaded_d, reloaded_x
                zero_scores[name] = (d.copy(),mcpf.copy(),x.copy())
            clean_d, clean_m, clean_x = zero_scores[name]
            if d.shape != clean_d.shape or not np.isfinite(mcpf).all():
                raise ValueError("Invalid paired shifted scores: " + name)
            # DA-Core contains an X-ray memory bank as well as VIS banks.
            # Its score may change under X-ray translation and is measured here.
            entity_rows = []
            for i,key in enumerate(keys):
                entity_rows.append({"sample_key":key,"label":int(y[i]),"fold":name,"dx":dx,"dy":dy,
                    "zero_dacore":float(clean_d[i]),"shift_dacore":float(d[i]),
                    "zero_xvis":float(clean_x[i]),"shift_xvis":float(x[i]),
                    "zero_mcpf":float(clean_m[i]),"shift_mcpf":float(mcpf[i]),
                    "dacore_threshold":cal["threshold_dacore"],"mcpf_threshold":cal["threshold_mcpf"],
                    "zero_alarm":bool(clean_m[i]>=cal["threshold_mcpf"]),
                    "shift_alarm":bool(mcpf[i]>=cal["threshold_mcpf"])})
            table(offset_dir / (name + "_entity_scores.csv"),entity_rows)
            for method, clean, shifted, threshold in (
                ("DA-Core", clean_d, d, cal["threshold_dacore"]),
                ("MCPF-AD", clean_m, mcpf, cal["threshold_mcpf"])):
                clean_metrics = metrics(y, clean, threshold)
                shift_metrics = metrics(y, shifted, threshold)
                row = {"offset": offset_name, "dx": dx, "dy": dy, "fold": name,
                       "test_groups": ";".join(fold["test_groups"]), "method": method,
                       "test_n": len(y), "normal_n": int(np.sum(y == 0)),
                       "anomaly_n": int(np.sum(y == 1)),
                       "clean_auroc": clean_metrics["auroc"], "shift_auroc": shift_metrics["auroc"],
                       "delta_auroc_pp": 100 * (shift_metrics["auroc"] - clean_metrics["auroc"]),
                       "clean_ap": clean_metrics["ap"], "shift_ap": shift_metrics["ap"],
                       "delta_ap_pp": 100 * (shift_metrics["ap"] - clean_metrics["ap"]),
                       "clean_fpr95": clean_metrics["fpr95"], "shift_fpr95": shift_metrics["fpr95"],
                       "delta_fpr95_pp": 100 * (shift_metrics["fpr95"] - clean_metrics["fpr95"]),
                       "clean_fixed_fpr": clean_metrics["fixed_fpr"], "shift_fixed_fpr": shift_metrics["fixed_fpr"],
                       "delta_fixed_fpr_pp": 100 * (shift_metrics["fixed_fpr"] - clean_metrics["fixed_fpr"]),
                       "clean_fixed_recall": clean_metrics["fixed_recall"],
                       "shift_fixed_recall": shift_metrics["fixed_recall"],
                       "delta_fixed_recall_pp": 100 * (shift_metrics["fixed_recall"] - clean_metrics["fixed_recall"]),
                       "threshold_source": "unshifted normal validation; frozen"}
                offset_rows.append(row)
                per_fold.append(row)
            del head, arr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        table(offset_dir / "per_fold_stress.csv", offset_rows)
        dump(offset_dir / "receipt.json", {"signature": signature, "offset": [dx, dy],
             "shifted_feature_sha256": shifted_hash, "rows": len(offset_rows),
             "output_sha256": {p.name:digest(p) for p in offset_dir.glob("*.csv")},
             "seconds_extract_and_score": time.perf_counter() - offset_started,
             "features_fitted": False, "calibration_changed": False})
        # Scratch is a file created by this script; it is removed only after all 22
        # method/fold evaluations and the compact, hash-linked results are saved.
        tokens.flush()
        tokens._mmap.close()
        del tokens
        scratch.unlink()
        print("OFFSET COMPLETE", offset_name, flush=True)

    table(a.output / "per_fold_stress.csv", per_fold)
    summary = []
    for offset_name in [f"dx{dx:+03d}_dy{dy:+03d}" for dx, dy in OFFSETS]:
        for method in ("DA-Core", "MCPF-AD"):
            rows = [r for r in per_fold if r["offset"] == offset_name and r["method"] == method]
            for metric in ("auroc", "ap", "fpr95", "fixed_fpr", "fixed_recall"):
                clean_values = np.asarray([r["clean_" + metric] for r in rows], dtype=np.float64)
                shifted_values = np.asarray([r["shift_" + metric] for r in rows], dtype=np.float64)
                deltas = np.asarray([r["delta_" + metric + "_pp"] for r in rows], dtype=np.float64)
                summary.append({"offset": offset_name, "method": method, "metric": metric,
                    "n_overlapping_folds": len(rows), "clean_mean": float(clean_values.mean()),
                    "shift_mean": float(shifted_values.mean()), "mean_delta_pp": float(deltas.mean()),
                    "fold_sd_delta_pp_descriptive": float(deltas.std(ddof=1)),
                    "inference": "descriptive; overlapping group folds and reused entities"})
    table(a.output / "summary_stress.csv", summary)
    dump(a.output / "complete.json", {"status": "complete", "plan_id": plan["plan_id"],
         "offsets": len(OFFSETS), "folds_per_offset": 11,
         "zero_control_included": True, "nonzero_offsets": len(OFFSETS)-1,
         "comparison_reference": "same-batch fresh zero-shift X-ray features",
         "files": {str(p.relative_to(a.output)).replace(chr(92), "/"):digest(p)
                   for p in a.output.rglob("*") if p.is_file() and p.name != "complete.json"},
         "elapsed_seconds": time.perf_counter() - started_all,
         "claim_scope": "synthetic translation stress; no external or measured production shift"})
    print("COMPLETE", a.output, flush=True)


if __name__ == "__main__":
    main()
