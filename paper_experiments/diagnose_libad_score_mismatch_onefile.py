"""Server-only diagnosis of one cached-vs-raw LIBAD score mismatch.

This script reads one entity's three low-resolution/raw modalities and frozen
features, then compares raw DINO features under the benchmark batch and singleton
contexts. It does not train, change fitted artifacts, or edit an existing run.
Copy to D:/LIBAD_FromScratch/scripts before running on the CUDA server.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path("D:/LIBAD_FromScratch/libad-complementary"))
    p.add_argument("--run-root", type=Path, default=Path("D:/LIBAD_FromScratch/outputs/complementary30_fix2"))
    p.add_argument("--dataset-root", type=Path, default=Path("D:/ElectrodeResearch/LIBAD"))
    p.add_argument("--weights-dir", type=Path, default=Path("D:/ElectrodeResearch/weights/dinov3_vits16"))
    p.add_argument("--partition", default="h4012")
    p.add_argument("--sample-key", default="9_crack/normal/Q33")
    p.add_argument("--failed-worker-dir", type=Path,
                   default=Path("D:/LIBAD_FromScratch/outputs/dacore_mcpf_cost30_v1/h4012/dacore_historical_r01"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--server-run", action="store_true", required=True)
    a = p.parse_args()

    import numpy as np
    import torch
    import joblib
    import tifffile
    from torchvision.transforms import v2
    sys.path.insert(0, str(a.project_root / "src"))
    from libad_complementary import conditional as c, dacore as d
    from libad_complementary.data import FeaturePool
    from libad_complementary.extraction import local_teacher, image_path

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA server required; no CPU fallback.")
    if a.output.exists():
        raise FileExistsError("Output already exists; preserve prior diagnostics: " + str(a.output))
    plan = read(a.run_root / "plan.json")
    source_files = ["src/libad_complementary/conditional.py", "src/libad_complementary/dacore.py",
                    "src/libad_complementary/data.py", "src/libad_complementary/evaluation.py",
                    "src/libad_complementary/extraction.py", "vendor/memory_bank.py",
                    "vendor/decision_fusion.py", "vendor/feature_extractor.py"]
    for rel in source_files:
        if sha(a.project_root / rel) != plan["source_hashes"].get(rel):
            raise ValueError("Frozen source mismatch: " + rel)

    split = next((s for s in read(a.run_root / "splits.json") if s["id"] == a.partition), None)
    if split is None:
        raise ValueError("Unknown partition: " + a.partition)
    if a.sample_key not in split["test"]:
        raise ValueError("Target entity is not in this partition's TEST set.")
    test_index = split["test"].index(a.sample_key)
    benchmark_batch = split["test"][(test_index // 2) * 2:(test_index // 2) * 2 + 2]
    # Current split membership is independent of the original extraction cache.
    normal_root = Path(plan["paths"]["normal_cache"])
    test_root = Path(plan["paths"]["test_cache"])
    normal_index = read(normal_root / "index.json")
    test_index_record = read(test_root / "index.json")
    sources = [("train", normal_root, normal_index["rows"]["train"]),
               ("val", normal_root, normal_index["rows"]["val"]),
               ("test", test_root, test_index_record["rows"])]
    matches = [(part, root, rows, i) for part, root, rows in sources
               for i, r in enumerate(rows) if r["sample_key"] == a.sample_key]
    if len(matches) != 1:
        raise ValueError("Expected one entity across original TRAIN/VAL/TEST caches; found "
                         + str(len(matches)) + " for " + a.sample_key)
    cache_part, cache_root, cache_records, cache_pos = matches[0]
    cache_batch = [cache_records[i]["sample_key"] for i in range((cache_pos // 2) * 2,
                                                                  min((cache_pos // 2) * 2 + 2, len(cache_records)))]
    pool = FeaturePool(plan["paths"])
    for modality in ("vis_a", "vis_b", "xray_l"):
        _, mapped_pos = pool.locations[modality][a.sample_key]
        if mapped_pos != cache_pos:
            raise ValueError("FeaturePool/cache row mismatch: " + modality)
    for key in set(benchmark_batch + cache_batch):
        for suffix in ("A", "B", "L"):
            image_path(a.dataset_root, pool.records[key], suffix)

    prov = plan["extractor_provenance"]["normal"]
    for filename, field in [("model.safetensors", "model_sha256"),
                             ("config.json", "weight_config_sha256"),
                             ("preprocessor_config.json", "processor_sha256")]:
        if prov.get(field) and sha(a.weights_dir / filename) != prov[field]:
            raise ValueError("Local teacher file mismatch: " + filename)

    bank_dir = a.run_root / "fits" / (a.partition + "__bank")
    receipts = read(bank_dir / "complete.json").get("files", {})
    for name in ["vis_bank.pt", "xray_l_bank.pt", "fuser.joblib"]:
        path = bank_dir / name
        if not path.is_file() or sha(path) != receipts.get(name):
            raise ValueError("Frozen fitted artifact mismatch: " + str(path))
    a.output.mkdir(parents=True, exist_ok=False)
    cache_report = dict(partition=a.partition, sample_key=a.sample_key,
                        original_cache_part=cache_part, original_cache_root=str(cache_root),
                        cache_position=cache_pos, cache_count=len(cache_records),
                        frozen_cache_batch=cache_batch, benchmark_batch=benchmark_batch)
    (a.output / "cache_location.json").write_text(json.dumps(cache_report, indent=2), encoding="utf-8")
    print("CACHE LOCATION:", json.dumps(cache_report), flush=True)
    c.configure(plan["protocol"]["train_seed"], True)
    teacher = local_teacher(a.weights_dir)
    resize = v2.Resize((640, 512), interpolation=v2.InterpolationMode.BICUBIC, antialias=False)

    def extract(keys):
        rs = [pool.records[k] for k in keys]
        result, image_receipts = {}, []
        for modality, suffix in [("vis_a", "A"), ("vis_b", "B"), ("xray_l", "L")]:
            items = []
            for r in rs:
                path = image_path(a.dataset_root, r, suffix)
                im = tifffile.imread(path)
                if im.ndim != 2 or not np.isfinite(im).all():
                    raise ValueError("Expected finite grayscale TIFF: " + str(path))
                image_receipts.append(dict(sample_key=r["sample_key"], modality=modality,
                                           path=str(path), sha256=sha(path), dtype=str(im.dtype),
                                           shape="x".join(map(str, im.shape)), minimum=float(im.min()),
                                           maximum=float(im.max())))
                im = im.astype(np.float32)
                if modality != "xray_l":
                    im = im / 255.
                items.append(resize(torch.from_numpy(im).unsqueeze(0)))
            batch = torch.stack(items)
            with torch.inference_mode():
                result[modality] = teacher(batch).float().cpu().numpy().astype(np.float16)
        return result, image_receipts

    # Benchmark ordering, then singleton context, then frozen feature-cache input.
    raw_pair, image_receipts = extract(benchmark_batch)
    raw_single, _ = extract([a.sample_key])
    raw_source, source_receipts = extract(cache_batch)
    image_receipts.extend(source_receipts)
    cached = {}
    for modality in ("vis_a", "vis_b", "xray_l"):
        arr, pos = pool.locations[modality][a.sample_key]
        cached[modality] = np.asarray(arr[pos:pos + 1])

    feature_rows = []
    for modality in ("vis_a", "vis_b", "xray_l"):
        pair_x = raw_pair[modality][benchmark_batch.index(a.sample_key):benchmark_batch.index(a.sample_key) + 1]
        single_x = raw_single[modality]
        cache_x = cached[modality]
        source_x = raw_source[modality][cache_batch.index(a.sample_key):cache_batch.index(a.sample_key) + 1]
        for context, value in [("benchmark_pair", pair_x), ("singleton", single_x),
                               ("original_cache_batch", source_x)]:
            delta = np.abs(value.astype(np.float32) - cache_x.astype(np.float32))
            feature_rows.append(dict(modality=modality, context=context,
                max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                changed_fraction=float(np.count_nonzero(delta) / delta.size),
                cache_norm=float(np.linalg.norm(cache_x.astype(np.float32))),
                feature_norm=float(np.linalg.norm(value.astype(np.float32)))))
        context_delta = np.abs(pair_x.astype(np.float32) - single_x.astype(np.float32))
        feature_rows.append(dict(modality=modality, context="pair_vs_singleton",
            max_abs=float(context_delta.max()), mean_abs=float(context_delta.mean()),
            changed_fraction=float(np.count_nonzero(context_delta) / context_delta.size),
            cache_norm=float(np.linalg.norm(cache_x.astype(np.float32))),
            feature_norm=float(np.linalg.norm(pair_x.astype(np.float32)))))
    write_csv(a.output / "feature_differences.csv", feature_rows)
    write_csv(a.output / "raw_image_receipts.csv", image_receipts)

    bank_dir = a.run_root / "fits" / (a.partition + "__bank")
    receipts = read(bank_dir / "complete.json").get("files", {})
    for name in ["vis_bank.pt", "xray_l_bank.pt", "fuser.joblib"]:
        path = bank_dir / name
        if not path.is_file() or sha(path) != receipts.get(name):
            raise ValueError("Frozen fitted artifact mismatch: " + str(path))
    Bank = d.upstream("memory_bank").PatchMemoryBank
    banks = {}
    for name in ("vis", "xray_l"):
        bank = Bank(**d.bank_config())
        bank.load(bank_dir / (name + "_bank.pt"))
        banks[name] = bank
    fuser = joblib.load(bank_dir / "fuser.joblib")

    def score(arrays, target_index=0):
        def tensor(modality):
            return torch.from_numpy(np.asarray(arrays[modality], dtype=np.float32).copy()).cuda()
        with torch.inference_mode():
            va = banks["vis"].score_tokens_batch(tensor("vis_a"), (40, 32))
            vb = banks["vis"].score_tokens_batch(tensor("vis_b"), (40, 32))
            vis = banks["vis"].image_score_from_map(torch.maximum(va["score_map"], vb["score_map"]))
            xray = banks["xray_l"].score_tokens_batch(tensor("xray_l"), (40, 32))["image_score"]
        raw_scores = np.column_stack([vis.cpu().numpy(), xray.cpu().numpy()])
        return dict(vis=float(vis[target_index].item()), xray_l=float(xray[target_index].item()),
                    dacore=float(fuser.score_samples(raw_scores).astype(np.float32)[target_index]))

    cache_scores = score(cached)
    pair_scores = score({m: raw_pair[m][benchmark_batch.index(a.sample_key):benchmark_batch.index(a.sample_key) + 1]
                         for m in ("vis_a", "vis_b", "xray_l")})
    single_scores = score(raw_single)
    pair_batch_scores = score(raw_pair, benchmark_batch.index(a.sample_key))
    source_batch_scores = score(raw_source, cache_batch.index(a.sample_key))
    cached_pair = {m: np.stack([np.asarray(pool.locations[m][k][0][pool.locations[m][k][1]])
                               for k in benchmark_batch]) for m in cached}
    cached_batch_scores = score(cached_pair, benchmark_batch.index(a.sample_key))
    score_rows = []
    score_file = a.run_root / "scores" / (a.partition + "__real__t" + str(plan["protocol"]["train_seed"]))
    saved_keys = [r["sample_key"] for r in read(score_file / "test_records.json")]
    saved_d = np.load(score_file / "dacore.npy", allow_pickle=False)
    saved_score = float(dict(zip(saved_keys, saved_d))[a.sample_key])
    for context, values in [("frozen_feature_cache", cache_scores), ("benchmark_pair_raw", pair_scores),
                            ("singleton_raw", single_scores),
                            ("benchmark_pair_raw_scored_as_batch", pair_batch_scores),
                            ("original_cache_batch_raw_scored_as_batch", source_batch_scores),
                            ("frozen_cache_scored_as_benchmark_batch", cached_batch_scores)]:
        score_rows.append(dict(context=context, **values, frozen_dacore_reference=saved_score,
                               delta_vs_frozen=float(values["dacore"] - saved_score)))
    if a.failed_worker_dir.exists() and (a.failed_worker_dir / "timing_pass_entity_outputs.csv").is_file():
        with (a.failed_worker_dir / "timing_pass_entity_outputs.csv").open(encoding="utf-8-sig", newline="") as f:
            failed_rows = list(csv.DictReader(f))
        failed = next((r for r in failed_rows if r["sample_key"] == a.sample_key), None)
        if failed:
            score_rows.append(dict(context="failed_timing_pass", vis="", xray_l="",
                                   dacore=float(failed["dacore_score"]), frozen_dacore_reference=saved_score,
                                   delta_vs_frozen=float(failed["dacore_score"]) - saved_score))
    write_csv(a.output / "score_comparison.csv", score_rows)
    report = dict(status="complete", partition=a.partition, sample_key=a.sample_key,
                  test_index=test_index, benchmark_batch=benchmark_batch, cache_position=cache_pos,
                  original_cache_part=cache_part, original_cache_root=str(cache_root),
                  frozen_cache_batch=cache_batch, saved_dacore_reference=saved_score,
                  output_files=["cache_location.json", "feature_differences.csv", "raw_image_receipts.csv", "score_comparison.csv"],
                  note="Diagnostic only. No training, fitted artifact modification, or threshold change.")
    (a.output / "diagnosis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
