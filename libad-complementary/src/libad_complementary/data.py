"""Raw frozen-feature pool and entity-level partitions; no learned TEST transform."""
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from .artifacts import ROOT, read, rows, dump, table, digest, fingerprint

MODS = ("vis_a", "vis_b", "xray_l")


class IndexedArray:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        first, *tail = index if isinstance(index, tuple) else (index,)
        if isinstance(first, (int, np.integer)):
            a, i = self.items[int(first)]
            return a[(i, *tail)]
        ids = np.arange(len(self))[first]
        return np.stack([self[int(i)] for i in np.asarray(ids).reshape(-1)])[(slice(None), *tail)]


class FeaturePool:
    def __init__(self, paths, open_arrays=True):
        self.paths = paths
        ni = read(Path(paths["normal_cache"]) / "index.json")
        ti = read(Path(paths["test_cache"]) / "index.json")
        if ni.get("smoke") is not False or ni.get("test_images_read") is not False:
            raise ValueError("Full raw normal cache required")
        if ti.get("status") != "complete" or ti.get("smoke") is not False:
            raise ValueError("Complete original TEST-source raw cache required")
        for key in ("grid", "dim", "split_sha256", "model_sha256", "weight_config_sha256", "extractor_sha256"):
            if key not in ni or ni[key] != ti.get(key):
                raise ValueError("Cache provenance mismatch: " + key)
        for key in ("processor_sha256", "extraction_recipe"):
            if ni.get(key)!=ti.get(key):
                raise ValueError("Cache extraction recipe mismatch: "+key)
        if ni["grid"] != [40, 32] or ni["dim"] != 384:
            raise ValueError("Expected 1280x384 raw token features")
        teacher_record=next(r for r in read(ROOT/"vendor/provenance.json")["files"] if r["destination"]=="feature_extractor.py")
        allowed_extractors={teacher_record["source_sha256"],teacher_record["destination_sha256"]}
        if ni["extractor_sha256"] not in allowed_extractors:
            raise ValueError("Unrecognized historical/new teacher extractor fingerprint")
        if not all(s in ni.get("preprocessing", "") for s in ("bf16", "official")) or "raw official" not in ti.get("normalization", ""):
            raise ValueError("Split-fitted or undocumented features are forbidden")
        self.original_normal_index = ni
        self.records, self.locations = {}, {m: {} for m in MODS}
        for part, root, records, count in (("train", paths["normal_cache"], ni["rows"]["train"], 197),
                ("val", paths["normal_cache"], ni["rows"]["val"], 55),
                ("test", paths["test_cache"], ti["rows"], 492)):
            if len(records) != count:
                raise ValueError("Cache index length differs")
            arrays = {}
            if open_arrays:
                for m in MODS:
                    a = np.load(Path(root) / f"{part}_{m}.npy", mmap_mode="r", allow_pickle=False)
                    if a.shape != (count, 1280, 384) or a.dtype != np.float16:
                        raise ValueError(f"Cache shape/dtype mismatch: {part}/{m}")
                    arrays[m] = a
            for i, r in enumerate(records):
                key = r["sample_key"]
                if key in self.records:
                    raise ValueError("Duplicate entity: " + key)
                r = dict(r)
                r["label_idx"] = int(r["label_idx"])
                if r["source"] not in ("normal", "anomaly") or (r["label_idx"] == 0) != (r["source"] == "normal"):
                    raise ValueError("Source/label mismatch: " + key)
                self.records[key] = r
                for m, a in arrays.items():
                    self.locations[m][key] = (a, i)
        if len(self.records) != 744 or sum(r["source"] == "normal" for r in self.records.values()) != 361:
            raise ValueError("Need all 744 entities: 361 normal, 383 anomaly")

    def view(self, keys):
        return {m: IndexedArray([self.locations[m][key] for key in keys]) for m in MODS}

    def split(self, split, head=False):
        keys = {s: list(split[s]) for s in ("train", "val", "test")}
        # Retain the historical anchor head's cache order, including statistics sampling.
        if head and split["id"] == "h7345":
            for s in ("train", "val"):
                ordered = read(ROOT/"splits/anchor_head_order.json")[s]
                if set(ordered) != set(keys[s]):
                    raise ValueError("Historical7345 cache membership differs")
                keys[s] = ordered
        return keys


def validate_split(split, pool):
    parts = {s: split[s] for s in ("train", "val", "test")}
    flat = [k for keys in parts.values() for k in keys]
    if len(flat) != 744 or len(set(flat)) != 744 or set(flat) != set(pool.records):
        raise ValueError("Split must partition all entities exactly once")
    if [len(parts[s]) for s in ("train", "val", "test")] != [197, 55, 492]:
        raise ValueError("Expected197/55/492 entities")
    if any(pool.records[k]["source"] != "normal" for s in ("train", "val") for k in parts[s]):
        raise ValueError("Anomalies forbidden in fitting/calibration")
    if sum(pool.records[k]["source"] == "normal" for k in parts["test"]) != 109:
        raise ValueError("TEST must contain109 normals and383 anomalies")


def generate_splits(pool, paths, protocol, out):
    """Preserve exact historical tables; two new families are fixed before scoring."""
    result, seen, canonical = [], set(), {}
    for seed in protocol["historical_split_seeds"]:
        path = Path(paths["historical_split_dir"]) / f"LIBAD_normal70base_val15normal_seed{seed}.csv"
        records = rows(path)
        for r in records:
            actual = pool.records.get(r["sample_key"])
            if actual is None or any(str(r[k]) != str(actual[k]) for k in ("class_name", "sample_name", "source", "label_idx")):
                raise ValueError("Historical split identity mismatch")
            # Legacy feature indexes omit source_idx. Recover it by entity key
            # from the bundled original split tables, never from cache row order.
            source_idx = int(r["source_idx"])
            if r["sample_key"] in canonical and canonical[r["sample_key"]]["source_idx"] != source_idx:
                raise ValueError("Historical source index differs across splits")
            if "source_idx" in actual and int(actual["source_idx"]) != source_idx:
                raise ValueError("Cache/historical source index mismatch")
            canonical[r["sample_key"]] = dict(actual, source_idx=source_idx)
        result.append({"id": f"h{seed}", "family": "historical", "split_seed": seed,
                       "source_sha256": digest(path),
                       **{s: [r["sample_key"] for r in records if r["split"] == s] for s in ("train", "val", "test")}})
    if set(canonical) != set(pool.records):
        raise ValueError("Historical tables must cover the full feature pool")
    normals = sorted((r for r in canonical.values() if r["source"] == "normal"), key=lambda r: r["source_idx"])
    anomalies = sorted((r for r in canonical.values() if r["source"] == "anomaly"), key=lambda r: r["source_idx"])
    if [r["source_idx"] for r in normals] != list(range(361)) or [r["source_idx"] for r in anomalies] != list(range(383)):
        raise ValueError("Original source indices must cover normal361/anomaly383 exactly")
    strata = [r["class_name"] for r in normals]
    used_seeds = set(protocol["historical_split_seeds"])
    for family, outer in enumerate(protocol["new_family_seeds"], 1):
        rng = np.random.default_rng(outer)
        for i in range(protocol["partitions_per_family"]):
            seed = int(rng.integers(1, 2**31 - 1))
            if seed in used_seeds:
                raise ValueError("Seed collision; explicitly revise protocol before any experiment")
            used_seeds.add(seed)
            tr_pool, te = train_test_split(list(range(361)), train_size=.7, random_state=seed, shuffle=True, stratify=strata)
            tr, va = train_test_split(tr_pool, test_size=.15/.7, random_state=seed, shuffle=True,
                                     stratify=[strata[j] for j in tr_pool])
            result.append({"id": f"f{family}_{i:02d}", "family": f"family{family}", "family_seed": outer,
                           "split_seed": seed, "train": [normals[j]["sample_key"] for j in tr],
                           "val": [normals[j]["sample_key"] for j in va],
                           "test": [normals[j]["sample_key"] for j in te] + [r["sample_key"] for r in anomalies]})
    memberships = []
    for split in result:
        validate_split(split, pool)
        sig = fingerprint({s: sorted(split[s]) for s in ("train", "val", "test")})
        if sig in seen:
            raise ValueError("Duplicate data membership across partitions")
        seen.add(sig)
        split["membership_sha256"] = sig
        for s in ("train", "val", "test"):
            memberships.extend(dict(partition=split["id"], family=split["family"], split=s, order=i,
                                    sample_key=k, class_name=pool.records[k]["class_name"],
                                    label_idx=pool.records[k]["label_idx"]) for i, k in enumerate(split[s]))
    if len(result) != 30 or not set(protocol["repeat_partitions"]) <= {s["id"] for s in result}:
        raise ValueError("Expected30 unique partitions and predefined repeat subset")
    dump(Path(out) / "splits.json", result)
    table(Path(out) / "memberships.csv", memberships)
    return result


def cache_hashes(paths):
    files = []
    for key, parts in (("normal_cache", ("train", "val")), ("test_cache", ("test",))):
        root = Path(paths[key])
        files.append(root / "index.json")
        files.extend(root / f"{s}_{m}.npy" for s in parts for m in MODS)
    result={}
    for i,p in enumerate(files,1):
        print(f"CACHE SHA256 {i}/{len(files)}: {p}",flush=True)
        result[str(p)]=digest(p)
    return result
