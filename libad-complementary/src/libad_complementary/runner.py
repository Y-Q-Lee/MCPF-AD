"""Explicit prepare -> normal fits -> frozen calibration -> TEST -> tables queue."""
import argparse
import gc
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from .artifacts import ROOT,read,dump,table,digest,fingerprint,source_hashes,complete,verified,environment
from .data import FeaturePool,cache_hashes,generate_splits,validate_split
from .evaluation import calibrate,summarize,finite


def jobs(protocol,splits):
    result=[]
    for split in splits:
        seeds=[protocol["train_seed"]]
        if split["id"] in protocol["repeat_partitions"]:
            seeds+=protocol["extra_train_seeds"]
        for seed in seeds:
            conditions=protocol["conditions"] if seed==protocol["train_seed"] else protocol["repeat_conditions"]
            for condition in conditions:
                result.append(dict(run_id=f"{split['id']}__{condition}__t{seed}",partition=split["id"],
                    family=split["family"],condition=condition,train_seed=seed,
                    cohort="main30" if seed==protocol["train_seed"] else "seed_repeat"))
    return result


def state(a):
    protocol=read(a.protocol)
    paths=read(a.paths)
    out=Path(paths["output"])
    plan=read(out/"plan.json")
    if fingerprint({k:v for k,v in plan.items() if k!="plan_id"})!=plan["plan_id"]:
        raise ValueError("Plan fingerprint changed")
    if plan["protocol"]!=protocol or plan["paths"]!=paths or plan["source_hashes"]!=source_hashes():
        raise ValueError("Frozen protocol, paths or source changed; use a new output root")
    if digest(out/"splits.json")!=plan["splits_sha256"]:
        raise ValueError("Frozen split file changed")
    return protocol,paths,out,plan,read(out/"splits.json")


def stage_signature(plan,name):
    return fingerprint(dict(plan_id=plan["plan_id"],stage=name))


def cache_stat_snapshot(paths):
    result={}
    for key,parts in (("normal_cache",("train","val")),("test_cache",("test",))):
        root=Path(paths[key])
        for p in [root/"index.json"]+[root/f"{s}_{m}.npy" for s in parts for m in ("vis_a","vis_b","xray_l")]:
            stat=p.stat()
            result[str(p)]=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)
    return result


def prepare(a):
    p,paths=read(a.protocol),read(a.paths)
    for record in read(ROOT/"vendor"/"provenance.json")["files"]:
        if digest(ROOT/"vendor"/record["destination"])!=record["destination_sha256"]:
            raise ValueError("Vendored upstream source changed: "+record["destination"])
    for record in read(ROOT/"splits/provenance.json")["files"]:
        if digest(ROOT/"splits"/record["file"])!=record["sha256"]:
            raise ValueError("Bundled historical split changed")
    out=Path(paths["output"])
    if (out/"plan.json").exists():
        _,_,_,plan,_=state(a)
        if cache_hashes(paths)!=plan["cache_sha256"]:
            raise ValueError("Cached input changed")
        if environment()!=plan["environment"]:
            raise ValueError("Execution environment changed")
        print("Existing frozen plan verified; no overwrite",flush=True)
        return
    if out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty unprepared output; inspect or select fresh output")
    out.mkdir(parents=True,exist_ok=True)
    pool=FeaturePool(paths,open_arrays=False)
    splits=generate_splits(pool,paths,p,out)
    tasks=jobs(p,splits)
    plan=dict(protocol=p,paths=paths,source_hashes=source_hashes(),cache_sha256=cache_hashes(paths),
              cache_stats=cache_stat_snapshot(paths),environment=environment(),splits_sha256=digest(out/"splits.json"),
              head_jobs=tasks,bank_fits=30,head_fits=len(tasks),test_scored=False,
              scope="All744 source entities;197 normalTRAIN,55 normalVAL,492TEST incl383 anomalies per partition",
              training_control="real/shuffledTRAIN/constantTRAINmean; validation/test use own X except mean condition",
              historical_parity="membership preserved; strict backend v1 refits, not a claimed bitwise replay of historical scores",
              extractor_provenance={"normal":read(Path(paths["normal_cache"])/"index.json"),
                                    "test":read(Path(paths["test_cache"])/"index.json")})
    if len(tasks)!=96:
        raise ValueError("Default plan must contain96 head fits")
    plan["plan_id"]=fingerprint(plan)
    dump(out/"plan.json",plan)
    (out/"environment.freeze.txt").write_text("\n".join(plan["environment"]["packages"])+"\n",encoding="utf-8")
    table(out/"job_plan.csv",tasks)
    from .dacore import bank_config
    dump(out/"bank_configuration.json",bank_config())
    print(f"PLAN FROZEN:30 banks, {len(tasks)} heads; no TEST scores computed",flush=True)


def verify_cached_input_stats(paths,plan):
    if cache_stat_snapshot(paths)!=plan["cache_stats"]:
        raise ValueError("Cache file size/time changed; re-verify hashes with prepare before continuing")


def worker(a):
    p,paths,out,plan,splits=state(a)
    verify_cached_input_stats(paths,plan)
    import torch
    from . import conditional,dacore
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA server required")
    split=next(s for s in splits if s["id"]==a.partition)
    pool=FeaturePool(paths)
    validate_split(split,pool)
    is_bank=a.kind=="bank"
    job=next((j for j in plan["head_jobs"] if j["run_id"]==a.run_id),None) if not is_bank else None
    if not is_bank and (job is None or job["partition"]!=a.partition):
        raise ValueError("Job not present in frozen plan")
    name=split["id"]+"__bank" if is_bank else job["run_id"]
    phase="fits" if a.action=="fit" else "branch_scores"
    folder=out/phase/name
    sig=stage_signature(plan,phase+"/"+name)
    if verified(folder,sig):
        print("VERIFIED COMPLETE",folder,flush=True)
        return
    if a.action=="score":
        require_barrier(out,plan)
        if not verified(out/"fits"/name,stage_signature(plan,"fits/"+name)):
            raise ValueError("Frozen fit artifact missing")
    folder.mkdir(parents=True,exist_ok=False)
    conditional.configure(p["bank_seed"] if is_bank else job["train_seed"],p["strict_determinism"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    begin=time.perf_counter()
    keys=pool.split(split,head=not is_bank)
    va=pool.view(keys["val"])
    fit_folder=out/"fits"/name
    if a.action=="fit":
        tr=pool.view(keys["train"])
        val=dacore.fit(tr,va,p,folder) if is_bank else conditional.fit(tr,va,keys["train"],job["condition"],job["train_seed"],p,folder)
        np.save(folder/"val.npy",finite(val,55))
        dump(folder/"val_keys.json",keys["val"])
        if not is_bank:
            head_for_count=conditional.load(folder,job["train_seed"])
            dump(folder/"model_cost.json",dict(trainable_parameters=sum(t.numel() for t in head_for_count.parameters()),
                checkpoint_bytes=(folder/"last.pt").stat().st_size,teacher_parameters_included=False))
            del head_for_count
    else:
        te=pool.view(keys["test"])
        if is_bank:
            actual=dacore.score(va,fit_folder)
            # Reproduction gate must pass BEFORE TEST feature scoring.
            check_val(actual,keys["val"],fit_folder,p,folder)
            values=dacore.score(te,fit_folder)
        else:
            head=conditional.load(fit_folder,job["train_seed"])
            stats=conditional.load_stats(fit_folder)
            constant=conditional.constant_from(fit_folder)
            actual,_=conditional.score(head,va,stats,constant,p["batch_size"])
            check_val(actual,keys["val"],fit_folder,p,folder)
            values,_=conditional.score(head,te,stats,constant,p["batch_size"])
        np.save(folder/"test.npy",finite(values,492))
        dump(folder/"test_keys.json",keys["test"])
    torch.cuda.synchronize()
    dump(folder/"timing.json",dict(seconds=time.perf_counter()-begin,stage_type=phase,
        shared_bank=is_bank,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        scope="cached-feature fit+normalVAL" if a.action=="fit" else "frozen VAL reproduction + TEST scoring",
        teacher_extraction_included=False))
    complete(folder,sig)


def check_val(actual,keys,fit,p,out):
    if keys!=read(fit/"val_keys.json"):
        raise ValueError("VAL entity order changed")
    expected=np.load(fit/"val.npy",allow_pickle=False)
    actual=finite(actual,55)
    delta=float(np.max(np.abs(expected-actual)))
    passed=delta<=p["val_reload_tolerance"]
    dump(out/"val_reproduction.json",dict(max_abs=delta,tolerance=p["val_reload_tolerance"],passed=passed))
    if not passed:
        raise ValueError("Frozen VAL reproduction failed; TEST not scored in this job")


def verify_all_fits(out,plan):
    names=[s+"__bank" for s in sorted({j["partition"] for j in plan["head_jobs"]})]+[j["run_id"] for j in plan["head_jobs"]]
    receipts={}
    for name in names:
        folder=out/"fits"/name
        if not verified(folder,stage_signature(plan,"fits/"+name)):
            raise ValueError("Required normal fit missing: "+name)
        receipts[name]=digest(folder/"complete.json")
    return receipts


def freeze(a):
    p,paths,out,plan,splits=state(a)
    verify_cached_input_stats(paths,plan)
    receipts=verify_all_fits(out,plan)
    barrier=out/"calibration_barrier.json"
    if barrier.exists():
        require_barrier(out,plan)
        print("Calibration barrier already frozen",flush=True)
        return
    frozen={}
    for job in plan["head_jobs"]:
        bank=out/"fits"/(job["partition"]+"__bank")
        head=out/"fits"/job["run_id"]
        dk=read(bank/"val_keys.json");xk=read(head/"val_keys.json")
        if set(dk)!=set(xk) or len(set(dk))!=55:
            raise ValueError("Unpaired calibration entities")
        dmap=dict(zip(dk,np.load(bank/"val.npy",allow_pickle=False)))
        xmap=dict(zip(xk,np.load(head/"val.npy",allow_pickle=False)))
        keys=sorted(dmap)
        cal=calibrate([dmap[k] for k in keys],[xmap[k] for k in keys],p)
        cal["keys"]=keys
        cal["identity"]=job
        dest=out/"calibrations"/(job["run_id"]+".json")
        dump(dest,cal)
        frozen[job["run_id"]]=digest(dest)
    dump(barrier,dict(plan_id=plan["plan_id"],fit_receipts=receipts,calibration_sha256=frozen,
                      all_normal_fits_frozen=True,test_scored_before_barrier=False))
    print("ALL FITS AND NORMAL VAL CALIBRATIONS FROZEN; TEST stage now allowed",flush=True)


def require_barrier(out,plan):
    barrier=read(out/"calibration_barrier.json")
    if barrier["plan_id"]!=plan["plan_id"] or not barrier["all_normal_fits_frozen"]:
        raise ValueError("Invalid TEST barrier")
    # Receipt digests are cheap here; full artifact hashes are checked by the queue once per phase.
    for name,sha in barrier["fit_receipts"].items():
        if digest(out/"fits"/name/"complete.json")!=sha:
            raise ValueError("Fit receipt changed after freeze")
    for name,sha in barrier["calibration_sha256"].items():
        if digest(out/"calibrations"/(name+".json"))!=sha:
            raise ValueError("Calibration changed after freeze")


def assemble(a):
    p,paths,out,plan,splits=state(a)
    require_barrier(out,plan)
    pool=FeaturePool(paths,open_arrays=False)
    for job in plan["head_jobs"]:
        folder=out/"scores"/job["run_id"]
        sig=stage_signature(plan,"scores/"+job["run_id"])
        if verified(folder,sig):
            continue
        bank=out/"branch_scores"/(job["partition"]+"__bank")
        head=out/"branch_scores"/job["run_id"]
        for name,src in ((job["partition"]+"__bank",bank),(job["run_id"],head)):
            if not verified(src,stage_signature(plan,"branch_scores/"+name)):
                raise ValueError("Frozen branch score missing")
        keys=read(bank/"test_keys.json")
        xkeys=read(head/"test_keys.json")
        if set(keys)!=set(xkeys) or len(set(keys))!=492:
            raise ValueError("Unpaired TEST entities")
        xmap=dict(zip(xkeys,np.load(head/"test.npy",allow_pickle=False)))
        folder.mkdir(parents=True,exist_ok=False)
        np.save(folder/"dacore.npy",np.load(bank/"test.npy",allow_pickle=False))
        np.save(folder/"xvis.npy",np.asarray([xmap[k] for k in keys]))
        dump(folder/"test_records.json",[pool.records[k] for k in keys])
        dump(folder/"identity.json",job)
        complete(folder,sig)


def launch(a,action,kind,partition,run_id=None):
    cmd=[sys.executable,"-m","libad_complementary.runner","worker","--paths",str(a.paths),"--protocol",str(a.protocol),
         "--server-run","--action",action,"--kind",kind,"--partition",partition]
    if run_id:
        cmd += ["--run-id",run_id]
    output=Path(read(a.paths)["output"])
    logs=output/"logs"
    logs.mkdir(parents=True,exist_ok=True)
    stamp=time.time_ns()
    label=f"{action}_{run_id or partition+'__bank'}_{stamp}"
    with (logs/(label+".log")).open("w",encoding="utf-8",newline="") as log:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                              encoding="utf-8",errors="replace",env=dict(os.environ,PYTHONIOENCODING="utf-8"))
        for line in proc.stdout:
            print(line,end="",flush=True)
            log.write(line)
            log.flush()
        if proc.wait():
            raise RuntimeError("Stage failed; preserve output and log: "+str(logs/(label+".log")))


def queue(a):
    prepare(a)
    p,paths,out,plan,splits=state(a)
    # Quick deterministic backward replay is a separate server gate; no TEST access.
    from .checks import replay
    replay(p,paths,out,plan,splits)
    target_splits=[s for s in splits if not a.pilot or s["id"]=="h7345"]
    target_jobs=[j for j in plan["head_jobs"] if not a.pilot or
                 (j["partition"]=="h7345" and j["condition"]=="real" and j["cohort"]=="main30")]
    for split in target_splits:
        launch(a,"fit","bank",split["id"])
        for job in target_jobs:
            if job["partition"]==split["id"]:
                launch(a,"fit","head",split["id"],job["run_id"])
    if a.pilot:
        print("PILOT COMPLETE:anchor normalTRAIN/VAL only; inspect curves/timings/replay before full queue",flush=True)
        return
    freeze(a)
    verify_all_fits(out,plan)
    # Re-hash cached inputs before the first TEST phase (also on explicit resume).
    if cache_hashes(paths)!=plan["cache_sha256"]:
        raise ValueError("Cache integrity changed before TEST")
    for split in splits:
        launch(a,"score","bank",split["id"])
        for job in plan["head_jobs"]:
            if job["partition"]==split["id"]:
                launch(a,"score","head",split["id"],job["run_id"])
    assemble(a)
    summarize(out,p)
    dump(out/"suite_complete.json",dict(plan_id=plan["plan_id"],partitions=30,heads=96,banks=30,
         tables={f.name:digest(f) for f in (out/"tables").iterdir() if f.is_file()}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","run","freeze","summarize","worker"))
    parser.add_argument("--paths",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,default=ROOT/"configs/protocol.json")
    parser.add_argument("--server-run",action="store_true",help="Explicit acknowledgement: execute only on research CUDA server")
    parser.add_argument("--pilot",action="store_true",help="Fit anchor bank+real head only; no TEST or complete summary")
    parser.add_argument("--kind",choices=("bank","head"))
    parser.add_argument("--action",choices=("fit","score"))
    parser.add_argument("--partition")
    parser.add_argument("--run-id")
    a=parser.parse_args()
    if not a.server_run:
        parser.error("Research commands require --server-run; laptop static checks only")
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    if a.command=="prepare":prepare(a)
    elif a.command=="run":queue(a)
    elif a.command=="freeze":freeze(a)
    elif a.command=="worker":worker(a)
    else:
        p,_,out,plan,_=state(a)
        require_barrier(out,plan)
        assemble(a)
        summarize(out,p)


if __name__=="__main__":
    main()
