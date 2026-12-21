"""Isolated, immutable extension of a completed suite. Never mutate original outputs."""
import argparse
import collections
import gc
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from .artifacts import ROOT,read,dump,table,digest,fingerprint,complete,verified,environment,source_hashes
from .evaluation import calibrate,combine,metrics,METRICS,finite
from .data import FeaturePool,validate_split,cache_hashes


def receipt(folder,names):
    rec=read(folder/"complete.json")
    for name in names:
        if name not in rec["files"] or digest(folder/name)!=rec["files"][name]:
            raise ValueError("Missing or changed source artifact: "+str(folder/name))
    return digest(folder/"complete.json")


def head96(seed,width):
    """Identical historical RNG prefix; only final trained head width changes."""
    import torch
    from torch import nn
    from .conditional import Cross
    torch.manual_seed(seed)
    for _ in range(2):
        unused=nn.Sequential(nn.Conv2d(384,96,3,stride=2,padding=1),nn.GroupNorm(8,96),nn.GELU(),
            nn.Conv2d(96,48,3,padding=1),nn.GroupNorm(8,48),nn.GELU(),
            nn.ConvTranspose2d(48,96,4,stride=2,padding=1),nn.GroupNorm(8,96),nn.GELU(),nn.Conv2d(96,384,1))
        del unused
    for inputs,outputs in ((768,384),(384,768),(768,384)):
        unused=Cross(inputs,outputs)
        del unused
    if width==96:
        h=Cross()
    else:
        class WidthHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.net=nn.Sequential(nn.Conv2d(384,width,1),nn.GELU(),nn.Conv2d(width,width,3,padding=1),nn.GELU(),nn.Conv2d(width,768,1))
            def forward(self,x):
                return self.net(x)
        h=WidthHead()
    return h.cuda()


def signature(a,tag):return fingerprint(dict(plan=read(a.output/"supplement_plan.json")["plan_id"],stage=tag))


def context(a):
    sp=read(a.protocol);old=read(a.existing/"plan.json");p=old["protocol"]
    paths=dict(old["paths"])
    if a.paths:
        override=read(a.paths)
        for k in ("normal_cache","test_cache"):
            paths[k]=override[k]
    splits=read(a.existing/"splits.json")
    return sp,old,p,paths,splits


def prepare(a):
    sp,old,p,paths,splits=context(a)
    if a.output.resolve()==a.existing.resolve() or a.output.resolve().is_relative_to(a.existing.resolve()):
        raise ValueError("Supplement must use a separate sibling output, outside original output")
    finished=read(a.existing/"suite_complete.json")
    if fingerprint({k:v for k,v in old.items() if k!="plan_id"})!=old["plan_id"]:
        raise ValueError("Original plan fingerprint changed")
    if finished["plan_id"]!=old["plan_id"] or digest(a.existing/"splits.json")!=old["splits_sha256"]:
        raise ValueError("Original completion/splits mismatch")
    # Extra supplement files are permitted; every original pinned source must remain identical.
    current=source_hashes()
    for name,sha in old["source_hashes"].items():
        if current.get(name)!=sha:raise ValueError("Original source changed: "+name+"; extract this package separately")
    if sp["hidden_widths"]!=[48,96,192] or sp["epochs"]!=p["epochs"] or sp["epochs"]!=50:
        raise ValueError("Unexpected capacity protocol")
    if sp["train_seeds"]!=[p["train_seed"]]+p["extra_train_seeds"] or sp["capacity_partitions"]!=p["repeat_partitions"]:
        raise ValueError("Capacity study must use original predefined repeat partitions and seeds")
    pool=FeaturePool(paths,open_arrays=False)
    for split in splits:validate_split(split,pool)
    if cache_hashes(paths)!=old["cache_sha256"]:raise ValueError("Feature cache SHA256 differs")
    env=environment()
    for key in ("torch","numpy","sklearn","cuda","cudnn","gpu"):
        if env[key]!=old["environment"][key]:raise ValueError("Original environment mismatch: "+key)
    required={}
    barrier=read(a.existing/"calibration_barrier.json")
    if barrier["plan_id"]!=old["plan_id"] or not barrier["all_normal_fits_frozen"]:
        raise ValueError("Invalid original calibration barrier")
    for name,sha in barrier["calibration_sha256"].items():
        if digest(a.existing/"calibrations"/(name+".json"))!=sha:raise ValueError("Original calibration changed")
    for name,sha in finished["tables"].items():
        if digest(a.existing/"tables"/name)!=sha:raise ValueError("Original summary table changed: "+name)
    if len(splits)!=30 or len(old["head_jobs"])!=96:raise ValueError("Expected completed 30-partition suite")
    for job in old["head_jobs"]:
        name=job["run_id"];part=job["partition"]
        required["fit/"+name]=receipt(a.existing/"fits"/name,["val.npy","val_keys.json"])
        required["score/"+name]=receipt(a.existing/"scores"/name,["dacore.npy","xvis.npy","test_records.json","identity.json"])
        if job["condition"]=="real" and part in sp["capacity_partitions"]:
            receipt(a.existing/"fits"/name,["last.pt","stats.npz"])
        required["bank/"+part]=receipt(a.existing/"fits"/(part+"__bank"),["val.npy","val_keys.json"])
    jobs=[dict(partition=part,train_seed=seed,width=width,id=f"{part}__w{width}__t{seed}")
          for part in sp["capacity_partitions"] for seed in sp["train_seeds"] for width in sp["hidden_widths"] if width!=96]
    if len(jobs)!=sp["new_fits"]:raise ValueError("Unexpected job count")
    plan=dict(protocol=sp,parent_plan=old["plan_id"],existing=str(a.existing.resolve()),paths=paths,
        source_hashes=current,source_receipts=required,jobs=jobs,environment=env,
        supplement_protocol_sha=digest(a.protocol),parent_plan_sha=digest(a.existing/"plan.json"))
    plan["plan_id"]=fingerprint(plan)
    dest=a.output/"supplement_plan.json"
    if dest.exists():
        if read(dest)!=plan:raise ValueError("Frozen supplement changed; choose a fresh output")
    else:
        if a.output.exists() and any(a.output.iterdir()):raise ValueError("Nonempty unprepared supplement output")
        dump(dest,plan);table(a.output/"job_plan.csv",jobs)
    print("Preflight: original artifacts/cache/environment verified; 18 new fits; no TEST scoring",flush=True)
    return plan


def frozen(a):
    plan=read(a.output/"supplement_plan.json")
    if source_hashes()!=plan["source_hashes"] or digest(a.protocol)!=plan["supplement_protocol_sha"]:
        raise ValueError("Supplement source or protocol changed")
    if digest(a.existing/"plan.json")!=plan["parent_plan_sha"]:raise ValueError("Parent plan changed")
    return plan


def gate(a):
    import torch
    from . import conditional as c
    plan=frozen(a);sp,old,p,paths,splits=context(a)
    folder=a.output/"gates";sig=signature(a,"gates")
    if verified(folder,sig):return
    folder.mkdir(parents=True)
    pool=FeaturePool(paths);split=next(s for s in splits if s["id"]==sp["capacity_partitions"][0]);keys=pool.split(split,head=True)
    tr=pool.view(keys["train"]);stats=c.load_stats(a.existing/"fits"/f"{split['id']}__real__t{sp['train_seeds'][0]}")
    checks=[]
    for width in sp["hidden_widths"]:
        traces=[]
        for repeat in range(2):
            c.configure(sp["train_seeds"][0],True);h=head96(sp["train_seeds"][0],width)
            if width==96:
                ref=c.initial_head(sp["train_seeds"][0]);assert all(torch.equal(v,ref.state_dict()[k]) for k,v in h.state_dict().items());del ref
            opt=torch.optim.AdamW(h.parameters(),lr=p["lr_start"],weight_decay=p["weight_decay"],foreach=False)
            trace=[]
            for step in range(2):
                x,t=c.inputs(c.batch(tr,list(range(p["batch_size"])),stats));opt.zero_grad(set_to_none=True)
                loss=c.discrepancy(h(x),t).mean();loss.backward()
                if not torch.isfinite(loss) or not all(v.grad is None or torch.isfinite(v.grad).all() for v in h.parameters()):raise ValueError("Nonfinite gate")
                import hashlib
                grad=hashlib.sha256(b''.join(v.grad.detach().cpu().numpy().tobytes() for v in h.parameters() if v.grad is not None)).hexdigest()
                opt.step();weights=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in h.parameters())).hexdigest()
                trace.append(dict(loss=float(loss.detach()),gradient=grad,weights=weights))
            traces.append(trace);del h,opt;torch.cuda.empty_cache()
        if traces[0]!=traces[1]:raise ValueError("Width replay differs: "+str(width))
        checks.append(dict(width=width,exact_two_step_repeat=True,trace=traces[0]))
    dump(folder/"replay.json",checks);complete(folder,sig)


def fit_job(a):
    import torch
    from . import conditional as c
    frozen(a);sp,old,p,paths,splits=context(a)
    job=next(j for j in read(a.output/"supplement_plan.json")["jobs"] if j["id"]==a.job)
    folder=a.output/"fits"/a.job;sig=signature(a,"fits/"+a.job)
    if verified(folder,sig):return
    folder.mkdir(parents=True)
    split=next(s for s in splits if s["id"]==job["partition"]);pool=FeaturePool(paths);validate_split(split,pool);keys=pool.split(split,head=True)
    original=c.initial_head;c.initial_head=lambda seed:head96(seed,job["width"])
    begin=time.perf_counter()
    try:
        v=c.fit(pool.view(keys["train"]),pool.view(keys["val"]),keys["train"],"real",job["train_seed"],p,folder)
        np.save(folder/"val.npy",finite(v,55));dump(folder/"val_keys.json",keys["val"])
        h=c.load(folder,job["train_seed"]);dump(folder/"cost.json",dict(width=job["width"],parameters=sum(v.numel() for v in h.parameters()),seconds=time.perf_counter()-begin));del h
        bank=a.existing/"fits"/(job["partition"]+"__bank");bk=read(bank/"val_keys.json");bv=np.load(bank/"val.npy",allow_pickle=False);bm=dict(zip(bk,bv))
        cal=calibrate([bm[k] for k in keys["val"]],v,p);dump(folder/"calibration.json",cal)
        complete(folder,sig)
    finally:c.initial_head=original


def freeze_all(a):
    plan=frozen(a);receipts={}
    for j in plan["jobs"]:
        f=a.output/"fits"/j["id"]
        if not verified(f,signature(a,"fits/"+j["id"])):raise ValueError("Missing fit "+j["id"])
        receipts[j["id"]]=digest(f/"complete.json")
    barrier=dict(plan_id=plan["plan_id"],fit_receipts=receipts,all_new_fits_calibrated_before_new_test=True,
                 original_test_previously_observed=True)
    dest=a.output/"calibration_barrier.json"
    if dest.exists() and read(dest)!=barrier:raise ValueError("Barrier changed")
    if not dest.exists():dump(dest,barrier)


def score_job(a):
    import torch
    from . import conditional as c
    plan=frozen(a);barrier=read(a.output/"calibration_barrier.json")
    if barrier["plan_id"]!=plan["plan_id"]:raise ValueError("Barrier mismatch")
    for name,sha in barrier["fit_receipts"].items():
        if digest(a.output/"fits"/name/"complete.json")!=sha:raise ValueError("Fit changed after freeze")
    sp,old,p,paths,splits=context(a);j=next(v for v in plan["jobs"] if v["id"]==a.job)
    folder=a.output/"scores"/a.job;sig=signature(a,"scores/"+a.job)
    if verified(folder,sig):return
    fit=a.output/"fits"/a.job
    if not verified(fit,signature(a,"fits/"+a.job)):raise ValueError("Fit corrupt")
    folder.mkdir(parents=True);c.configure(j["train_seed"],True)
    pool=FeaturePool(paths);split=next(s for s in splits if s["id"]==j["partition"]);keys=pool.split(split,head=True)
    original=c.initial_head;c.initial_head=lambda seed:head96(seed,j["width"])
    try:
        h=c.load(fit,j["train_seed"]);stats=c.load_stats(fit)
        actual,_=c.score(h,pool.view(keys["val"]),stats,batch_size=p["batch_size"])
        if keys["val"]!=read(fit/"val_keys.json"):raise ValueError("VAL order differs")
        delta=float(np.max(np.abs(actual-np.load(fit/"val.npy",allow_pickle=False))))
        dump(folder/"val_reproduction.json",dict(max_abs=delta,passed=delta<=p["val_reload_tolerance"]))
        if delta>p["val_reload_tolerance"]:raise ValueError("VAL reproduction failed before TEST")
        values,_=c.score(h,pool.view(keys["test"]),stats,batch_size=p["batch_size"])
        np.save(folder/"test.npy",finite(values,492));dump(folder/"test_keys.json",keys["test"]);complete(folder,sig)
    finally:c.initial_head=original


def parent_vectors(a,job):
    f=a.existing/"scores"/job["run_id"];records=read(f/"test_records.json");keys=[r["sample_key"] for r in records]
    d=finite(np.load(f/"dacore.npy",allow_pickle=False),492);x=finite(np.load(f/"xvis.npy",allow_pickle=False),492)
    b=a.existing/"fits"/(job["partition"]+"__bank");h=a.existing/"fits"/job["run_id"]
    dk=read(b/"val_keys.json");xk=read(h/"val_keys.json");dm=dict(zip(dk,np.load(b/"val.npy",allow_pickle=False)));xm=dict(zip(xk,np.load(h/"val.npy",allow_pickle=False)))
    if len(set(dk))!=55 or set(dk)!=set(xk):raise ValueError("Unpaired parent VAL")
    dv=finite([dm[k] for k in sorted(dm)],55);xv=finite([xm[k] for k in sorted(dm)],55)
    return records,keys,d,x,dv,xv


def report(a):
    plan=frozen(a);sp,old,p,paths,splits=context(a);result=[];classes=[]
    for key,sha in plan["source_receipts"].items():
        kind,name=key.split("/",1);folder=a.existing/("scores" if kind=="score" else "fits")/(name+"__bank" if kind=="bank" else name)
        if digest(folder/"complete.json")!=sha:raise ValueError("Original receipt changed during supplement")
    def add(block,info,records,v,threshold,**extra):
        y=np.asarray([r["source"]=="anomaly" for r in records],int);ident=dict(block=block,**info,**extra)
        result.append(dict(**ident,**metrics(y,v,threshold)))
        for cls in sorted({r["class_name"] for r in records if r["source"]=="anomaly"}):
            ix=np.asarray([r["source"]=="anomaly" and r["class_name"]==cls for r in records]);classes.append(dict(**ident,class_name=cls,n=int(ix.sum()),tp=int(np.sum((v>=threshold)&ix)),recall=float(np.mean(v[ix]>=threshold))))
    for j in old["head_jobs"]:
        records,keys,d,x,dv,xv=parent_vectors(a,j);cal=calibrate(dv,xv,p);vals=combine(d,x,cal);vv=combine(dv,xv,cal);info={k:j[k] for k in ["partition","condition","train_seed","cohort"]}
        if j["cohort"]=="main30":
            add("condition_control",info,records,vals["robust_mean"],cal["thresholds"]["robust_mean"],method="robust_mean",quantile=.95,width=96)
            if j["condition"]=="real":
                for q in sp["threshold_quantiles"]:
                    for method in ["dacore","xvis","robust_max","robust_mean"]:
                        th=float(np.quantile(vv[method],q,method="linear"));add("threshold",info,records,vals[method],th,method=method,quantile=q,width=96)
        if j["partition"] in sp["capacity_partitions"] and j["condition"]=="real":
            for width in sp["hidden_widths"]:
                if width==96:v=vals["robust_mean"];th=cal["thresholds"]["robust_mean"]
                else:
                    name=f"{j['partition']}__w{width}__t{j['train_seed']}";f=a.output/"scores"/name
                    if not verified(f,signature(a,"scores/"+name)):raise ValueError("Capacity scoring incomplete")
                    sk=read(f/"test_keys.json");sx=np.load(f/"test.npy",allow_pickle=False)
                    if len(set(sk))!=492 or set(sk)!=set(keys):raise ValueError("TEST alignment mismatch")
                    sm=dict(zip(sk,sx));newcal=read(a.output/"fits"/name/"calibration.json");v=combine(d,[sm[k] for k in keys],newcal)["robust_mean"];th=newcal["thresholds"]["robust_mean"]
                add("capacity",info,records,v,th,method="robust_mean",quantile=.95,width=width)
    tables=a.output/"tables";table(tables/"per_run.csv",result);table(tables/"per_class.csv",classes)
    grouped=collections.defaultdict(list)
    for r in result:grouped[(r["block"],r["condition"],r["method"],r["quantile"],r["width"])].append(r)
    summary=[]
    for key,rs in sorted(grouped.items()):
        for m in METRICS:
            v=np.asarray([r[m] for r in rs]);summary.append(dict(block=key[0],condition=key[1],method=key[2],quantile=key[3],width=key[4],metric=m,n_runs=len(rs),n_partitions=len({r["partition"] for r in rs}),mean=float(v.mean()),descriptive_run_sd=float(v.std(ddof=1))))
    table(tables/"summary.csv",summary)
    nested=[]
    for width in sp["hidden_widths"]:
        for part in sp["capacity_partitions"]:
            rs=[r for r in result if r["block"]=="capacity" and r["width"]==width and r["partition"]==part]
            if len(rs)!=3:raise ValueError("Nested seed count mismatch")
            for m in METRICS:
                v=np.asarray([r[m] for r in rs]);nested.append(dict(partition=part,width=width,metric=m,n_seeds=3,mean=float(v.mean()),within_partition_seed_sd=float(v.std(ddof=1))))
    table(tables/"capacity_within_partition.csv",nested)
    deltas=[]
    for r in result:
        if r["block"]!="capacity" or r["width"]==96:continue
        b=next(v for v in result if v["block"]=="capacity" and v["width"]==96 and v["partition"]==r["partition"] and v["train_seed"]==r["train_seed"])
        deltas.append(dict(partition=r["partition"],train_seed=r["train_seed"],width=r["width"],**{m:(r[m]-b[m])*100 for m in METRICS}))
    table(tables/"capacity_paired_delta_pp.csv",deltas)
    costs=[];curves=[]
    from .artifacts import rows
    for j in plan["jobs"]:
        f=a.output/"fits"/j["id"]
        costs.append({**j,**read(f/"cost.json")})
        curves.extend(dict(**j,**r) for r in rows(f/"learning_curve.csv"))
    table(tables/"capacity_costs.csv",costs)
    table(tables/"capacity_learning_curves.csv",curves)
    class_groups=collections.defaultdict(list)
    for r in classes:
        class_groups[(r["block"],r["condition"],r["method"],r["quantile"],r["width"],r["class_name"])].append(r)
    class_summary=[]
    for key,rs in sorted(class_groups.items()):
        v=np.asarray([r["recall"] for r in rs])
        class_summary.append(dict(block=key[0],condition=key[1],method=key[2],quantile=key[3],width=key[4],class_name=key[5],n_runs=len(rs),n_partitions=len({r["partition"] for r in rs}),recall_mean=float(v.mean()),descriptive_run_sd=float(v.std(ddof=1))))
    table(tables/"class_summary.csv",class_summary)
    # Check reproduction against published primary Mean scores; no silent metric drift.
    from .artifacts import rows
    previous=rows(a.existing/"tables"/"per_run_metrics.csv")
    for r in result:
        if r["block"]=="condition_control" and r["condition"]=="real":
            b=next(v for v in previous if v["partition"]==r["partition"] and v["cohort"]=="main30" and v["condition"]=="real" and v["method"]=="robust_mean")
            if any(abs(r[m]-float(b[m]))>1e-10 for m in METRICS):raise ValueError("Primary Mean metric reproduction mismatch")
    dump(a.output/"supplement_complete.json",dict(plan_id=plan["plan_id"],status="complete",primary_mean_reproduced=True,
         new_fits=18,reused_reference_fits=9,capacity_design="3 partitions x3 train seeds; not9 independent datasets",
         primary_configuration_unchanged=True,post_hoc=True,tables={f.name:digest(f) for f in tables.glob("*.csv")}))


def child(a,phase,job=None):
    cmd=[sys.executable,str(ROOT/"scripts/run_mean_supplement.py"),"--existing",str(a.existing),"--output",str(a.output),"--protocol",str(a.protocol),"--phase",phase,"--server-run"]
    if a.paths:cmd += ["--paths",str(a.paths)]
    if job:cmd += ["--job",job]
    logs=a.output/"logs";logs.mkdir(exist_ok=True);dest=logs/(phase+"_"+(job or "all")+"_"+str(time.time_ns())+".log")
    with dest.open("w",encoding="utf-8") as log:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
        for s in proc.stdout:print(s,end="",flush=True);log.write(s);log.flush()
        if proc.wait():raise RuntimeError("Stage failed; preserve output, no automatic retry: "+str(dest))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--existing",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--paths",type=Path);ap.add_argument("--protocol",type=Path,default=ROOT/"configs/mean_supplement.json")
    ap.add_argument("--phase",choices=["preflight","run","gate","fit","score","report"],default="run");ap.add_argument("--job");ap.add_argument("--server-run",action="store_true")
    a=ap.parse_args()
    if not a.server_run:ap.error("Research server only; laptop static checks only")
    a.existing=a.existing.resolve();a.output=a.output.resolve();a.protocol=a.protocol.resolve()
    if a.phase=="preflight":prepare(a);return
    if a.phase=="gate":gate(a);return
    if a.phase=="fit":fit_job(a);return
    if a.phase=="score":score_job(a);return
    if a.phase=="report":report(a);return
    plan=prepare(a);child(a,"gate")
    for j in plan["jobs"]:child(a,"fit",j["id"])
    freeze_all(a)
    for j in plan["jobs"]:child(a,"score",j["id"])
    report(a);print("MEAN SUPPLEMENT COMPLETE. Read tables; no primary parameter changed.",flush=True)
