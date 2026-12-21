"""Normal-only calibration separated from TEST metrics and descriptive summaries."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve,precision_recall_curve
from .artifacts import dump,read,table,rows

METRICS=("auroc","ap","fpr95","fixed_fpr","fixed_recall","fixed_precision","fixed_f1")


def finite(x, n=None):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=1 or (n is not None and len(x)!=n) or not np.isfinite(x).all():
        raise ValueError("Expected finite score vector with correct length")
    return x


def robust(x):
    x=finite(x,55)
    center=float(np.median(x))
    q25,q75=np.quantile(x,[.25,.75])
    scale=max(1.4826*float(np.median(np.abs(x-center))),float(q75-q25)/1.349)
    fallback="none"
    if scale<=1e-12:
        scale=float(x.std(ddof=0))
        fallback="population_std"
    if scale<=1e-12:
        scale=1.
        fallback="constant_scale_one"
    return dict(center=center,scale=scale,fallback=fallback)


def combine(d,x,cal):
    d,x=finite(d),finite(x)
    if d.shape!=x.shape:
        raise ValueError("Unpaired branch scores")
    zd=(d-cal["d"]["center"])/cal["d"]["scale"]
    zx=(x-cal["x"]["center"])/cal["x"]["scale"]
    ed=np.searchsorted(cal["d_sorted"],d,side="right")/55
    ex=np.searchsorted(cal["x_sorted"],x,side="right")/55
    return dict(dacore=d,xvis=x,raw_max=np.maximum(d,x),robust_mean=(zd+zx)/2,
                robust_max=np.maximum(zd,zx),ecdf_max=np.maximum(ed,ex))


def calibrate(d,x,protocol):
    d,x=finite(d,55),finite(x,55)
    cal=dict(d=robust(d),x=robust(x),d_sorted=sorted(d.tolist()),x_sorted=sorted(x.tolist()),
             normal_val_count=55,test_scored=False,alarm_rule=">=",quantile_method="linear")
    values=combine(d,x,cal)
    cal["thresholds"]={m:float(np.quantile(v,protocol["threshold_quantile"],method="linear")) for m,v in values.items()}
    cal["normal_val_fpr"]={m:float(np.mean(v>=cal["thresholds"][m])) for m,v in values.items()}
    cal["ecdf_warning"]="55 reference normals; right-continuous ties and endpoint saturation can reduce discrimination"
    return cal


def metrics(y,score,threshold):
    y=np.asarray(y,dtype=int)
    score=finite(score,len(y))
    pred=score>=threshold
    tp=int(np.sum(pred&(y==1)));fp=int(np.sum(pred&(y==0)))
    fn=int(np.sum(~pred&(y==1)));tn=int(np.sum(~pred&(y==0)))
    fpr,tpr,_=roc_curve(y,score,drop_intermediate=False)
    return dict(auroc=float(roc_auc_score(y,score)),ap=float(average_precision_score(y,score)),
        fpr95=float(fpr[np.flatnonzero(tpr>=.95)[0]]),fixed_fpr=fp/(fp+tn),fixed_recall=tp/(tp+fn),
        fixed_precision=tp/(tp+fp) if tp+fp else 0.,fixed_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        tp=tp,fp=fp,fn=fn,tn=tn,threshold=float(threshold))


def summarize(output,protocol):
    """Saved outcomes only. Main30 and nested seed repeats are never pooled."""
    output=Path(output)
    per_run=[];per_class=[];sample_scores=[];roc_rows=[];pr_rows=[];timings=[];curves=[]
    for path in sorted((output/"scores").glob("*/complete.json")):
        folder=path.parent
        info=read(folder/"identity.json")
        d=np.load(folder/"dacore.npy",allow_pickle=False)
        x=np.load(folder/"xvis.npy",allow_pickle=False)
        records=read(folder/"test_records.json")
        cal=read(output/"calibrations"/(info["run_id"]+".json"))
        y=np.asarray([r["source"]=="anomaly" for r in records],dtype=int)
        values=combine(d,x,cal)
        # Condition controls need only the standalone predictor and main robust-max fusion.
        methods=protocol["methods"] if info["condition"]=="real" else ["xvis","robust_max"]
        for method in methods:
            v=values[method]
            threshold=cal["thresholds"][method]
            ident={**info,"method":method}
            per_run.append({**ident,**metrics(y,v,threshold)})
            for cls in sorted({r["class_name"] for r in records if r["source"]=="anomaly"}):
                ix=np.asarray([r["class_name"]==cls and r["source"]=="anomaly" for r in records])
                per_class.append({**ident,"class_name":cls,"n":int(ix.sum()),"tp":int(np.sum((v>=threshold)&ix)),
                                  "recall":float(np.mean(v[ix]>=threshold))})
            for r,s in zip(records,v):
                sample_scores.append({**ident,"sample_key":r["sample_key"],"class_name":r["class_name"],
                                      "label":int(r["source"]=="anomaly"),"score":float(s),
                                      "threshold":threshold,"alarm":int(s>=threshold)})
            fpr,tpr,thr=roc_curve(y,v,drop_intermediate=False)
            roc_rows.extend({**ident,"fpr":float(a),"tpr":float(b),"threshold":float(c) if np.isfinite(c) else "inf"}
                            for a,b,c in zip(fpr,tpr,thr))
            precision,recall,thr=precision_recall_curve(y,v)
            pr_rows.extend({**ident,"precision":float(a),"recall":float(b)} for a,b in zip(precision,recall))
    if not per_run:
        raise ValueError("No completed scores; cannot summarize")
    for path in (output/"fits").glob("*/timing.json"):
        timings.append({"stage":path.parent.name,**read(path)})
    for path in (output/"branch_scores").glob("*/timing.json"):
        timings.append({"stage":path.parent.name,**read(path)})
    for path in (output/"fits").glob("*/learning_curve.csv"):
        curves.extend({"run_id":path.parent.name,**r} for r in rows(path))
    tables=output/"tables"
    table(tables/"per_run_metrics.csv",per_run)
    table(tables/"per_class_recall.csv",per_class)
    table(tables/"sample_scores.csv",sample_scores)
    table(tables/"roc_points.csv",roc_rows)
    table(tables/"pr_points.csv",pr_rows)
    table(tables/"stage_timings.csv",timings)
    table(tables/"learning_curves.csv",curves)
    convergence=[]
    for run_id in sorted({r["run_id"] for r in curves}):
        rs=sorted([r for r in curves if r["run_id"]==run_id],key=lambda r:int(r["epoch"]))
        if [int(r["epoch"]) for r in rs]!=list(range(1,51)):
            raise ValueError("Incomplete50-epoch learning curve: "+run_id)
        for metric in ("train_cosine","normal_val_cosine"):
            v=np.asarray([float(r[metric]) for r in rs])
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite learning curve")
            convergence.append(dict(run_id=run_id,measure=metric,epoch1=float(v[0]),epoch50=float(v[-1]),
                best_monitor_epoch=int(v.argmin()+1),best_monitor_value=float(v.min()),
                final10_mean=float(v[-10:].mean()),final10_sd=float(v[-10:].std(ddof=1)),
                final10_slope_per_epoch=float(np.polyfit(np.arange(10),v[-10:],1)[0]),
                final10_minus_previous10=float(v[-10:].mean()-v[-20:-10].mean()),
                checkpoint_used="epoch50",interpretation="descriptive normal-only curve; no automatic convergence claim"))
    table(tables/"convergence_diagnostics.csv",convergence)
    costs=[]
    for path in (output/"fits").glob("*/model_cost.json"):
        costs.append(dict(run_id=path.parent.name,**read(path)))
    table(tables/"head_costs.csv",costs)
    bank_storage=[]
    for path in (output/"fits").glob("*__bank"):
        bank_storage.append(dict(partition=path.name.removesuffix("__bank"),
            vis_bank_bytes=(path/"vis_bank.pt").stat().st_size,xray_l_bank_bytes=(path/"xray_l_bank.pt").stat().st_size,
            ocsvm_bytes=(path/"fuser.joblib").stat().st_size,scope="one shared bank pair, counted once per partition"))
    table(tables/"bank_storage.csv",bank_storage)
    main=[r for r in per_run if r["cohort"]=="main30"]
    grouped=defaultdict(list)
    for r in main:
        grouped[(r["condition"],r["method"])].append(r)
    aggregates=[]
    for (condition,method),rs in sorted(grouped.items()):
        if len(rs)!=30:
            raise ValueError(f"Incomplete main cohort: {condition}/{method} n={len(rs)}")
        for metric in METRICS:
            v=np.asarray([r[metric] for r in rs])
            aggregates.append(dict(condition=condition,method=method,metric=metric,n_partitions=len(rs),
                                   mean=float(v.mean()),partition_sd=float(v.std(ddof=1)),
                                   minimum=float(v.min()),maximum=float(v.max())))
    table(tables/"main30_summary.csv",aggregates)
    reference={r["partition"]:r for r in main if r["condition"]=="real" and r["method"]=="dacore"}
    deltas=[];win_summary=[]
    for r in main:
        if r["condition"]=="real" and r["method"]=="dacore":
            continue
        ref=reference[r["partition"]]
        deltas.append({k:r[k] for k in ("partition","family","condition","train_seed","method")} |
                      {m:r[m]-ref[m] for m in METRICS})
    table(tables/"paired_deltas_vs_dacore.csv",deltas)
    for key,rs in sorted(grouped.items()):
        if key==("real","dacore"):
            continue
        for m in METRICS:
            ds=np.asarray([r[m]-reference[r["partition"]][m] for r in rs])
            oriented=-ds if m in ("fpr95","fixed_fpr") else ds
            win_summary.append(dict(condition=key[0],method=key[1],metric=m,mean_delta_pp=float(ds.mean()*100),
                                    wins=int(np.sum(oriented>1e-12)),ties=int(np.sum(np.abs(oriented)<=1e-12)),
                                    losses=int(np.sum(oriented < -1e-12))))
    table(tables/"paired_win_tie_loss.csv",win_summary)
    class_summary=[]
    for condition,method,cls in sorted({(r["condition"],r["method"],r["class_name"]) for r in per_class if r["cohort"]=="main30"}):
        rs=[r for r in per_class if r["cohort"]=="main30" and (r["condition"],r["method"],r["class_name"])==(condition,method,cls)]
        v=np.asarray([r["recall"] for r in rs])
        class_summary.append(dict(condition=condition,method=method,class_name=cls,n_partitions=len(rs),
                                  recall_mean=float(v.mean()),recall_partition_sd=float(v.std(ddof=1))))
    table(tables/"class30_summary.csv",class_summary)
    repeats=[]
    for partition in protocol["repeat_partitions"]:
        for method in protocol["methods"]:
            rs=[r for r in per_run if r["partition"]==partition and r["condition"]=="real" and r["method"]==method]
            if len(rs)!=3:
                raise ValueError("Seed repeat cohort incomplete")
            for m in METRICS:
                v=np.asarray([r[m] for r in rs])
                repeats.append(dict(partition=partition,method=method,metric=m,n_train_seeds=3,
                                    mean=float(v.mean()),within_partition_seed_sd=float(v.std(ddof=1))))
    table(tables/"training_seed_repeats.csv",repeats)
    display=["| Condition | Method | AUROC | AP | FPR95 | Fixed FPR | Recall | F1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    lookup={(r["condition"],r["method"],r["metric"]):r for r in aggregates}
    for condition,method in sorted(grouped):
        entries=[]
        for m in ("auroc","ap","fpr95","fixed_fpr","fixed_recall","fixed_f1"):
            r=lookup[(condition,method,m)]
            entries.append(f"{100*r['mean']:.2f} ± {100*r['partition_sd']:.2f}")
        display.append("| "+" | ".join([condition,method,*entries])+" |")
    (tables/"paper_table.md").write_text("30 paired partitions; percentages, sample SD across overlapping partitions.\n\n"+"\n".join(display)+
        "\n\nDescriptive uncertainty only: shared entities prevent treating these as30 independent datasets.\n",encoding="utf-8")
    dump(tables/"interpretation.json",dict(normal_only_thresholds=True,primary_contrast="real/robust_max vs real/dacore",
        generalization="same dataset, repeated normal-data partitions; no external-domain evidence",
        hypothesis_testing="no uncorrected independent-split t-test",seed_repeats="separate table, do not pool as36 independent partitions"))
    dump(tables/"table_schema.json",dict(metric_units="AUROC/AP/FPR/recall/precision/F1 use fractions0-1; delta_pp uses percentage points",
        sd_convention="sample SD, ddof=1",cohorts="main30 hasone optimization seed; repeat analysis uses three fixed partitions xthree seeds",
        timing="seconds; synchronized CUDA stage wall time includesnormalVAL replay, excludes teacher extraction",
        entity_pairing="samepartition and sample_key; A/B/L never split as independent samples",
        raw_precision="full CSV numeric precision; display rounded only",threshold_rule="normalVAL55 linearq95; alarm>=",
        missing_data="required empty or incomplete outputs raise, never filledwithzeros"))
