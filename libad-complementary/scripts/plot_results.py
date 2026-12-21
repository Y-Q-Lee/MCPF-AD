"""Server-only plots from completed saved tables, never fit/select a method."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--server-run",action="store_true",required=True)
    a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tables=a.output/"tables"
    dest=a.output/"figures"
    dest.mkdir(exist_ok=True)
    rs=read(tables/"per_run_metrics.csv")
    main=[r for r in rs if r["cohort"]=="main30" and r["condition"]=="real"]
    labels=["auroc","ap","fpr95","fixed_fpr","fixed_recall","fixed_f1"]
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for ax,metric in zip(axes.flat,labels):
        by={m:{r["partition"]:100*float(r[metric]) for r in main if r["method"]==m}
            for m in ("dacore","robust_max")}
        for k in sorted(by["dacore"]):
            ax.plot([0,1],[by["dacore"][k],by["robust_max"][k]],alpha=.3,color="#426D9B",linewidth=.8)
        ax.scatter([0]*30,list(by["dacore"].values()),s=12,color="#777777")
        ax.scatter([1]*30,list(by["robust_max"].values()),s=12,color="#C06745")
        ax.set_xticks([0,1],["DA-Core","Robust max"])
        ax.set_title(metric)
        ax.set_ylabel("Percent")
        ax.grid(axis="y",alpha=.15)
    fig.suptitle("30 paired overlapping partitions; each line is one partition")
    fig.savefig(dest/"paired30.png",dpi=220)
    fig.savefig(dest/"paired30.pdf")
    plt.close(fig)
    curves=read(tables/"learning_curves.csv")
    grouped=defaultdict(list)
    for r in curves:grouped[r["run_id"]].append(r)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,condition in zip(axes,("real","shuffled_train","mean_train")):
        for run_id,items in grouped.items():
            if f"__{condition}__t7345" not in run_id:continue
            items.sort(key=lambda r:int(r["epoch"]))
            ax.plot([int(r["epoch"]) for r in items],[float(r["normal_val_cosine"]) for r in items],alpha=.25)
        ax.set_title(condition)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Normal VAL cosine loss")
    fig.savefig(dest/"normal_val_curves.png",dpi=220)
    fig.savefig(dest/"normal_val_curves.pdf")
    plt.close(fig)
    print("Saved figures from existing tables:",dest)


if __name__=="__main__":main()
