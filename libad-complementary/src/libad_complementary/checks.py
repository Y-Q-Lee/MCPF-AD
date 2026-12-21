"""Server-only numerical checks, before any full training or TEST scoring."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from .artifacts import read,dump,digest,fingerprint,complete,verified


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def replay_worker(protocol,paths,split,out):
    import torch
    from .data import FeaturePool
    from .conditional import configure,initial_head,fit_stats,batch,inputs,discrepancy
    configure(protocol["train_seed"],True)
    pool=FeaturePool(paths)
    keys=pool.split(split,head=True)
    tr=pool.view(keys["train"])
    stats=fit_stats(tr,protocol["normalization_seed"])
    head=initial_head(protocol["train_seed"])
    optimizer=torch.optim.AdamW(head.parameters(),lr=protocol["lr_start"],weight_decay=protocol["weight_decay"],foreach=False)
    order=np.random.default_rng(protocol["train_seed"]+1).permutation(197)
    records=[]
    for step in range(24):
        ids=order[step*8:(step+1)*8].tolist()
        x,target=inputs(batch(tr,ids,stats))
        pred=head(x)
        loss=discrepancy(pred,target).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients={name:tensor_digest(p.grad) for name,p in head.named_parameters() if p.grad is not None}
        optimizer.step()
        records.append(dict(step=step,input=tensor_digest(x),target=tensor_digest(target),loss=float(loss.detach()),
                            output=tensor_digest(pred),gradient_sha256=fingerprint(gradients),
                            weight_sha256=fingerprint({n:tensor_digest(p) for n,p in head.named_parameters()})))
    dump(out,dict(steps=records,strict_determinism=True,training_entities_only=True))


def replay(protocol,paths,out,plan,splits):
    folder=Path(out)/"checks"
    signature=fingerprint(dict(plan_id=plan["plan_id"],check="strict24_repeat_v1"))
    if verified(folder,signature):
        print("Strict24-step replay previously passed and verified",flush=True)
        return
    folder.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for name in ("repeat_a","repeat_b"):
        cmd=[sys.executable,"-m","libad_complementary.checks","--output",str(out),"--repeat",name]
        subprocess.run(cmd,check=True,env=env)
    first=read(folder/"repeat_a.json")
    second=read(folder/"repeat_b.json")
    matched=first==second
    dump(folder/"strict_replay_gate.json",dict(passed=matched,n_steps=24,comparison="exact saved losses and all input/output/gradient/weight hashes",
        scope="same machine/software/backend; conditional head, normalTRAIN only; not a cross-platform promise"))
    if not matched:
        raise ValueError("Strict repeat differs; all fits stopped. Preserve checks; no tolerance relaxation or automatic retry")
    complete(folder,signature)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--repeat",choices=("repeat_a","repeat_b"),required=True)
    a=p.parse_args()
    plan=read(a.output/"plan.json")
    split=next(s for s in read(a.output/"splits.json") if s["id"]=="h7345")
    replay_worker(plan["protocol"],plan["paths"],split,a.output/"checks"/(a.repeat+".json"))
