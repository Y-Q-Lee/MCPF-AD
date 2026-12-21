"""Frozen-teacher global X-to-VIS prediction; controls alter only conditioning."""
import math
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .artifacts import table, dump


def configure(seed, strict=True):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA research server required; no CPU fallback")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(strict)


class Cross(nn.Module):
    def __init__(self, inputs=384, outputs=768):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(inputs, 96, 1), nn.GELU(),
                                 nn.Conv2d(96, 96, 3, padding=1), nn.GELU(), nn.Conv2d(96, outputs, 1))

    def forward(self, x):
        return self.net(x)


def initial_head(seed):
    # Preserve the exact RNG consumption of historical Students(): only the final head is trained.
    torch.manual_seed(seed)
    for _ in range(2):
        unused = nn.Sequential(nn.Conv2d(384,96,3,stride=2,padding=1),nn.GroupNorm(8,96),nn.GELU(),
            nn.Conv2d(96,48,3,padding=1),nn.GroupNorm(8,48),nn.GELU(),
            nn.ConvTranspose2d(48,96,4,stride=2,padding=1),nn.GroupNorm(8,96),nn.GELU(),nn.Conv2d(96,384,1))
        del unused
    for inputs, outputs in ((768,384),(384,768),(768,384)):
        unused = Cross(inputs, outputs)
        del unused
    return Cross().cuda()


def fit_stats(arr, seed):
    rng, stats = np.random.default_rng(seed), {}
    for group, mods in (("vis", ("vis_a", "vis_b")), ("x", ("xray_l",))):
        samples = [np.asarray(arr[m][i, rng.choice(1280,64,replace=False)], dtype=np.float32)
                   for m in mods for i in range(len(arr[m]))]
        x = np.concatenate(samples)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite normalTRAIN features")
        stats[group+"_mean"] = x.mean(0,dtype=np.float64).astype("float32")
        stats[group+"_std"] = np.maximum(x.std(0,dtype=np.float64),1e-3).astype("float32")
    return stats


def batch(arr, ids, stats):
    z = {}
    for m in ("vis_a", "vis_b", "xray_l"):
        x = np.asarray(arr[m][ids],dtype=np.float32).copy()
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite input features")
        g = "vis" if m.startswith("vis") else "x"
        x = (x-stats[g+"_mean"])/stats[g+"_std"]
        z[m] = torch.from_numpy(x.transpose(0,2,1).reshape(len(ids),384,40,32).copy()).cuda()
    return z


def inputs(z):
    x = F.avg_pool2d(z["xray_l"],4)
    return x.mean((2,3),keepdim=True).expand_as(x), torch.cat([F.avg_pool2d(z[m],4) for m in ("vis_a","vis_b")],1)


def discrepancy(pred, target):
    return torch.stack([1-F.cosine_similarity(pred[:,s:s+384], target[:,s:s+384],dim=1,eps=1e-6)
                        for s in (0,384)],1)


def load_stats(folder):
    with np.load(Path(folder)/"stats.npz",allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


@torch.no_grad()
def mean_condition(arr, stats):
    total = torch.zeros(1,384,1,1,device="cuda")
    for i in range(0,len(arr["vis_a"]),8):
        ids = list(range(i,min(i+8,len(arr["vis_a"]))))
        x,_ = inputs(batch(arr,ids,stats))
        total += x[:,:,:1,:1].sum(0,keepdim=True)
    return total/len(arr["vis_a"])


@torch.inference_mode()
def score(head, arr, stats, constant=None, batch_size=8):
    head.eval()
    values, loss_total = [], 0.
    for i in range(0,len(arr["vis_a"]),batch_size):
        ids = list(range(i,min(i+batch_size,len(arr["vis_a"]))))
        x,target = inputs(batch(arr,ids,stats))
        if constant is not None:
            x = constant.expand_as(x)
        error = discrepancy(head(x),target)
        loss_total += float(error.mean())*len(ids)
        k = math.ceil(.01*error.shape[-2]*error.shape[-1])
        values.extend(error.flatten(2).topk(k,dim=-1).values.mean(-1).max(1).values.cpu().double().tolist())
    return np.asarray(values,dtype=np.float64),loss_total/len(arr["vis_a"])


def fit(tr, va, train_keys, condition, seed, protocol, out):
    out = Path(out)
    configure(seed,protocol["strict_determinism"])
    stats = fit_stats(tr,protocol["normalization_seed"])
    np.savez(out/"stats.npz",**stats)
    head = initial_head(seed)
    torch.save(head.state_dict(),out/"initial.pt")
    optimizer = torch.optim.AdamW(head.parameters(),lr=protocol["lr_start"],weight_decay=protocol["weight_decay"],foreach=False)
    n = len(train_keys)
    shuffled = np.arange(n)
    if condition == "shuffled_train":
        # Random cycle: fixed, bijective, no self-pair; not class-conditioned.
        order = np.random.default_rng(protocol["shuffle_seed"]).permutation(n)
        shuffled[order] = np.roll(order,-1)
    table(out/"train_pairs.csv",[dict(target_key=k,x_key=train_keys[int(shuffled[i])],condition=condition)
                                for i,k in enumerate(train_keys)])
    constant = mean_condition(tr,stats) if condition == "mean_train" else None
    if constant is not None:
        np.save(out/"mean_x.npy",constant.cpu().numpy())
    history = []
    epochs, bs = protocol["epochs"],protocol["batch_size"]
    for epoch in range(1,epochs+1):
        head.train()
        lr = protocol["lr_end"]+(protocol["lr_start"]-protocol["lr_end"])*(1+math.cos(math.pi*(epoch-1)/(epochs-1)))/2
        for group in optimizer.param_groups:
            group["lr"] = lr
        order = np.random.default_rng(seed+epoch).permutation(n)
        total = 0.
        for start in range(0,n,bs):
            ids = order[start:start+bs].tolist()
            x,target = inputs(batch(tr,ids,stats))
            if condition == "shuffled_train":
                x,_ = inputs(batch(tr,shuffled[ids].tolist(),stats))
            elif constant is not None:
                x = constant.expand_as(x)
            loss = discrepancy(head(x),target).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(ids)
        _,val_loss = score(head,va,stats,constant,bs)
        history.append(dict(epoch=epoch,lr=lr,train_cosine=total/n,normal_val_cosine=val_loss,
                            checkpoint_selection="last_epoch_only"))
        table(out/"learning_curve.csv",history)
        print(f"{condition} seed{seed} epoch{epoch}/{epochs} train={total/n:.7f} val={val_loss:.7f}",flush=True)
    torch.save(dict(model=head.state_dict(),epoch=epochs,train_seed=seed,condition=condition),out/"last.pt")
    expected,_ = score(head,va,stats,constant,bs)
    del head,optimizer
    loaded = load(out,seed)
    actual,_ = score(loaded,va,stats,constant,bs)
    delta = float(np.max(np.abs(expected-actual)))
    dump(out/"val_reload.json",dict(max_abs=delta,tolerance=protocol["val_reload_tolerance"],passed=delta<=protocol["val_reload_tolerance"]))
    if delta > protocol["val_reload_tolerance"]:
        raise ValueError("Frozen conditional VAL reload failed")
    return expected


def load(folder, seed):
    head = initial_head(seed)
    head.load_state_dict(torch.load(Path(folder)/"last.pt",map_location="cpu",weights_only=True)["model"])
    return head


def constant_from(folder):
    path = Path(folder)/"mean_x.npy"
    return torch.from_numpy(np.load(path,allow_pickle=False)).cuda() if path.exists() else None
