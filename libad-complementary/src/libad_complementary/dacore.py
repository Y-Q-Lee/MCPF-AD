"""Two raw-feature memory banks and the unchanged normalTRAIN linear OCSVM."""
import gc
import importlib.util
from pathlib import Path
import joblib
import numpy as np
import torch
from .artifacts import ROOT
from .conditional import configure


def upstream(name):
    spec = importlib.util.spec_from_file_location("libad_upstream_"+name,ROOT/"vendor"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bank_config():
    return dict(f_coreset=.05,coreset_eps=.9,random_state=0,norm_mode="scalar",dist_method="l2",
        coreset_device="cuda",coreset_dtype="fp32",distance_device="cuda",distance_chunk_size=256,
        topk_ratio=.01,image_score_method="max",n_reweight=3,target_size=(640,512),blur=False,
        density_enable=False,density_k=16,density_alpha=.25,density_tau=-1.,density_eps=1e-6,
        density_chunk_size=128,density_tau_sample_size=4096,coreset_selection_method="density_fps",
        coreset_density_weight=.7,coreset_density_mode="mul")


def raw(arr, ids, modality, device="cuda"):
    x = np.asarray(arr[modality][ids],dtype=np.float32).copy()
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite bank input")
    return torch.from_numpy(x).to(device)


@torch.inference_mode()
def bank_score(bank, arr, modality):
    scores = []
    for start in range(0,len(arr["vis_a"]),2):
        ids = list(range(start,min(start+2,len(arr["vis_a"])) ))
        if modality=="vis":
            a = bank.score_tokens_batch(raw(arr,ids,"vis_a"),(40,32))
            b = bank.score_tokens_batch(raw(arr,ids,"vis_b"),(40,32))
            v = bank.image_score_from_map(torch.maximum(a["score_map"],b["score_map"]))
        else:
            v = bank.score_tokens_batch(raw(arr,ids,"xray_l"),(40,32))["image_score"]
        scores.extend(v.detach().cpu().float().tolist())
        if start%50==0:
            print(f"DA {modality}: {start+len(ids)}/{len(arr['vis_a'])}",flush=True)
    return np.asarray(scores,dtype=np.float32)


def fit(tr, va, protocol, out):
    out = Path(out)
    configure(protocol["bank_seed"],protocol["strict_determinism"])
    Bank = upstream("memory_bank").PatchMemoryBank
    Fusion = upstream("decision_fusion").DecisionFusionCalibrator
    evidence = {s:[] for s in ("train","val")}
    for modality in ("vis","xray_l"):
        bank = Bank(**bank_config())
        for start in range(0,len(tr["vis_a"]),2):
            ids = list(range(start,min(start+2,len(tr["vis_a"]))))
            tokens = torch.cat([raw(tr,ids,m,"cpu") for m in ("vis_a","vis_b")],0) if modality=="vis" else raw(tr,ids,modality,"cpu")
            bank.add_tokens(tokens)
        bank.fit()
        bank.save(out/(modality+"_bank.pt"))
        bank.patch_lib=[]
        bank.full_patch_lib=None
        bank.coreset_projection=None
        bank.coreset_min_distances=None
        gc.collect()
        torch.cuda.empty_cache()
        for s,arr in (("train",tr),("val",va)):
            values = bank_score(bank,arr,modality)
            np.save(out/(s+"_"+modality+".npy"),values)
            evidence[s].append(values)
        del bank
        gc.collect()
        torch.cuda.empty_cache()
    columns = {s:np.column_stack(x) for s,x in evidence.items()}
    fuser = Fusion(nu=.5,max_iter=1000,random_state=0,invert_score=False,fit_pixel=False)
    fuser.add_image_scores(columns["train"])
    fuser.fit()
    joblib.dump(fuser.image_fuser,out/"fuser.joblib")
    return fuser.image_fuser.score_samples(columns["val"]).astype(np.float32).astype(np.float64)


def score(arr, folder):
    folder = Path(folder)
    Bank = upstream("memory_bank").PatchMemoryBank
    values=[]
    for modality in ("vis","xray_l"):
        bank=Bank(**bank_config())
        bank.load(folder/(modality+"_bank.pt"))
        values.append(bank_score(bank,arr,modality))
        del bank
        gc.collect()
        torch.cuda.empty_cache()
    # Retain historical score_samples orientation, including the FP32 cast.
    return joblib.load(folder/"fuser.joblib").score_samples(np.column_stack(values)).astype(np.float32).astype(np.float64)
