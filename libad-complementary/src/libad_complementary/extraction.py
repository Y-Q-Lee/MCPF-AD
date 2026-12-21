"""Offline raw-TIFF -> frozen raw feature cache; no anomaly fitting or scoring."""
import argparse
import importlib.util
import os
from pathlib import Path
import time
import numpy as np
from .artifacts import ROOT,read,rows,dump,table,digest,fingerprint,complete,verified,environment

MODS=("vis_a","vis_b","xray_l")
SUFFIXES=("A","B","L")


def metadata():
    records=rows(ROOT/"splits/historical/LIBAD_normal70base_val15normal_seed7345.csv")
    if len(records)!=744 or len({r["sample_key"] for r in records})!=744:
        raise ValueError("Bundled entity manifest must contain744 unique entities")
    anchor=read(ROOT/"splits/anchor_head_order.json")
    by_key={r["sample_key"]:r for r in records}
    for r in records:
        r["label_idx"]=int(r["label_idx"])
        r["source_idx"]=int(r["source_idx"])
    ordered={s:[by_key[k] for k in anchor[s]] for s in ("train","val")}
    ordered["test"]=[r for r in records if r["split"]=="test"]
    if [len(ordered[s]) for s in ("train","val","test")]!=[197,55,492]:
        raise ValueError("Anchor cache counts differ")
    return ordered


def image_path(root,r,suffix):
    path=root/r["class_name"]/r["source"]/(r["sample_name"]+suffix+".tiff")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def local_teacher(weights):
    import torch
    from transformers import AutoImageProcessor,AutoModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA server required; no precision fallback")
    for name in ("config.json","preprocessor_config.json","model.safetensors"):
        if not (weights/name).is_file():
            raise FileNotFoundError(f"Manually download complete local DINOv3 ViT-S/16 files; missing {weights/name}")
    cfg=read(weights/"config.json")
    if cfg.get("model_type")!="dinov3_vit" or cfg.get("hidden_size")!=384 or cfg.get("patch_size")!=16 or cfg.get("num_register_tokens")!=4:
        raise ValueError("Exact DINOv3 ViT-S/16 with384 channels,16patch,4registers required")
    spec=importlib.util.spec_from_file_location("libad_frozen_teacher",ROOT/"vendor/feature_extractor.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Explicit local AutoModel path, no AutoBackbone loader ambiguity or remote-code execution.
    teacher=module.DINOv3ViTBackbone(variant="small",precision="bf16",normalize="processor",l2_normalize=False,
        freeze=True,local_files_only=True,drop_cls_token=True,drop_register_tokens=True,
        dino_version="v3",use_registers=False,weights_dir=str(weights))
    teacher.eval()
    if any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Teacher must remain frozen")
    return teacher


def extract(config):
    import torch
    import tifffile
    from torchvision.transforms import v2
    root=Path(config["dataset_root"])
    weights=Path(config["weights_dir"])
    output=Path(config["cache_root"])
    batch_size=int(config.get("batch_size",2))
    if batch_size!=2:
        raise ValueError("This release fixes extraction batch2; change protocol explicitly for another execution path")
    ordered=metadata()
    image_hashes=[]
    print("RAW INPUT AUDIT:all744 entities, VIS A/B and X-rayL only; high-resolutionX never read",flush=True)
    for part,rs in ordered.items():
        for i,r in enumerate(rs):
            for suffix in SUFFIXES:
                p=image_path(root,r,suffix)
                image_hashes.append(dict(sample_key=r["sample_key"],suffix=suffix,sha256=digest(p)))
            if i%100==0:
                print(f"HASH {part}: {i}/{len(rs)}",flush=True)
    from .conditional import configure
    configure(7345,True)
    teacher=local_teacher(weights)
    signature=fingerprint(dict(version="raw_cache_v1",images=image_hashes,
        weights={n:digest(weights/n) for n in ("config.json","preprocessor_config.json","model.safetensors")},
        source=digest(Path(__file__)),extractor=digest(ROOT/"vendor/feature_extractor.py"),environment=environment(),batch=batch_size))
    if verified(output,signature):
        print("COMPLETE feature cache verified; no re-extraction",flush=True)
        return
    output.mkdir(parents=True,exist_ok=False)
    table(output/"raw_image_sha256.csv",image_hashes)
    dump(output/"environment.json",environment())
    resize=v2.Resize((640,512),interpolation=v2.InterpolationMode.BICUBIC,antialias=False)
    torch.cuda.synchronize()
    begin=time.perf_counter()
    shared=dict(smoke=False,grid=[40,32],dim=384,
        split_sha256=digest(ROOT/"splits/historical/LIBAD_normal70base_val15normal_seed7345.csv"),
        model_sha256=digest(weights/"model.safetensors"),weight_config_sha256=digest(weights/"config.json"),
        processor_sha256=digest(weights/"preprocessor_config.json"),extractor_sha256=digest(ROOT/"vendor/feature_extractor.py"),
        extraction_recipe="libad_offline_raw_v1;explicit local AutoModel;strict CUDA;batch2",
        preprocessing="official TIFF scaling A/B /255; L unchanged; bicubic640x512 antialias=False; processor normalization; bf16")
    normal=output/"normal"
    test=output/"test"
    normal.mkdir();test.mkdir()
    for part,rs in ordered.items():
        dest=test if part=="test" else normal
        arrays={m:np.lib.format.open_memmap(dest/f"{part}_{m}.npy",mode="w+",dtype=np.float16,
                                          shape=(len(rs),1280,384)) for m in MODS}
        for start in range(0,len(rs),batch_size):
            chunk=rs[start:start+batch_size]
            for m,suffix in zip(MODS,SUFFIXES):
                xs=[]
                for r in chunk:
                    a=tifffile.imread(image_path(root,r,suffix)).astype(np.float32)
                    if a.ndim!=2 or not np.isfinite(a).all():
                        raise ValueError("Expected finite grayscale2D TIFF")
                    if suffix in ("A","B"):
                        a=a/255.
                    xs.append(resize(torch.from_numpy(a).unsqueeze(0)))
                with torch.inference_mode():
                    tokens=teacher(torch.stack(xs))
                if tuple(tokens.shape)!=(len(chunk),1280,384) or tuple(teacher.last_grid_size)!=(40,32):
                    raise ValueError("Teacher output shape differs")
                values=tokens.float().cpu().numpy().astype(np.float16)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite features after FP16 storage conversion")
                arrays[m][start:start+len(chunk)]=values
            if start%40==0 or start+len(chunk)==len(rs):
                print(f"EXTRACT {part}: {start+len(chunk)}/{len(rs)}",flush=True)
        for a in arrays.values():a.flush()
        del arrays
    dump(normal/"index.json",dict(**shared,rows={s:ordered[s] for s in ("train","val")},test_images_read=False,
         note="normal-source partition only;teacher frozen;normal index doesnot enumerate TEST extraction"))
    dump(test/"index.json",dict(**shared,rows=ordered["test"],status="complete",test_images_read=True,
         anomaly_images_read=True,normalization="raw official final tokens; no split-fitted transforms"))
    torch.cuda.synchronize()
    dump(output/"extraction_timing.json",dict(seconds=time.perf_counter()-begin,teacher_only=True,
         fitted_to_images=False,test_scoring=False,raw_test_images_read=True))
    complete(output,signature)
    print("RAW CACHE COMPLETE; no normal model fitting or TEST scoring performed",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--server-run",action="store_true",required=True)
    a=p.parse_args()
    for key in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE"):os.environ[key]="1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    extract(read(a.config))


if __name__=="__main__":main()
