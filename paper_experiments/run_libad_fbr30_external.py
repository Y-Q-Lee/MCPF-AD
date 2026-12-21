"""Server-only FBR VIS+X-ray adaptation; 30 normal-only paired partitions.
Author BiCMA/SGAF/MMCR retained. No downloads; no laptop execution.
"""
from __future__ import annotations
import argparse
import base64
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import zlib

VERSION = 'fbr-libad30-v1-20261209'
AUTHOR_COMMIT = '20326241da0cbd0859b208b2821c2ec456e97b94'
# Restricted upstream payload omitted; supplied explicitly at runtime.
BUNDLED_SHA256 = 'c07aa2d59969203015ab12b8d04c5406d410ed3ac5da2ab1ee93a956542fc18e'
BUNDLED_LICENSE = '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'
SOURCE_FILE_SHA256 = {'src/fbr/models/bicma.py': '4391737e284a4d09b4b7995920f688d18fcce6b555f03d4ed25bc438a8a32853', 'src/fbr/models/sgaf.py': 'b8ec76b61d4b8eb68b9804eabd412d39e41aab038d04003a841a221d803fd9cf', 'src/fbr/models/mmcr.py': '817289fb2f64227db7c90919c791e09fa727edee3384a653f3cfd4f8e09b2a27', 'src/fbr/models/fbr.py': '56e004ee3eedea6bff13261f9df73f3493413f6719fb2041dc2ea938b7584e33', 'src/fbr/engine/trainer.py': '4a0217d895119d7439ef85d0f9bebdceb00a919903a9c3b4c49e82746ab12270', 'src/fbr/engine/evaluator.py': '0aeddea9d27743eb7dc4881e6c7d529d70329ed56e3a59383fc5eb74fe066e5e', 'configs/base.yaml': '2d3d62ffb5413d31a770a881c4c35f58ea898d9dc45d97d8af3527a34b014371', 'LICENSE': '8eb70fa78ea9c4de357e1f332cd1943a674d3fbe19b7ed5abe8737daf78f5bc3'}

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(v,indent=2,ensure_ascii=True,allow_nan=False),encoding='utf-8')
    temp.replace(p)
def table(p,rs):
    if not rs: raise ValueError('Empty required table: '+str(p))
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
        w.writeheader();w.writerows(rs)
    temp.replace(p)
def seal(folder):
    dump(folder/'complete.json',dict(status='complete',files={str(p.relative_to(folder)).replace('\\','/'):sha(p)
         for p in folder.rglob('*') if p.is_file() and p.name!='complete.json'}))
def checked(folder):
    receipt=read(folder/'complete.json')
    if receipt.get('status','complete')!='complete' or not receipt.get('files'):raise ValueError('Incomplete stage: '+str(folder))
    for name,value in receipt['files'].items():
        p=folder/name
        if not p.is_file() or sha(p)!=value:raise ValueError('Frozen artifact missing/changed: '+str(p))
def require_files(folder,names):
    receipt=read(folder/'complete.json')
    for name in names:
        p=folder/name
        if not p.is_file() or receipt.get('files',{}).get(name)!=sha(p):raise ValueError('Historical file mismatch: '+str(p))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('D:/LIBAD_FromScratch'))
    p.add_argument('--run-root',type=Path,default=Path('D:/LIBAD_FromScratch/outputs/complementary30_fix2'))
    p.add_argument('--author-source',type=Path,required=True,help='Manually obtained FBR_ADAPTER_SOURCE.py matching the recorded SHA256')
    p.add_argument('--output',type=Path,default=Path('D:/LIBAD_FromScratch/outputs/fbr30_v1'))
    p.add_argument('--budgets',nargs='+',choices=['author300','equal50'],default=['equal50'])
    p.add_argument('--resume',action='store_true')
    p.add_argument('--server-run',action='store_true',required=True)
    a=p.parse_args()
    for name in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE']:os.environ[name]='1'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    package=a.project_root.resolve()
    if not (package/'src/libad_complementary/__init__.py').is_file():package=package/'libad-complementary'
    if not (package/'src/libad_complementary/__init__.py').is_file():raise FileNotFoundError('LIBAD package not found: '+str(package))
    sys.path.insert(0,str(package/'src'))
    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F
    from libad_complementary import conditional as c,evaluation as ev
    from libad_complementary.data import FeaturePool,cache_hashes,validate_split
    import libad_complementary
    if Path(libad_complementary.__file__).resolve().parent!=package/'src/libad_complementary':raise ValueError('Wrong package import')
    run,out=a.run_root.resolve(),a.output.resolve()
    plan,splits=read(run/'plan.json'),read(run/'splits.json')
    if not (run/'suite_complete.json').is_file() or len(splits)!=30 or len({s['id'] for s in splits})!=30:raise ValueError('Complete30 suite required')
    for rel in ['src/libad_complementary/conditional.py','src/libad_complementary/data.py','src/libad_complementary/evaluation.py','src/libad_complementary/artifacts.py']:
        if sha(package/rel)!=plan['source_hashes'].get(rel):raise ValueError('Source mismatch: '+rel)
    barrier=read(run/'calibration_barrier.json');seed=int(plan['protocol']['train_seed']);proto=plan['protocol']
    if int(proto['epochs'])!=50 or int(proto['batch_size'])!=8:
        raise ValueError('equal50 requires the frozen primary protocol epochs50 and batch8')
    for split in splits:
        rid=f"{split['id']}__real__t{seed}"
        require_files(run/'scores'/rid,['dacore.npy','xvis.npy','test_records.json'])
        cf=run/'calibrations'/(rid+'.json')
        if sha(cf)!=barrier['calibration_sha256'][rid]:raise ValueError('Frozen calibration changed: '+rid)
    source=a.author_source.read_text(encoding='utf-8')
    if hashlib.sha256(source.encode('utf-8')).hexdigest() != 'c07aa2d59969203015ab12b8d04c5406d410ed3ac5da2ab1ee93a956542fc18e':raise ValueError('FBR author source differs from the recorded adaptation')
    if hashlib.sha256(source.encode()).hexdigest()!=BUNDLED_SHA256:raise ValueError('Bundled FBR source SHA mismatch')
    identity=dict(version=VERSION,script_sha256=sha(__file__),primary_plan_sha256=sha(run/'plan.json'),
        splits_sha256=sha(run/'splits.json'),primary_receipt_sha256=sha(run/'suite_complete.json'),
        budgets=a.budgets,seed=seed,source_file_sha256=SOURCE_FILE_SHA256,
        author_commit=AUTHOR_COMMIT,
        backbone='shared frozen raw DINOv3 tokens40x32x384; FP16 cache promoted to FP32',
        deterministic_ops='separable-matrix adaptive average pooling and bilinear interpolation; native forward/backward checked on server before fit; TF32 off',
        model='author BiCMA960 heads8 attention28; SGAF64; MMCR hidden864/1042; input/output384',
        mapping='shared head on (VIS A,X) and (VIS B,X); rectangular reshape; no invalid-point mask',
        postprocess='per-side product L2-normalized residuals; bilinear640x512; 5x5mean five passes then7x7 three; max/sqrt(nonzero mean); side max',
        equal50='primary AdamW cosine50epochs batch8 entities (16 side pairs); final epoch; no test-selected checkpoint',
        author300='optional Adam lr0.001 wd0;300epochs batch2 entities (4 side pairs); final epoch; adapted not native reproduction',
        feature_normalization='raw features; cosine training loss; L2-normalized Euclidean residuals at scoring',
        calibration='55 normalVAL linear q95; alarm>=threshold; all30fits frozen before TEST',
        original_paper_difference='RGB/PointMAE replaced by DINO VIS/X;384 channels;40x32 tokens;640x512 scoring maps; two sides pooled by max; shared fit across LIBAD classes')

    if out.exists() and any(out.iterdir()):
        if not a.resume or not (out/'protocol.json').is_file() or read(out/'protocol.json')!=identity:raise ValueError('Existing output requires identical inputs and --resume')
    else:out.mkdir(parents=True,exist_ok=True)
    dump(out/'protocol.json',identity)
    if (out/'complete.json').exists():checked(out);print('ALREADY COMPLETE',out);return
    (out/'FBR_ADAPTER_SOURCE.py').write_text(source,encoding='utf-8')
    (out/'LICENSE.FBR').write_text(zlib.decompress(base64.b64decode(BUNDLED_LICENSE)).decode('utf-8'),encoding='utf-8')
    if cache_hashes(plan['paths'])!=plan['cache_sha256']:raise ValueError('Feature cache hash mismatch')
    pool=FeaturePool(plan['paths']);c.configure(seed,True)
    for split in splits:
        validate_split(split,pool)
    print('ALL30 SPLITS AND INPUT RECEIPTS VERIFIED',flush=True)
    ns=dict(torch=torch,nn=nn,F=F)
    exec(compile(source,'FBR_ADAPTER_SOURCE.py','exec'),ns)
    ns['F']=ns['DeterministicFunctional']()
    Block=ns['LIBADFBR']
    def build():
        c.configure(seed,True)
        return Block().cuda().float()
    def batch(arr,ids):
        tensors={m:torch.from_numpy(np.asarray(arr[m][ids],dtype=np.float32).copy()).cuda() for m in ['vis_a','vis_b','xray_l']}
        if any(not bool(torch.isfinite(t).all()) for t in tensors.values()):raise ValueError('Nonfinite tokens')
        return torch.cat([tensors['vis_a'],tensors['vis_b']],0),torch.cat([tensors['xray_l'],tensors['xray_l']],0)
    @torch.inference_mode()
    def score(model,arr):
        model.eval();values=[]
        for start in range(0,len(arr['vis_a']),2):
            ids=list(range(start,min(start+2,len(arr['vis_a']))));vis,xray=batch(arr,ids)
            response=model.score(vis,xray)
            # Side order is [A batch, B batch], not interleaved.
            response=torch.maximum(response[:len(ids)],response[len(ids):])
            values.extend(response.cpu().double().tolist())
        return ev.finite(values,len(arr['vis_a']))
    operator_checks=[]
    for kind,size in [('pool',28),('linear',(40,32)),('linear',(640,512))]:
        shape=(1,2,40,32) if kind=='pool' else (1,2,28,28) if size==(40,32) else (1,2,40,32)
        inp=torch.sin(torch.arange(int(np.prod(shape)),dtype=torch.float32)).reshape(shape).requires_grad_(True)
        actual=ns['F'].resize(inp,size,kind)
        native=F.adaptive_avg_pool2d(inp,size) if kind=='pool' else F.interpolate(inp,size=size,mode='bilinear',align_corners=False)
        delta=float((actual-native).abs().max())
        actual_grad=torch.autograd.grad(actual.mean(),inp,retain_graph=True)[0]
        native_grad=torch.autograd.grad(native.mean(),inp)[0]
        grad_delta=float((actual_grad-native_grad).abs().max())
        gpu_inp=inp.detach().cuda().requires_grad_(True)
        gpu=ns['F'].resize(gpu_inp,size,kind)
        gpu_delta=float((gpu.cpu()-native.detach()).abs().max())
        gpu.mean().backward()
        gpu_grad_delta=float((gpu_inp.grad.cpu()-native_grad).abs().max())
        row=dict(kind=kind,size=size,max_abs=delta,grad_max_abs=grad_delta,
                 cuda_max_abs=gpu_delta,cuda_grad_max_abs=gpu_grad_delta)
        operator_checks.append(row)
        if max(delta,grad_delta,gpu_delta,gpu_grad_delta)>2e-5:
            dump(out/'operator_checks.json',operator_checks)
            raise ValueError('Deterministic operator verification failed; no model fits started')
    dump(out/'operator_checks.json',operator_checks)
    del inp,actual,native,actual_grad,native_grad,gpu_inp,gpu
    # Real NORMAL-only forward/backward gate detects CUDA/shape/OOM before 30 fits.
    model=build();normal_keys=pool.split(splits[0],head=True)['train']
    vis,xray=batch(pool.view(normal_keys),list(range(8 if 'equal50' in a.budgets else 2)))
    loss=model(vis,xray)
    if not bool(torch.isfinite(loss)):raise ValueError('FBR normal-only preflight loss is nonfinite')
    loss.backward()
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
        raise ValueError('FBR normal-only preflight gradients are nonfinite')
    dump(out/'normal_preflight.json',dict(passed=True,entities=len(vis)//2,parameters=sum(p.numel() for p in model.parameters()),loss=float(loss.detach()),test_read=False))
    del model,vis,xray,loss
    gc.collect();torch.cuda.empty_cache()
    print('NORMAL-ONLY FULL MODEL FORWARD/BACKWARD PREFLIGHT PASSED',flush=True)
    fit_folders={}
    for split in splits:
        validate_split(split,pool);keys=pool.split(split,head=True)
        tr,va=pool.view(keys['train']),pool.view(keys['val'])
        for budget in a.budgets:
            tag=split['id']+'__'+budget;folder=out/'fits'/tag
            if (folder/'complete.json').exists():
                checked(folder);fit_folders[tag]=folder;print('VERIFIED FIT',tag,flush=True);continue
            if folder.exists() and not a.resume:raise ValueError('Incomplete fit requires --resume: '+str(folder))
            folder.mkdir(parents=True,exist_ok=True);model=build()
            if not (folder/'initial.pt').exists():torch.save(model.state_dict(),folder/'initial.pt')
            bs=2 if budget=='author300' else int(proto['batch_size'])
            lr=.001 if budget=='author300' else float(proto['lr_start'])
            wd=0. if budget=='author300' else float(proto['weight_decay'])
            optimizer_class=torch.optim.Adam if budget=='author300' else torch.optim.AdamW
            opt=optimizer_class(model.parameters(),lr=lr,weight_decay=wd,foreach=False)
            history=[];updates=0;started=time.perf_counter();n=len(keys['train'])
            epochs=50 if budget=='equal50' else 300
            first_epoch=1;previous_seconds=0.
            progress=folder/'progress.pt'
            if progress.exists():
                saved=torch.load(progress,map_location='cpu',weights_only=True)
                model.load_state_dict(saved['model'],strict=True);opt.load_state_dict(saved['optimizer'])
                history=saved['history'];updates=saved['updates'];first_epoch=saved['epoch']+1
                previous_seconds=saved['seconds']
                print('RESUME EPOCH',tag,first_epoch,flush=True)
            torch.cuda.reset_peak_memory_stats()

            print('START FIT',tag,'parameters',sum(t.numel() for t in model.parameters()),flush=True)
            for epoch in range(first_epoch,epochs+1):
                order=np.random.default_rng(seed+epoch).permutation(n)
                if budget=='equal50':
                    import math
                    lr=float(proto['lr_end'])+(float(proto['lr_start'])-float(proto['lr_end']))*(1+math.cos(math.pi*(epoch-1)/49))/2
                    for g in opt.param_groups:g['lr']=lr
                total=0.;seen=0;model.train()
                for start in range(0,n,bs):
                    ids=order[start:start+bs].tolist();vis,xray=batch(tr,ids)
                    loss=model(vis,xray)
                    if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite FBR loss')
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if not bool(torch.stack([torch.isfinite(t.grad).all() for t in model.parameters() if t.grad is not None]).all()):raise ValueError('Nonfinite FBR gradient')
                    opt.step();updates+=1;total+=float(loss.detach())*len(ids);seen+=len(ids)
                history.append(dict(epoch=epoch,updates=updates,lr=lr,train_loss=total/seen,entities_seen=seen))
                # Atomic epoch checkpoint includes optimizer; a partial epoch is replayed.
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                    updates=updates,history=history,seconds=previous_seconds+time.perf_counter()-started),folder/'progress.tmp')
                (folder/'progress.tmp').replace(progress)
                table(folder/'history.csv',history)
                print('FIT',tag,'epoch',epoch,'updates',updates,'loss',total/seen,flush=True)
            val=score(model,va)
            torch.save(dict(model=model.state_dict(),budget=budget,seed=seed,updates=updates),folder/'last.pt')
            np.save(folder/'val.npy',val);dump(folder/'val_keys.json',keys['val'])
            threshold=float(np.quantile(val,.95,method='linear'))
            dump(folder/'calibration.json',dict(threshold=threshold,normal_val_n=len(val),quantile=.95,alarm_rule='>=',test_scored=False))
            del model,opt;gc.collect();torch.cuda.empty_cache()
            model=build();model.load_state_dict(torch.load(folder/'last.pt',map_location='cpu',weights_only=True)['model'],strict=True)
            reloaded=score(model,va);delta=float(np.max(np.abs(reloaded-val)))
            dump(folder/'val_reload.json',dict(max_abs=delta,tolerance=proto['val_reload_tolerance'],passed=delta<=proto['val_reload_tolerance']))
            if delta>proto['val_reload_tolerance']:raise ValueError('FBR VAL reload failed')
            dump(folder/'fit_info.json',dict(seconds=previous_seconds+time.perf_counter()-started,peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2,parameters=sum(p.numel() for p in model.parameters()),updates=updates,train_n=n,val_n=len(val),test_scored=False))
            if progress.exists():progress.unlink()
            if (folder/'progress.tmp').exists():(folder/'progress.tmp').unlink()
            seal(folder);fit_folders[tag]=folder
            del model;gc.collect();torch.cuda.empty_cache()
    expected=30*len(a.budgets)
    if len(fit_folders)!=expected:raise ValueError('All fits must finish before TEST scoring')
    frozen={tag:sha(f/'complete.json') for tag,f in fit_folders.items()}
    dump(out/'calibration_barrier.json',dict(all_fits_frozen=True,n_fits=expected,test_scored_before_barrier=False,receipts=frozen))
    results=[];classrows=[]
    for split in splits:
        rid=f"{split['id']}__real__t{seed}";sf=run/'scores'/rid
        records=read(sf/'test_records.json');test_keys=[r['sample_key'] for r in records]
        if len(test_keys)!=492 or set(test_keys)!=set(split['test']):raise ValueError('TEST keys differ')
        labels=np.array([r['source']=='anomaly' for r in records],dtype=np.int64)
        d=np.load(sf/'dacore.npy',allow_pickle=False);x=np.load(sf/'xvis.npy',allow_pickle=False)
        original_cal=read(run/'calibrations'/(rid+'.json'));baseline=ev.combine(d,x,original_cal)
        methods=[('DA-Core',baseline['dacore'],original_cal['thresholds']['dacore']),
                 ('MCPF-AD',baseline['robust_mean'],original_cal['thresholds']['robust_mean'])]
        for budget in a.budgets:
            tag=split['id']+'__'+budget;folder=fit_folders[tag];checked(folder)
            if sha(folder/'complete.json')!=frozen[tag]:raise ValueError('Fit changed after barrier')
            model=build();model.load_state_dict(torch.load(folder/'last.pt',map_location='cpu',weights_only=True)['model'],strict=True)
            val=score(model,pool.view(read(folder/'val_keys.json')))
            expected_val=np.load(folder/'val.npy',allow_pickle=False)
            if float(np.max(np.abs(val-expected_val)))>proto['val_reload_tolerance']:raise ValueError('FBR calibration reload differs before TEST')
            score_dir=out/'scores'/tag
            if (score_dir/'complete.json').exists():
                checked(score_dir);v=np.load(score_dir/'test.npy',allow_pickle=False)
                if read(score_dir/'keys.json')!=test_keys:raise ValueError('Saved score order differs')
            else:
                if score_dir.exists() and not a.resume:raise ValueError('Incomplete TEST requires --resume: '+str(score_dir))
                score_dir.mkdir(parents=True,exist_ok=True);v=score(model,pool.view(test_keys));np.save(score_dir/'test.npy',v);dump(score_dir/'keys.json',test_keys)
                threshold=read(folder/'calibration.json')['threshold']
                table(score_dir/'entity_scores.csv',[dict(sample_key=k,label=int(labels[i]),score=float(v[i]),threshold=threshold,alarm=bool(v[i]>=threshold)) for i,k in enumerate(test_keys)])
                seal(score_dir)
            methods.append(('FBR-LIBAD-'+budget,v,read(folder/'calibration.json')['threshold']))
            del model;gc.collect();torch.cuda.empty_cache()
        for method,v,threshold in methods:
            results.append(dict(partition=split['id'],method=method,**ev.metrics(labels,v,threshold)))
            for cls in sorted({r['class_name'] for r in records if r['source']=='anomaly'}):
                ix=np.array([r['source']=='anomaly' and r['class_name']==cls for r in records])
                classrows.append(dict(partition=split['id'],method=method,class_name=cls,n=int(ix.sum()),recall=float(np.mean(v[ix]>=threshold))))
        table(out/'per_partition.csv',results);table(out/'per_class.csv',classrows)
        print('SCORED',split['id'],flush=True)
    summary=[]
    for method in sorted({r['method'] for r in results}):
        rr=[r for r in results if r['method']==method];row=dict(method=method,n_partitions=len(rr))
        for metric in ev.METRICS:
            v=[100*r[metric] for r in rr];row[metric+'_mean_percent']=statistics.mean(v);row[metric+'_sd_pp']=statistics.stdev(v)
        summary.append(row)
    table(out/'summary30_percent.csv',summary)
    deltas=[]
    for split in splits:
        group={r['method']:r for r in results if r['partition']==split['id']}
        for budget in a.budgets:
            method='FBR-LIBAD-'+budget
            for reference in ['DA-Core','MCPF-AD']:
                deltas.append(dict(partition=split['id'],method=method,reference=reference,
                    **{metric:100*(group[method][metric]-group[reference][metric]) for metric in ev.METRICS}))
    table(out/'paired_differences_pp.csv',deltas)
    seal(out);print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
