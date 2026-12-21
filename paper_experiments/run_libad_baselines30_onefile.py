"""Server-only 30-partition baselines. No downloads or anomaly fitting.
Default: frozen-DINO FPS memory and PaDiM-style LedoitWolf64 adaptation.
Optional: local ImageNet ResNet18 PaDiM100, epsilon=.01, RGB-replicated TIFFs.
Multimodal OCSVM fusion is an LIBAD adaptation, not original PaDiM.
Existing fitted DA-Core/MCPF scores are reused; they are not retrained.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from datetime import datetime

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def table(p,rs):
    if not rs:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def finish(folder,info):
    files={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file() and p.name not in ['complete.json','incomplete.json']}
    dump(folder/'complete.json',dict(status='complete',files=files,**info))
    if (folder/'incomplete.json').exists():(folder/'incomplete.json').unlink()
def verify(folder):
    r=read(folder/'complete.json')
    if r['status']!='complete' or any(not (folder/n).is_file() or sha(folder/n)!=h for n,h in r['files'].items()):raise ValueError('Completed artifact changed: '+str(folder))
    return r

def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('D:/LIBAD_FromScratch/libad-complementary'))
    p.add_argument('--run-root',type=Path,default=Path('D:/LIBAD_FromScratch/outputs/complementary30_fix2'))
    p.add_argument('--dataset-root',type=Path,default=Path('D:/ElectrodeResearch/LIBAD'))
    p.add_argument('--methods',default='fps_memory,padim64')
    p.add_argument('--r18-weights',type=Path)
    p.add_argument('--channel-seed',type=int,default=20261203)
    p.add_argument('--output',type=Path)
    p.add_argument('--server-run',action='store_true',required=True)
    p.add_argument('--worker',choices=['cache','baseline'],help=argparse.SUPPRESS)
    p.add_argument('--partition',help=argparse.SUPPRESS)
    p.add_argument('--method',help=argparse.SUPPRESS)
    return p.parse_args()

def main():
    a=args()
    for k in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','PYTHONDONTWRITEBYTECODE']:os.environ[k]='1'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';sys.dont_write_bytecode=True
    import numpy as np
    sys.path.insert(0,str(a.project_root/'src'))
    from libad_complementary import dacore as d,evaluation as ev,conditional as c
    from libad_complementary.data import FeaturePool,validate_split
    from libad_complementary.artifacts import environment
    plan=read(a.run_root/'plan.json');splits=read(a.run_root/'splits.json')
    if len(splits)!=30 or len({s['id'] for s in splits})!=30:raise ValueError('Exactly 30 unique partitions required')
    if not (a.run_root/'suite_complete.json').exists():raise FileNotFoundError('Completed main suite required')
    for rel in ['src/libad_complementary/data.py','src/libad_complementary/dacore.py','src/libad_complementary/evaluation.py',
                'src/libad_complementary/conditional.py','vendor/memory_bank.py','vendor/decision_fusion.py']:
        if sha(a.project_root/rel)!=plan['source_hashes'].get(rel):raise ValueError('Frozen source mismatch: '+rel)
    methods=[m.strip() for m in a.methods.split(',')]
    if not methods or len(set(methods))!=len(methods) or not set(methods)<={'fps_memory','padim64','padim_r18'}:raise ValueError('Invalid methods')
    if 'padim_r18' in methods and (a.r18_weights is None or not a.r18_weights.is_file()):raise FileNotFoundError('Manually provide --r18-weights for torchvision ImageNet ResNet18; no download.')
    if a.output is None:a.output=a.run_root.parent/('baselines30_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out=a.output
    if a.worker:
        import torch
        import joblib
        from sklearn.covariance import LedoitWolf
        c.configure(plan['protocol']['bank_seed'],True)
        pool=FeaturePool(plan['paths'],open_arrays=a.worker!='cache')
        for split_check in splits:validate_split(split_check,pool)
        if a.worker=='cache':
            from libad_complementary.extraction import image_path
            from torchvision.models import resnet18
            import tifffile
            import torch.nn.functional as F
            folder=out/'resnet18_cache';folder.mkdir(exist_ok=False)
            dump(folder/'incomplete.json',dict(status='incomplete'))
            model=resnet18(weights=None)
            state=torch.load(a.r18_weights,map_location='cpu',weights_only=True)
            if not isinstance(state,dict):raise TypeError('Raw torchvision ResNet18 state_dict required')
            model.load_state_dict(state,strict=True);model.cuda().eval()
            channels=np.sort(np.random.default_rng(a.channel_seed).choice(448,100,replace=False));np.save(folder/'channels.npy',channels)
            keys=sorted(pool.records);dump(folder/'keys.json',keys);rawhash=[]
            mean=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1);std=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
            for mod,suffix in [('vis_a','A'),('vis_b','B'),('xray_l','L')]:
                array=np.lib.format.open_memmap(folder/(mod+'.npy'),mode='w+',dtype=np.float32,shape=(len(keys),3136,100))
                for st in range(0,len(keys),2):
                    xs=[]
                    for key in keys[st:st+2]:
                        file=image_path(a.dataset_root,pool.records[key],suffix);rawhash.append(dict(sample_key=key,modality=mod,sha256=sha(file)))
                        im=tifffile.imread(file).astype(np.float32)
                        if im.ndim!=2 or not np.isfinite(im).all():raise ValueError('Finite 2D TIFF required')
                        if suffix in ['A','B']:im=im/255.
                        x=torch.from_numpy(im).view(1,1,*im.shape).cuda()
                        resized=F.interpolate(x,size=(256,256),mode='bicubic',align_corners=False,antialias=True)
                        xs.append(resized[:,:,16:240,16:240])
                    with torch.inference_mode():
                        x=torch.cat(xs).repeat(1,3,1,1);x=(x-mean)/std
                        x=model.maxpool(model.relu(model.bn1(model.conv1(x))));v1=model.layer1(x);v2=model.layer2(v1);v3=model.layer3(v2)
                        emb=torch.cat([v1,F.interpolate(v2,size=v1.shape[-2:],mode='nearest'),F.interpolate(v3,size=v1.shape[-2:],mode='nearest')],1)[:,channels]
                        val=emb.flatten(2).transpose(1,2).cpu().numpy()
                    if val.shape!=(len(xs),3136,100) or not np.isfinite(val).all():raise ValueError('R18 feature shape failed')
                    array[st:st+len(xs)]=val
                array.flush();del array;gc.collect();torch.cuda.empty_cache();print('R18 extracted',mod,flush=True)
            table(folder/'raw_hashes.csv',rawhash);finish(folder,dict(weights_sha256=sha(a.r18_weights),normalization='ImageNet RGB; LIBAD A/B /255 L unchanged; bicubic256 center crop224; antialias=True',
                layers=['layer1','layer2','layer3'],channels=100,full_dim=448,grid=[56,56],precision='float32',scope='frozen per-image features only; no TEST fitting'));return
        split=next(s for s in splits if s['id']==a.partition)
        folder=out/split['id']/a.method;folder.mkdir(parents=True,exist_ok=False);dump(folder/'incomplete.json',dict(status='incomplete'))
        arr={s:pool.view(split[s]) for s in ['train','val','test']}
        if a.method=='padim_r18':
            cache=out/'resnet18_cache';keys=read(cache/'keys.json');loc={k:i for i,k in enumerate(keys)}
            matrices={m:np.load(cache/(m+'.npy'),mmap_mode='r',allow_pickle=False) for m in ['vis_a','vis_b','xray_l']}
            class R18View:
                def __init__(self,m,ks):self.m=m;self.ix=[loc[k] for k in ks]
                def __len__(self):return len(self.ix)
                def __getitem__(self,ix):
                    if isinstance(ix,slice):return matrices[self.m][self.ix[ix]]
                    if isinstance(ix,(int,np.integer)):return matrices[self.m][self.ix[int(ix)]]
                    return matrices[self.m][[self.ix[int(i)] for i in ix]]
            arr={s:{m:R18View(m,split[s]) for m in matrices} for s in arr}
        evidence={s:[] for s in arr};start=time.perf_counter()
        for group,mods in [('vis',['vis_a','vis_b']),('xray_l',['xray_l'])]:
            if a.method=='fps_memory':
                cfg=d.bank_config();cfg['coreset_selection_method']='fps';bank=d.upstream('memory_bank').PatchMemoryBank(**cfg)
                for st in range(0,len(split['train']),2):
                    ids=list(range(st,min(st+2,len(split['train']))));bank.add_tokens(torch.cat([d.raw(arr['train'],ids,m,'cpu') for m in mods],0))
                bank.fit();bank.save(folder/(group+'_bank.pt'))
                bank.patch_lib=[];bank.full_patch_lib=None;bank.coreset_projection=None;bank.coreset_min_distances=None
                gc.collect();torch.cuda.empty_cache()
                for s in arr:evidence[s].append(d.bank_score(bank,arr[s],group))
                del bank
            else:
                r18=a.method=='padim_r18';dim=100 if r18 else 64;positions=3136 if r18 else 1280
                channels=np.arange(100) if r18 else np.sort(np.random.default_rng(a.channel_seed).choice(384,64,replace=False))
                np.save(folder/(group+'_channels.npy'),channels)
                train=np.concatenate([np.asarray(arr['train'][m][:],dtype=np.float32)[:,:,channels] for m in mods])
                mean=train.mean(0);precision=np.empty((positions,dim,dim),dtype=np.float64)
                for j in range(positions):
                    if r18:
                        cov=np.cov(train[:,j,:],rowvar=False)+.01*np.eye(dim);precision[j]=np.linalg.inv(cov)
                    else:precision[j]=LedoitWolf().fit(train[:,j,:]).precision_
                np.savez(folder/(group+'_gaussian.npz'),mean=mean,precision=precision)
                if r18:
                    from scipy.ndimage import gaussian_filter
                    import torch.nn.functional as F
                for s in arr:
                    scores=[]
                    for st in range(0,len(split[s]),2):
                        side=[]
                        for m in mods:
                            ids=list(range(st,min(st+2,len(split[s]))));v=np.asarray(arr[s][m][ids],dtype=np.float64)[:,:,channels]-mean
                            distance=np.sqrt(np.maximum(np.einsum('bpi,pij,bpj->bp',v,precision,v,optimize=True),0))
                            if r18:
                                maps=F.interpolate(torch.from_numpy(distance.reshape(len(ids),1,56,56)),size=(224,224),mode='bicubic',align_corners=False).numpy()[:,0]
                                side.append(np.array([gaussian_filter(x,sigma=4).max() for x in maps]))
                            else:side.append(distance.max(1))
                        scores.extend(np.max(side,axis=0))
                    evidence[s].append(np.asarray(scores))
                del train,precision
            gc.collect();torch.cuda.empty_cache()
        Fusion=d.upstream('decision_fusion').DecisionFusionCalibrator
        f=Fusion(nu=.5,max_iter=1000,random_state=0,invert_score=False,fit_pixel=False)
        f.add_image_scores(np.column_stack(evidence['train']));f.fit();joblib.dump(f.image_fuser,folder/'fuser.joblib')
        values={s:f.image_fuser.score_samples(np.column_stack(v)).astype(np.float32).astype(np.float64) for s,v in evidence.items()}
        # Freeze normal-only threshold before TEST metric calculation.
        threshold=float(np.quantile(values['val'],.95,method='linear'));dump(folder/'threshold.json',dict(value=threshold,source='normalVAL55 linearq95'))
        for s,v in values.items():np.save(folder/(s+'_scores.npy'),v)
        dump(folder/'keys.json',{s:split[s] for s in arr})
        y=np.array([pool.records[k]['source']=='anomaly' for k in split['test']],int)
        result=dict(partition=split['id'],method=a.method,**ev.metrics(y,values['test'],threshold))
        dump(folder/'metrics.json',result);finish(folder,dict(metric=result,seconds=time.perf_counter()-start,normal_only=True));print('COMPLETE WORKER',split['id'],a.method,flush=True);return

    # Coordinator: workers isolate peak RAM/GPU use and completed jobs can resume.
    import importlib.util
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA server required; no CPU fallback')
    for module in ['joblib','sklearn','scipy']+(['torchvision','tifffile'] if 'padim_r18' in methods else []):
        if importlib.util.find_spec(module) is None:raise ModuleNotFoundError('Required installed dependency: '+module)
    audit_pool=FeaturePool(plan['paths'],open_arrays=False)
    for split_check in splits:validate_split(split_check,audit_pool)
    input_hashes={}
    barrier=read(a.run_root/'calibration_barrier.json')
    for split_check in splits:
        rid_check=f"{split_check['id']}__real__t{plan['protocol']['train_seed']}"
        reference=a.run_root/'scores'/rid_check;receipt=read(reference/'complete.json')
        for filename in ['dacore.npy','xvis.npy','test_records.json','identity.json']:
            file=reference/filename
            if sha(file)!=receipt['files'][filename]:raise ValueError('Reference artifact changed: '+str(file))
            input_hashes[str(file)]=receipt['files'][filename]
        calibration=a.run_root/'calibrations'/(rid_check+'.json')
        if sha(calibration)!=barrier['calibration_sha256'][rid_check]:raise ValueError('Calibration changed: '+rid_check)
        input_hashes[str(calibration)]=sha(calibration)
    if 'padim_r18' in methods:
        from libad_complementary.extraction import image_path
        from torchvision.models import resnet18
        probe=resnet18(weights=None)
        probe.load_state_dict(torch.load(a.r18_weights,map_location='cpu',weights_only=True),strict=True);del probe
        for record in audit_pool.records.values():
            for suffix in ['A','B','L']:image_path(a.dataset_root,record,suffix)
    out.mkdir(parents=True,exist_ok=True)
    signature=dict(script_sha256=sha(__file__),plan_sha256=sha(a.run_root/'plan.json'),splits_sha256=sha(a.run_root/'splits.json'),
        methods=methods,channel_seed=a.channel_seed,r18_weights_sha256=sha(a.r18_weights) if a.r18_weights else None,reference_hashes=input_hashes,
        project_root=str(a.project_root.resolve()),run_root=str(a.run_root.resolve()),dataset_root=str(a.dataset_root.resolve()))
    if (out/'protocol.json').exists():
        if read(out/'protocol.json')['identity']!=signature:raise ValueError('Resume identity mismatch; use a fresh output')
    else:
        dump(out/'protocol.json',dict(identity=signature,environment=environment(),partitions=[s['id'] for s in splits],
            common='same197normalTRAIN55normalVAL492TEST; same normalTRAIN OCSVM; normalVALq95; A/B shared VIS model',
            fps='DINOv3 raw last tokens,5percent FPS, otherwise DA-Core bank parameters',
            padim64='DINOv3 random64; seed in identity.channel_seed; per-position LedoitWolf covariance, patchmax',
            padim_r18='ImageNet ResNet18 layers1/2/3 random100; sample covariance+.01I; bicubic resize256 center crop224; bicubic maps Gaussian sigma4; modality fusion adapted for LIBAD',
            notes=['PaDiM64 is not original PaDiM. R18 follows key paper settings but grayscale three-view input and OCSVM fusion are LIBAD adaptations.',
            'No TEST minmax scaling. No abnormal training. No claim of original MVTec reproduction.',
            'DA-Core and MCPF-AD reuse corresponding historical fitted scores, not score averages across partitions.']))
    if (out/'complete.json').exists():verify(out);print('Already COMPLETE:',out);return
    dump(out/'incomplete.json',dict(status='incomplete'));print('Output:',out,flush=True)
    def launch(kind,partition=None,method=None):
        label='r18_cache' if kind=='cache' else partition+'__'+method
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--server-run','--worker',kind,
             '--project-root',str(a.project_root),'--run-root',str(a.run_root),'--dataset-root',str(a.dataset_root),
             '--output',str(out),'--methods',a.methods,'--channel-seed',str(a.channel_seed)]
        if a.r18_weights:cmd+=['--r18-weights',str(a.r18_weights)]
        if partition:cmd+=['--partition',partition,'--method',method]
        print('START',label,flush=True)
        with (out/(label+'.log')).open('w',encoding='utf-8') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError('Stopped; inspect '+str(out/(label+'.log'))+'; keep completed jobs')
    if 'padim_r18' in methods:
        cache=out/'resnet18_cache'
        if (cache/'complete.json').exists():verify(cache)
        elif cache.exists():raise RuntimeError('Partial R18 cache; inspect and move aside manually before resume')
        else:launch('cache')
    allrows=[];classrows=[];score_rows=[]
    for split in splits:
        for method in methods:
            folder=out/split['id']/method
            if (folder/'complete.json').exists():info=verify(folder)
            elif folder.exists():raise RuntimeError('Partial job: '+str(folder)+'; inspect log then move this job folder aside before resume')
            else:launch('baseline',split['id'],method);info=verify(folder)
            allrows.append(info['metric'])
        rid=f"{split['id']}__real__t{plan['protocol']['train_seed']}";sf=a.run_root/'scores'/rid
        rec=read(sf/'test_records.json');keys=[r['sample_key'] for r in rec]
        if len(keys)!=492 or len(set(keys))!=492 or set(keys)!=set(split['test']):raise ValueError('Reference entity mismatch')
        cal=read(a.run_root/'calibrations'/(rid+'.json'));dv=np.load(sf/'dacore.npy',allow_pickle=False);xv=np.load(sf/'xvis.npy',allow_pickle=False)
        refvalues=ev.combine(dv,xv,cal);y=np.array([r['source']=='anomaly' for r in rec],int)
        score_sources={}
        for method in ['dacore','robust_mean']:
            allrows.append(dict(partition=split['id'],method=method,**ev.metrics(y,refvalues[method],cal['thresholds'][method])))
            score_sources[method]=(keys,refvalues[method],cal['thresholds'][method])
        for method in methods:
            folder=out/split['id']/method;kk=read(folder/'keys.json')['test'];vv=np.load(folder/'test_scores.npy',allow_pickle=False);th=read(folder/'threshold.json')['value'];score_sources[method]=(kk,vv,th)
        mapping={r['sample_key']:r for r in rec}
        for method,(kk,vv,th) in score_sources.items():
            for key,v in zip(kk,vv):score_rows.append(dict(partition=split['id'],method=method,sample_key=key,class_name=mapping[key]['class_name'],label=int(mapping[key]['source']=='anomaly'),score=float(v),threshold=th,alarm=int(v>=th)))
            for cls in sorted({r['class_name'] for r in rec if r['source']=='anomaly'}):
                values=[v>=th for k,v in zip(kk,vv) if mapping[k]['source']=='anomaly' and mapping[k]['class_name']==cls]
                classrows.append(dict(partition=split['id'],method=method,class_name=cls,n=len(values),recall=float(np.mean(values))))
        table(out/'per_partition.csv',allrows)
    table(out/'per_class.csv',classrows);table(out/'entity_scores.csv',score_rows)
    summary=[]
    for method in methods+['dacore','robust_mean']:
        rs=[r for r in allrows if r['method']==method]
        if len(rs)!=30:raise ValueError('Incomplete method '+method)
        row=dict(method=method,n_partitions=30)
        for metric in ['auroc','ap','fpr95','fixed_fpr','fixed_recall','fixed_precision','fixed_f1']:
            v=[float(r[metric])*100 for r in rs];row[metric+'_mean_percent']=statistics.mean(v);row[metric+'_sd_pp']=statistics.stdev(v)
        summary.append(row)
    table(out/'comparison30_percent.csv',summary)
    ref={r['partition']:r for r in allrows if r['method']=='dacore'}
    table(out/'paired_delta_vs_dacore_pp.csv',[dict(partition=r['partition'],method=r['method'],**{k:100*(r[k]-ref[r['partition']][k]) for k in ['auroc','ap','fpr95','fixed_fpr','fixed_recall']}) for r in allrows if r['method']!='dacore'])
    finish(out,dict(partitions=30,methods=methods+['dacore','robust_mean'],retrained_references=False));print('COMPLETE:',out,flush=True)

if __name__=='__main__':main()
