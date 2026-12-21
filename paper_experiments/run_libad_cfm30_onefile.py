"""Server-only CFM LIBAD adaptation: frozen DINOv3, 30 paired partitions.

Uses exact CFM mapping classes and postprocessing bundled from the local
official LIBAD snapshot (BSD-3-Clause). This is a VIS+X-ray adaptation, not the
original RGB+point-cloud experiment or a claim of latest SOTA reproduction.
Two declared budgets: official LIBAD 300 updates, and equal50 epoch schedule.
No training/inference is permitted on the laptop. No online model downloads.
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

VERSION = 'cfm-libad30-v1-20261208'
# Replaced by the local packaging step with verbatim class/function sources.
BUNDLED_SOURCE = 'eJztWEtz2zYQvutXoLyYsmnaVqY9eMpLOnEvdieX9tLJcCACkhCTAAekbKme/PcsHsSDlJ34kUNmyoMFArvfty8sQFc17jp0RXG/lfSjFJ9p1TPBb64/ppznN4Jsazq/nCF4CF2hsmSc9WWZdrReZYjxcmVUu+IvwWmGxLYfT+GqL2u8p7IAxD8/XP9t8dTTbVsq03nucOczt7ZhhFBPgAqUBnzoJOKao7MztPDKyr5cMa8qDprOBiCIRBhvtz0IgGnXjFMsQ45sbMNIuXXxihBGSt9CATfGNkwQIldnLh0rIe+xJDYbuyCwO8DzDqa7+XTFRketTRe9a8/XNQ5Fa5KC6RztZrNZ9WjFvWfr/4vuULk8VnUlfk3dBTjLN8Kp3giHvBEOfSbOT7UxS/wq7eWrtKtXaZNXadMf05L+kKLroPng2janG9y2jK/f16K6fboxRXWTubc71pWENX5iJ/E+nmkEoXXZsf9okXQNruvEr9G2Ky7o6W9m5jsbmHbXEoP3dhQvD2bA+jCMBYAZ1uCvx2WrwFZUFMia661ST1ghOqjFwU7vXaynuEu2fhkqnB8BcEdjEIlZR9E/uN7SD1IKmSYBb7PterSk6Eg7dYSEREdgx1GeHAptL0oVNzBjbFkaUYYn1aQW1BMdXNPiGHNrCSAHrGdxT5En5BPzgmbGhYSoQJic+IG+ZrfTVe6k012+qgXu03mG2mKRIcAvTi8yXddDmQU0raSEVb3FNnG+pRyarPVbvQSMSn7Iwzg1qVefxwomduNwpiHFpEcMipnn9GYT1lWStphXe2s63fUSuhEl2eATJYHdbnmw40B8nUxsPfuGmqeb+NALWW3ymnFcr7Wq50CnHnzI0qNn2XfmJY6Wb+ImxVEdesQiAI9EAqIiGB/cKQqjFp3LcpifCNT5/yiti0rhfPKMeUMxDzuvNuyZzAedOUCt5J7itkk+z39Fxyh1ITjxRgUJ7Soh6c+UziCQPzqro3S+jPmFWfXcmAvY2vtSZ8qd4t6U44l1k1J4iIiTEUJyOcaMDU3G+KAwnhppRDaDePTuZb/AfUsVYSWaJdyp4fgltGxxX23KO3U2d6n5ydBST6rjOUNayqoUSYN3ia1QI6w/hMzw30uv9ykUWXoRL3H5yQQObiEhhb6HKJbJ+WbaKCyxZtukA3vmSOZP4MGenQIOW3bw42QMNb23qMxF6O72AnaZu4viMpcXHewwvurEa3Dr47yWjNgw91iuaa9fbHyXGeIucHm3wS3V85sM3cO803Vub8Cbe/QLfDQFro5dWCVOET244RdEBHxjc9GjRhmM9BaCStnyHj3wL+4ypktKOeEtu2P0PgVj4XqhTPNpCFxCzICr/xAEl+kA7Aq+ynoqW1Hjnsa724nFZa9v7gFHvKpumAVcaGv99ZjEi3B2r+HqJiSnsiuuMNxYJ83AFokjt/lc423XMczLWwradbkgqR0N22XdQFESescqeCX9vh0SWgkhiTqiTCVjifmaxtpGrYi0C4MRQ9jBKQr14fVijs7QIj83Puz3cLTsHGNDu41KeWq0MzT8Mk7oDr63ioR9TgyTgXWqdNempylgHR+jBeyU/V6PFFsKdFB52nEzOUKwgzM7yDvYvgdFTCld6FKKwhK8xNkxC+PULOutLF3i4MrshjY/NiG6VSiroTpVZar9ayZ+L9D5pF94mFlgvf16ghj26QLiIGHPkPTdEJE5BOtifkAeGkac+3fzWRyUA6XmTAo0ixDF7y1FXphqdJO2vLwjua00L6ErLhRQE/Yz2NjXYkKgVlzWjEP+33Huc6QS/A5sDqNvNLIBo7C/gPwVkxIRcw=='
BUNDLED_SHA256 = 'a5e86337910375dd05618cb48a2de275d7c86a20deb8372c12989b0df4ce6882'
BUNDLED_LICENSE = 'eJyVVMGO2zYQvfMrBjllAdVtN0APzYmWaJuALKoktY6PskRnCVjiQqJ3sX/fGdrbdZogRS/2mDPz5r03Ay9NAZ9+yU/teXZQ+s6Ns2MsD0+vk//6GOFjdwf3v93/kcHOjYcA5uwZ0673c5z84Rx9GKEde6B2P8IczlPn0svBj+30CscwDXMGLz4+QpjSdzhHNoTeH33XEkAG7eTgyU2Dj9H18DSFZ99jEB/biB8OQU6n8OLHr9CFsffUNKemwcU/Gft9Ad9SmiEc37h0oce68xxhcrFFjgTYHsIzpd5kjiGi9gxzfmYAcEIwwrgdN/b/4oITu1PrBzctGLv/ngPOujHhjQOq68/I6yc0iAEx+b804KquD915cGNM7hIYNv2K5gdMTjC00U2+Pc3vRqftpM4bASjq0wIq51MXZcd2cESH4nfSj+HUY8EY3ouS/z4mK5H7BTJMM85+hYOja0EVAdzY46ujw0AuQ4gOLvbEGRDTP2PZERP/GDKHY3yhxV/vCOYn19EhYZ+n85rohMbLMc3zRYXdSANGreyOawEY11o9yEIUsNyD3QjIVb3Xcr2xsFFlIbQBXhX4Wlktl41V+PCBG+z8wCjBqz2IL7UWxoDSILd1KREM0TWvrBQmA1nlZVPIap0BAkClLJRyKy2WWZXRUPZ9G6gVbIXON/iTL2Up7T4RWUlb0awVDuNQc21l3pRcQ93oWhkBKIsV0uQll1tRLHA6TgTxICoLZsPL8ocqifs3GpcCSfJlKViahCoLqUVuSc57lKNzyK/MwNQilxSILwLFcL3PrphG/NVgESZZwbd8jdo+/ocluJO80WJLnNEH0yyNlbaxAtZKFWQ0M0I/yFyYz1Aqk9xqjMig4JanwQiBVmEa42VjZDJNVlZo3dRWquoOle/QFs1yjq1FcldVSSo6pPSeQMmDZD7+520EvmsyNDnFyQKDjuX2pozhPDTQ3miESqxLuRZVLoiNIpSdNOIOdyUNFcjL2B3HmU2STDtCViyFNxebpU2CXAEvHiTRvhbj7o283kmyLN/Axe4F+xtC89I0'
SOURCE_FILE_SHA256 = {'official/LIBAD-main/models/feature_fusion.py': 'd18c0329c2e7b8c04505accfeb34b6031690bc6ceba34d0308daf9960b388f05', 'official/LIBAD-main/utils/feature_utils.py': '71b96cf4e91a7bace2b10468cb9dd65788c9e91d273455c8805ca005434e6f02'}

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
    p.add_argument('--output',type=Path,default=Path('D:/LIBAD_FromScratch/outputs/cfm30_v1'))
    p.add_argument('--budgets',nargs='+',choices=['libad300','equal50'],default=['libad300','equal50'])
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
    source=zlib.decompress(base64.b64decode(BUNDLED_SOURCE)).decode('utf-8')
    if hashlib.sha256(source.encode()).hexdigest()!=BUNDLED_SHA256:raise ValueError('Bundled CFM source SHA mismatch')
    identity=dict(version=VERSION,script_sha256=sha(__file__),primary_plan_sha256=sha(run/'plan.json'),
        splits_sha256=sha(run/'splits.json'),primary_receipt_sha256=sha(run/'suite_complete.json'),
        budgets=a.budgets,seed=seed,source_file_sha256=SOURCE_FILE_SHA256,
        backbone='shared raw DINOv3-S/16 tokens40x32x384; cache FP16 -> training FP32',
        mapping='official LIBAD small bidirectional 3-layer MLP; normalized Euclidean discrepancy; product',
        postprocess='A/B max at patch grid; bilinear640x512; Gaussian sigma4; spatial maximum',
        libad300='LIBAD default budget:AdamW lr0.0003 wd0.00001;300 updates;batch16;fixed declared train-key order;final update',
        equal50='AdamW and cosine schedule from primary protocol;50 epochs;batch8;final epoch',
        feature_normalization='raw cached features; L2 only inside CFM discrepancy; no split-fitted input normalization',
        calibration='normalVAL q95 linear; alarm>=threshold; no TEST-selected checkpoint or budget',
        original_paper_difference='RGB+3D encoders replaced with shared VIS+X-ray DINO; official LIBAD adapter; not original CFM reproduction')
    if out.exists() and any(out.iterdir()):
        if not a.resume or not (out/'protocol.json').is_file() or read(out/'protocol.json')!=identity:raise ValueError('Existing output requires identical inputs and --resume')
    else:out.mkdir(parents=True,exist_ok=True)
    dump(out/'protocol.json',identity)
    if (out/'complete.json').exists():checked(out);print('ALREADY COMPLETE',out);return
    (out/'CFM_ADAPTER_SOURCE.py').write_text(source,encoding='utf-8')
    (out/'LICENSE.LIBAD').write_text(zlib.decompress(base64.b64decode(BUNDLED_LICENSE)).decode('utf-8'),encoding='utf-8')
    if cache_hashes(plan['paths'])!=plan['cache_sha256']:raise ValueError('Feature cache hash mismatch')
    pool=FeaturePool(plan['paths']);c.configure(seed,True)
    ns=dict(torch=torch,nn=nn,F=F)
    exec(compile(source,'CFM_ADAPTER_SOURCE.py','exec'),ns)
    Block=ns['CrossModalFeatureMappingBlock']
    def build():
        c.configure(seed,True)
        return Block(vis_dim=384,xray_dim=384,model_size='small',eps=1e-6).cuda().float()
    def batch(arr,ids):
        tensors={m:torch.from_numpy(np.asarray(arr[m][ids],dtype=np.float32).copy()).cuda() for m in ['vis_a','vis_b','xray_l']}
        if any(not bool(torch.isfinite(t).all()) for t in tensors.values()):raise ValueError('Nonfinite tokens')
        return torch.cat([tensors['vis_a'],tensors['vis_b']],0),torch.cat([tensors['xray_l'],tensors['xray_l']],0)
    @torch.inference_mode()
    def score(model,arr):
        model.eval();values=[]
        for start in range(0,len(arr['vis_a']),2):
            ids=list(range(start,min(start+2,len(arr['vis_a']))));vis,xray=batch(arr,ids)
            response=model.score(vis,xray)['anomaly_score']
            combined=ns['combine_side_patch_values'](response,len(ids),'max')
            maps=ns['patch_values_to_maps'](combined,(40,32),(640,512))
            maps=ns['gaussian_blur_score_maps'](maps,4.)
            values.extend(maps.flatten(1).max(1).values.cpu().double().tolist())
        return ev.finite(values,len(arr['vis_a']))
    fit_folders={}
    for split in splits:
        validate_split(split,pool);keys=pool.split(split,head=True)
        tr,va=pool.view(keys['train']),pool.view(keys['val'])
        for budget in a.budgets:
            tag=split['id']+'__'+budget;folder=out/'fits'/tag
            if (folder/'complete.json').exists():
                checked(folder);fit_folders[tag]=folder;print('VERIFIED FIT',tag,flush=True);continue
            if folder.exists():raise ValueError('Incomplete fit preserved. Inspect or choose new output: '+str(folder))
            folder.mkdir(parents=True);model=build()
            torch.save(model.state_dict(),folder/'initial.pt')
            bs=16 if budget=='libad300' else int(proto['batch_size'])
            lr=.0003 if budget=='libad300' else float(proto['lr_start'])
            wd=.00001 if budget=='libad300' else float(proto['weight_decay'])
            opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd,foreach=False)
            history=[];updates=0;started=time.perf_counter();n=len(keys['train'])
            epochs=50 if budget=='equal50' else 10000
            print('START FIT',tag,'parameters',sum(t.numel() for t in model.parameters()),flush=True)
            for epoch in range(1,epochs+1):
                order=np.arange(n) if budget=='libad300' else np.random.default_rng(seed+epoch).permutation(n)
                if budget=='equal50':
                    import math
                    lr=float(proto['lr_end'])+(float(proto['lr_start'])-float(proto['lr_end']))*(1+math.cos(math.pi*(epoch-1)/49))/2
                    for g in opt.param_groups:g['lr']=lr
                total=0.;seen=0;model.train()
                for start in range(0,n,bs):
                    ids=order[start:start+bs].tolist();vis,xray=batch(tr,ids)
                    loss=model(vis,xray)
                    if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite CFM loss')
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if not bool(torch.stack([torch.isfinite(t.grad).all() for t in model.parameters() if t.grad is not None]).all()):raise ValueError('Nonfinite CFM gradient')
                    opt.step();updates+=1;total+=float(loss.detach())*len(ids);seen+=len(ids)
                    if budget=='libad300' and updates==300:break
                history.append(dict(epoch=epoch,updates=updates,lr=lr,train_loss=total/seen,entities_seen=seen))
                table(folder/'history.csv',history)
                print('FIT',tag,'epoch',epoch,'updates',updates,'loss',total/seen,flush=True)
                if budget=='libad300' and updates==300:break
            val=score(model,va)
            torch.save(dict(model=model.state_dict(),budget=budget,seed=seed,updates=updates),folder/'last.pt')
            np.save(folder/'val.npy',val);dump(folder/'val_keys.json',keys['val'])
            threshold=float(np.quantile(val,.95,method='linear'))
            dump(folder/'calibration.json',dict(threshold=threshold,normal_val_n=len(val),quantile=.95,alarm_rule='>=',test_scored=False))
            del model,opt;gc.collect();torch.cuda.empty_cache()
            model=build();model.load_state_dict(torch.load(folder/'last.pt',map_location='cpu',weights_only=True)['model'],strict=True)
            reloaded=score(model,va);delta=float(np.max(np.abs(reloaded-val)))
            dump(folder/'val_reload.json',dict(max_abs=delta,tolerance=proto['val_reload_tolerance'],passed=delta<=proto['val_reload_tolerance']))
            if delta>proto['val_reload_tolerance']:raise ValueError('CFM VAL reload failed')
            dump(folder/'fit_info.json',dict(seconds=time.perf_counter()-started,updates=updates,train_n=n,val_n=len(val),test_scored=False))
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
            if float(np.max(np.abs(val-expected_val)))>proto['val_reload_tolerance']:raise ValueError('CFM calibration reload differs before TEST')
            score_dir=out/'scores'/tag
            if (score_dir/'complete.json').exists():
                checked(score_dir);v=np.load(score_dir/'test.npy',allow_pickle=False)
                if read(score_dir/'keys.json')!=test_keys:raise ValueError('Saved score order differs')
            else:
                if score_dir.exists():raise ValueError('Incomplete TEST stage preserved: '+str(score_dir))
                score_dir.mkdir(parents=True);v=score(model,pool.view(test_keys));np.save(score_dir/'test.npy',v);dump(score_dir/'keys.json',test_keys)
                threshold=read(folder/'calibration.json')['threshold']
                table(score_dir/'entity_scores.csv',[dict(sample_key=k,label=int(labels[i]),score=float(v[i]),threshold=threshold,alarm=bool(v[i]>=threshold)) for i,k in enumerate(test_keys)])
                seal(score_dir)
            methods.append(('CFM-LIBAD-'+budget,v,read(folder/'calibration.json')['threshold']))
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
            method='CFM-LIBAD-'+budget
            for reference in ['DA-Core','MCPF-AD']:
                deltas.append(dict(partition=split['id'],method=method,reference=reference,
                    **{metric:100*(group[method][metric]-group[reference][metric]) for metric in ev.METRICS}))
    table(out/'paired_differences_pp.csv',deltas)
    seal(out);print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
