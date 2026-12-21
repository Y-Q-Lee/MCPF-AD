"""Server-only LIBAD baselines and conditional-on-fitted-model uncertainty.
No downloads. Does not modify the frozen project or historical run.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def dump(p,x):
    Path(p).write_text(json.dumps(x,indent=2),encoding='utf-8')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def table(p,rs):
    if not rs:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
        w.writeheader();w.writerows(rs)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('D:/LIBAD_FromScratch/libad-complementary'))
    p.add_argument('--run-root',type=Path,default=Path('D:/LIBAD_FromScratch/outputs/complementary30_fix2'))
    p.add_argument('--stage',choices=['statistics','baselines'],required=True)
    p.add_argument('--partitions',default='h7345,f1_00,f2_00')
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--seed',type=int,default=20261203)
    p.add_argument('--server-run',action='store_true',required=True)
    a=p.parse_args()
    for k in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','PYTHONDONTWRITEBYTECODE']:os.environ[k]='1'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';sys.dont_write_bytecode=True
    import numpy as np
    from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve
    sys.path.insert(0,str(a.project_root/'src'))
    from libad_complementary import evaluation as ev, dacore as d
    from libad_complementary.data import FeaturePool
    root=a.run_root; plan=read(root/'plan.json');splits=read(root/'splits.json')
    if not (root/'suite_complete.json').is_file():raise FileNotFoundError('Main suite incomplete')
    for rel in ['src/libad_complementary/evaluation.py','src/libad_complementary/data.py',
                'src/libad_complementary/dacore.py','vendor/memory_bank.py','vendor/decision_fusion.py']:
        if sha(a.project_root/rel)!=plan['source_hashes'].get(rel):raise ValueError('Frozen source mismatch '+rel)
    out=root.parent/('evidence_'+a.stage+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir();dump(out/'incomplete.json',{'status':'incomplete'})
    dump(out/'protocol.json',dict(stage=a.stage,seed=a.seed,script_sha256=sha(__file__),
      partitions=a.partitions,bootstrap=a.bootstrap,training_anomalies=False,
      notes=['No independent external validation claim from LIBAD repeated splits.',
      'Bootstrap resamples unique entities jointly across partitions; fitted models and thresholds fixed.',
      'Intervals are conditional on existing fits, not training/calibration/batch uncertainty.',
      'External baselines are DINOv3 feature adaptations, not original-paper reproduction.',
      'Three prespecified partitions are a budgeted baseline screen, not a 30-partition main result.']))
    if a.stage=='statistics':
        if a.bootstrap<200:raise ValueError('Use >=200 bootstrap draws')
        draws=[]; classrows=[]; universe={};sources=[]
        for s in splits:
            rid=f"{s['id']}__real__t{plan['protocol']['train_seed']}";sf=root/'scores'/rid
            rec=read(sf/'test_records.json');cal=read(root/'calibrations'/(rid+'.json'))
            ds=np.load(sf/'dacore.npy',allow_pickle=False);xs=np.load(sf/'xvis.npy',allow_pickle=False)
            if len(rec)!=492 or len({r['sample_key'] for r in rec})!=492:raise ValueError('Invalid TEST membership')
            if set(r['sample_key'] for r in rec)!=set(s['test']):raise ValueError('Mismatched split')
            for f in [sf/'dacore.npy',sf/'xvis.npy',sf/'test_records.json',root/'calibrations'/(rid+'.json')]:sources.append({'path':str(f),'sha256':sha(f)})
            values=ev.combine(ds,xs,cal);y=np.array([r['source']=='anomaly' for r in rec],int)
            keys=[r['sample_key'] for r in rec]
            for r in rec:
                k=r['sample_key'];meta=(r['source'],r['class_name'])
                if k in universe and universe[k]!=meta:raise ValueError('Entity metadata mismatch')
                universe[k]=meta
            bf=root/'fits'/(s['id']+'__bank');hf=root/'fits'/rid
            dk=read(bf/'val_keys.json');xk=read(hf/'val_keys.json')
            if set(dk)!=set(xk) or len(dk)!=55:raise ValueError('Normal calibration keys differ: '+rid)
            dm=dict(zip(dk,np.load(bf/'val.npy',allow_pickle=False)))
            xm=dict(zip(xk,np.load(hf/'val.npy',allow_pickle=False)))
            vk=sorted(dm);vd=np.asarray([dm[k] for k in vk]);vx=np.asarray([xm[k] for k in vk])
            draws.append((s['id'],rec,keys,y,values,cal,ds,xs,vd,vx))
            for m in ['dacore','robust_mean']:
                alarm=values[m]>=cal['thresholds'][m]; recalls=[]
                for cls in sorted({r['class_name'] for r in rec if r['source']=='anomaly'}):
                    ix=np.array([r['source']=='anomaly' and r['class_name']==cls for r in rec]);v=float(alarm[ix].mean());recalls.append(v)
                    classrows.append(dict(partition=s['id'],method=m,class_name=cls,n=int(ix.sum()),recall=v))
                classrows.append(dict(partition=s['id'],method=m,class_name='MACRO',n=len(recalls),recall=float(np.mean(recalls))))
        table(out/'class_macro_recall.csv',classrows);dump(out/'input_hashes.json',sources)
        u=sorted(universe); loc={k:i for i,k in enumerate(u)}
        # Preserve normal/anomaly sampling counts, not defect-class counts.
        groups=[[loc[k] for k in u if universe[k][0]==source] for source in ['normal','anomaly']]
        prepared=[]
        for sid,rec,keys,y,vs,cal,testd,testx,vald,valx in draws:
            prepared.append((sid,y,np.array([loc[k] for k in keys]),
                [(m,vs[m],cal['thresholds'][m],np.argsort(-vs[m],kind='stable')) for m in ['dacore','robust_mean']],
                testd,testx,vald,valx))
        def fast(y,score,threshold,order,w):
            yy=y[order];ss=score[order];ww=w[order];ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
            tp=np.cumsum(ww*yy)[ends];fp=np.cumsum(ww*(1-yy))[ends];pos=tp[-1];neg=fp[-1]
            if pos<=0 or neg<=0:raise ValueError('Degenerate bootstrap draw')
            tpr=tp/pos;fpr=fp/neg;precision=tp/np.maximum(tp+fp,1e-300)
            auc=np.sum(np.diff(np.r_[0.,fpr])*(np.r_[0.,tpr][:-1]+tpr)/2)
            ap=np.sum(np.diff(np.r_[0.,tpr])*precision)
            alarm=score>=threshold
            return np.array([auc,ap,fpr[np.flatnonzero(tpr>=.95)[0]],np.sum(w*alarm*y)/pos,np.sum(w*alarm*(1-y))/neg])
        # Verify the weighted implementation against the frozen metric API.
        names=['auroc','ap','fpr95','fixed_recall','fixed_fpr'];points=[]
        for sid,y,ix,ms,td,tx,vd,vx in prepared:
            vv=[]
            for m,sc,th,order in ms:
                v=fast(y,sc,th,order,np.ones(len(y)));want=ev.metrics(y,sc,th)
                if not np.allclose(v,[want[k] for k in names],atol=1e-12,rtol=0):raise ValueError('Metric parity failed')
                vv.append(v)
            points.append(vv[1]-vv[0])
        def robust_cal(v):
            med=float(np.median(v));q=np.quantile(v,[.25,.75]);scale=max(1.4826*float(np.median(np.abs(v-med))),float(q[1]-q[0])/1.349)
            if scale<=1e-12:scale=float(np.std(v,ddof=0))
            if scale<=1e-12:scale=1.
            return med,scale
        for sid,y,ix,ms,td,tx,vd,vx in prepared:
            md,sd=robust_cal(vd);mx,sx=robust_cal(vx)
            rec_cal=next(x[5] for x in draws if x[0]==sid)
            z=((vd-md)/sd+(vx-mx)/sx)/2
            if abs(md-rec_cal['d']['center'])>1e-10 or abs(sd-rec_cal['d']['scale'])>1e-10 or abs(mx-rec_cal['x']['center'])>1e-10 or abs(sx-rec_cal['x']['scale'])>1e-10 or abs(float(np.quantile(z,.95,method='linear'))-rec_cal['thresholds']['robust_mean'])>1e-10:
                raise ValueError('Normal-VAL calibration reconstruction mismatch: '+sid)
        rng=np.random.default_rng(a.seed);boot=[];joint_boot=[]
        for b in range(a.bootstrap):
            w=np.zeros(len(u),dtype=float)
            for g in groups:w[g]=rng.multinomial(len(g),np.full(len(g),1/len(g)))
            ds=[]
            for sid,y,ix,ms,td,tx,vd,vx in prepared:
                v=[fast(y,sc,th,order,w[ix]) for m,sc,th,order in ms];ds.append(v[1]-v[0])
            mean=np.mean(ds,axis=0);boot.append(mean)
            joint=[]
            for sid,y,ix,ms,td,tx,vd,vx in prepared:
                ci=rng.integers(0,len(vd),size=len(vd));bd,bscale=robust_cal(vd[ci]);bx,xscale=robust_cal(vx[ci])
                zval=((vd[ci]-bd)/bscale+(vx[ci]-bx)/xscale)/2
                ztest=((tx-bx)/xscale+(td-bd)/bscale)/2
                thd=float(np.quantile(vd[ci],.95,method='linear'));thm=float(np.quantile(zval,.95,method='linear'))
                od=np.argsort(-td,kind='stable');om=np.argsort(-ztest,kind='stable')
                vdeltas=fast(y,td,thd,od,w[ix]);vmd=fast(y,ztest,thm,om,w[ix]);joint.append(vmd-vdeltas)
            joint_boot.append(np.mean(joint,axis=0))
            if (b+1)%100==0:print('Bootstrap',b+1,'/',a.bootstrap,flush=True)
        boot=np.array(boot);point=np.mean(points,axis=0)
        table(out/'paired_partition_deltas.csv',[dict(partition=prepared[j][0],metric=k,
            delta_mcpf_minus_dacore_pp=float(points[j][i]*100))
            for j in range(len(prepared)) for i,k in enumerate(names)])
        table(out/'paired_entity_bootstrap_ci.csv',[dict(metric=k,delta_mcpf_minus_dacore_pp=float(point[i]*100),
            lower95_pp=float(np.quantile(boot[:,i],.025)*100),upper95_pp=float(np.quantile(boot[:,i],.975)*100),
            n_unique_entities=len(u),n_partitions=len(prepared),draws=a.bootstrap,
            scope='shared_entity_stratified_bootstrap_conditional_on_frozen_fits_and_thresholds') for i,k in enumerate(names)])
        joint_boot=np.asarray(joint_boot)
        table(out/'paired_entity_and_calibration_bootstrap_ci.csv',[dict(metric=k,delta_mcpf_minus_dacore_pp=float(point[i]*100),
            lower95_pp=float(np.quantile(joint_boot[:,i],.025)*100),upper95_pp=float(np.quantile(joint_boot[:,i],.975)*100),
            n_unique_entities=len(u),n_partitions=len(prepared),draws=a.bootstrap,
            scope='shared_entity_and_normal_VAL_resampling_conditional_on_fitted_models') for i,k in enumerate(names)])
        np.save(out/'bootstrap_delta_fraction.npy',boot)
    else:
        import torch
        import joblib
        from sklearn.covariance import LedoitWolf
        from libad_complementary.conditional import configure
        configure(plan['protocol']['bank_seed'],True);pool=FeaturePool(plan['paths'])
        chosen=a.partitions.split(',')
        if not set(chosen)<=set(s['id'] for s in splits):raise ValueError('Unknown partition')
        allmetrics=[]
        for split in [s for s in splits if s['id'] in chosen]:
            folder=out/split['id'];folder.mkdir();arr={k:pool.view(split[k]) for k in ['train','val','test']}
            y=np.array([pool.records[k]['source']=='anomaly' for k in split['test']],int)
            for mode in ['fps_memory','padim64']:
                target=folder/mode;target.mkdir();evidence={k:[] for k in arr}
                for group,mods in [('vis',['vis_a','vis_b']),('xray_l',['xray_l'])]:
                    if mode=='fps_memory':
                        cfg=d.bank_config();cfg['coreset_selection_method']='fps';bank=d.upstream('memory_bank').PatchMemoryBank(**cfg)
                        for st in range(0,len(split['train']),2):
                            ids=list(range(st,min(st+2,len(split['train']))));bank.add_tokens(torch.cat([d.raw(arr['train'],ids,m,'cpu') for m in mods],0))
                        bank.fit();bank.save(target/(group+'_bank.pt'))
                        for part in arr:evidence[part].append(d.bank_score(bank,arr[part],group))
                        del bank
                    else:
                        # PaDiM-style full per-position covariance; 64 fixed DINO channels.
                        # Channels selected independently of TEST; no pixel alignment claim.
                        channels=np.sort(np.random.default_rng(a.seed).choice(384,64,replace=False));np.save(target/(group+'_channels.npy'),channels)
                        train=np.concatenate([np.asarray(arr['train'][m][:],dtype=np.float32)[:,:,channels] for m in mods])
                        mean=train.mean(0);precision=np.stack([LedoitWolf().fit(train[:,j,:]).precision_ for j in range(1280)])
                        np.savez(target/(group+'_gaussian.npz'),mean=mean,precision=precision)
                        for part in arr:
                            scores=[]
                            for st in range(0,len(split[part]),2):
                                side=[]
                                for m in mods:
                                    v=np.asarray(arr[part][m][list(range(st,min(st+2,len(split[part]))))],dtype=np.float64)[:,:,channels]-mean
                                    distance=np.sqrt(np.maximum(np.einsum('bpi,pij,bpj->bp',v,precision,v,optimize=True),0))
                                    side.append(distance.max(1))
                                scores.extend(np.max(side,axis=0))
                            evidence[part].append(np.asarray(scores))
                        del train,precision
                    import gc;gc.collect();torch.cuda.empty_cache()
                Fusion=d.upstream('decision_fusion').DecisionFusionCalibrator
                f=Fusion(nu=.5,max_iter=1000,random_state=0,invert_score=False,fit_pixel=False)
                f.add_image_scores(np.column_stack(evidence['train']));f.fit();joblib.dump(f.image_fuser,target/'fuser.joblib')
                vals={k:f.image_fuser.score_samples(np.column_stack(v)).astype(np.float32).astype(np.float64) for k,v in evidence.items()}
                threshold=float(np.quantile(vals['val'],.95,method='linear'))
                for k,v in vals.items():np.save(target/(k+'_scores.npy'),v)
                dump(target/'keys.json',{k:split[k] for k in arr});dump(target/'threshold.json',dict(value=threshold,source='normalVAL_only'))
                allmetrics.append(dict(partition=split['id'],method=mode,**ev.metrics(y,vals['test'],threshold)))
                table(out/'baseline_metrics.csv',allmetrics);print('Baseline complete',split['id'],mode,flush=True)
    dump(out/'complete.json',dict(status='complete',stage=a.stage,training_anomalies=False,
         claims='dataset_inference_or_adapted_baseline_not_independent_external_validation'))
    (out/'incomplete.json').unlink();print('COMPLETE:',out,flush=True)

if __name__=='__main__':main()
