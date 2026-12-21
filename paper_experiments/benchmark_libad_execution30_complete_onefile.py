"""Server-only frozen DA-Core/MCPF-AD paired 30-partition cost benchmark; no training.
Keep this file in D:/LIBAD_FromScratch/scripts, outside the frozen project.
Each method/repeat runs in a fresh sequential subprocess.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from datetime import datetime


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def table(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def gpu_snapshot():
    p = subprocess.run(['nvidia-smi', '--query-gpu=name,temperature.gpu,utilization.gpu,power.draw,memory.used',
                        '--format=csv'], capture_output=True, text=True, check=True)
    return p.stdout


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path('D:/LIBAD_FromScratch/libad-complementary'))
    p.add_argument('--run-root', type=Path, default=Path('D:/LIBAD_FromScratch/outputs/complementary30_fix2'))
    p.add_argument('--dataset-root', type=Path, default=Path('D:/ElectrodeResearch/LIBAD'))
    p.add_argument('--weights-dir', type=Path, default=Path('D:/ElectrodeResearch/weights/dinov3_vits16'))
    p.add_argument('--output-parent', type=Path, default=Path('D:/LIBAD_FromScratch/outputs'))
    p.add_argument('--partition', default='h7345')
    p.add_argument('--partitions', default=None, help='all or comma-separated IDs; enables paired multi-partition queue')
    p.add_argument('--output', type=Path, help='Explicit multi-partition output for verified resume')
    p.add_argument('--reuse-output', type=Path, help='Read-only prior queue; reuse only hash-verified workers')
    p.add_argument('--diagnosis-dir', type=Path, default=Path('D:/LIBAD_FromScratch/outputs/cost30_q33_diagnosis_v2'))
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--warmup-batches', type=int, default=3)
    p.add_argument('--server-run', action='store_true', required=True)
    p.add_argument('--worker', choices=['dacore', 'mcpf'], help=argparse.SUPPRESS)
    p.add_argument('--execution', choices=['historical', 'resident'], default='historical', help=argparse.SUPPRESS)
    p.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--repeat-index', type=int, default=0, help=argparse.SUPPRESS)
    return p


def worker(a):
    import gc
    import numpy as np
    import torch
    import joblib
    import torch.nn.functional as F
    import tifffile
    from torchvision.transforms import v2
    sys.path.insert(0, str(a.project_root / 'src'))
    from libad_complementary import conditional as c, dacore as d
    from libad_complementary.data import FeaturePool
    from libad_complementary.extraction import local_teacher, image_path
    from libad_complementary.artifacts import environment

    out = a.worker_output
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'incomplete.json', dict(status='incomplete', method=a.worker))
    root = a.run_root
    plan = read(root / 'plan.json')
    for rel in ['src/libad_complementary/conditional.py', 'src/libad_complementary/dacore.py',
                'src/libad_complementary/data.py', 'src/libad_complementary/evaluation.py',
                'src/libad_complementary/extraction.py', 'vendor/memory_bank.py',
                'vendor/decision_fusion.py', 'vendor/feature_extractor.py']:
        if sha(a.project_root / rel) != plan['source_hashes'].get(rel):
            raise ValueError('Frozen source mismatch: ' + rel)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA server required; no CPU fallback.')
    c.configure(plan['protocol']['train_seed'], True)
    dump(out / 'environment.json', dict(environment=environment(), gpu_start=gpu_snapshot()))
    pool = FeaturePool(plan['paths'])
    split = next(s for s in read(root / 'splits.json') if s['id'] == a.partition)
    seed = plan['protocol']['train_seed']
    rid = f'{a.partition}__real__t{seed}'
    bankdir, headdir = root / 'fits' / (a.partition + '__bank'), root / 'fits' / rid
    cal = read(root / 'calibrations' / (rid + '.json'))
    keys = split['test']
    if len(keys) != 492 or len(set(keys)) != 492:
        raise ValueError('Expected 492 unique test entities.')
    records = [pool.records[k] for k in keys]
    valkeys = pool.split(split, head=True)['val']
    warm_records = [pool.records[k] for k in valkeys[:2]]
    for r in records + warm_records:
        for suffix in ['A', 'B', 'L']:
            image_path(a.dataset_root, r, suffix)
    provenance = plan['extractor_provenance']['normal']
    for filename, field in [('model.safetensors', 'model_sha256'),
                            ('config.json', 'weight_config_sha256'),
                            ('preprocessor_config.json', 'processor_sha256')]:
        if provenance.get(field) and sha(a.weights_dir / filename) != provenance[field]:
            raise ValueError('Local teacher file mismatch: ' + filename)
    required = [bankdir / n for n in ['vis_bank.pt', 'xray_l_bank.pt', 'fuser.joblib']]
    if a.worker == 'mcpf':
        required += [headdir / n for n in ['last.pt', 'stats.npz']]
    receipts = {}
    for p in required:
        receipts[str(p)] = sha(p)
        if read(p.parent / 'complete.json').get('files', {}).get(p.name) != receipts[str(p)]:
            raise ValueError('Fitted artifact mismatch: ' + str(p))

    # Same preprocessing/CPU FP16 feature handoff as the accepted cost script.
    # DA-Core workers do not load the conditional head or its statistics.
    teacher = local_teacher(a.weights_dir)
    Bank = d.upstream('memory_bank').PatchMemoryBank
    banks = {}
    for name in ['vis', 'xray_l']:
        bank = Bank(**d.bank_config())
        bank.load(bankdir / (name + '_bank.pt'))
        banks[name] = bank
    fuser = joblib.load(bankdir / 'fuser.joblib')
    head, stats = None, None
    if a.worker == 'mcpf':
        head = c.Cross().cuda()
        head.load_state_dict(torch.load(headdir / 'last.pt', map_location='cpu', weights_only=True)['model'])
        head.eval()
        stats = c.load_stats(headdir)
    gpu_stats = {k:torch.as_tensor(v, device='cuda').reshape(1,1,384) for k,v in stats.items()} if stats is not None and a.execution == 'resident' else None
    resize = v2.Resize((640, 512), interpolation=v2.InterpolationMode.BICUBIC, antialias=False)

    def extract(rs):
        raw = {m: [tifffile.imread(image_path(a.dataset_root, r, suffix)) for r in rs]
               for m, suffix in [('vis_a', 'A'), ('vis_b', 'B'), ('xray_l', 'L')]}
        inputs = {}
        for m, images in raw.items():
            xs = []
            for im in images:
                im = im.astype(np.float32)
                if im.ndim != 2 or not np.isfinite(im).all():
                    raise ValueError('Expected finite grayscale TIFF.')
                if m != 'xray_l':
                    im = im / 255.
                xs.append(resize(torch.from_numpy(im).unsqueeze(0)))
            inputs[m] = torch.stack(xs)
        with torch.inference_mode():
            if a.execution == 'resident':
                return {m: teacher(v).float().half() for m,v in inputs.items()}
            return {m: teacher(v).float().cpu().numpy().astype(np.float16) for m, v in inputs.items()}

    def detect(arr):
        ids = list(range(len(arr['vis_a'])))
        def raw(m):
            return arr[m].float() if a.execution == 'resident' else d.raw(arr, ids, m)
        with torch.inference_mode():
            av = banks['vis'].score_tokens_batch(raw('vis_a'), (40, 32))
            bv = banks['vis'].score_tokens_batch(raw('vis_b'), (40, 32))
            vv = banks['vis'].image_score_from_map(torch.maximum(av['score_map'], bv['score_map']))
            ll = banks['xray_l'].score_tokens_batch(raw('xray_l'), (40, 32))['image_score']
            dd = fuser.score_samples(np.column_stack([vv.cpu().numpy(), ll.cpu().numpy()])).astype(np.float32).astype(np.float64)
            if a.worker == 'dacore':
                return dd, dd, dd >= cal['thresholds']['dacore']
            if a.execution == 'resident':
                z = {}
                for m in ['vis_a','vis_b','xray_l']:
                    g = 'vis' if m.startswith('vis') else 'x'
                    v = (arr[m].float()-gpu_stats[g+'_mean'])/gpu_stats[g+'_std']
                    z[m] = v.transpose(1,2).contiguous().reshape(len(ids),384,40,32)
                x, target = c.inputs(z)
                error = c.discrepancy(head(x), target)
                xx = error.flatten(2).topk(1,dim=-1).values.mean(-1).max(1).values.cpu().double().numpy()
            else:
                xx, _ = c.score(head, arr, stats, batch_size=8)
            z = ((dd-cal['d']['center'])/cal['d']['scale'] + (xx-cal['x']['center'])/cal['x']['scale'])/2
            return dd, z, z >= cal['thresholds']['robust_mean']

    def full_pass():
        ds, scores, alarms = [], [], []
        for start in range(0, len(records), 2):
            dd, z, alarm = detect(extract(records[start:start+2]))
            ds.extend(dd); scores.extend(z); alarms.extend(alarm)
        return np.asarray(ds), np.asarray(scores), np.asarray(alarms)

    checks = []
    def near(name, actual, expected, atol=1e-5, rtol=1e-6, required=True):
        actual, expected = np.asarray(actual), np.asarray(expected)
        if actual.shape != expected.shape or not actual.size or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError('Invalid comparison arrays: ' + name)
        diff = np.abs(actual.astype(np.float64)-expected.astype(np.float64))
        passed = bool(np.all(diff <= atol+rtol*np.abs(expected)))
        checks.append(dict(check=name, max_abs=float(diff.max()), atol=atol, rtol=rtol, passed=passed))
        table(out / 'reproduction_checks.csv', checks)
        if required and not passed:
            raise ValueError('Historical score/feature reproduction failed: ' + name)

    features = extract(warm_records)
    warm_expected = pool.view(valkeys[:2])
    for m in features:
        v = features[m].cpu().numpy() if a.execution == 'resident' else features[m]
        near('warm_features/' + m, v, np.asarray(warm_expected[m], dtype=np.float16), 0., 0., required=False)
    del features, warm_expected
    for _ in range(a.warmup_batches):
        detect(extract(warm_records))
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    # No progress I/O, per-stage synchronization, or NVSMI polling in this timer.
    begin = time.perf_counter()
    timed_values = full_pass()
    torch.cuda.synchronize()
    seconds = time.perf_counter()-begin
    memory = {}
    # Separate full pass for memory; models remain resident. Allocated includes
    # resident parameters/banks, and excludes unrelated processes/driver memory.
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    memory['resident_allocated_mib'] = torch.cuda.memory_allocated()/2**20
    memory['resident_reserved_mib'] = torch.cuda.memory_reserved()/2**20
    torch.cuda.reset_peak_memory_stats()
    memory_values = full_pass()
    torch.cuda.synchronize()
    memory['peak_allocated_mib'] = torch.cuda.max_memory_allocated()/2**20
    memory['peak_reserved_mib'] = torch.cuda.max_memory_reserved()/2**20
    memory['incremental_peak_allocated_mib'] = memory['peak_allocated_mib']-memory['resident_allocated_mib']

    sf = root / 'scores' / rid
    saved_keys = [r['sample_key'] for r in read(sf / 'test_records.json')]
    if len(saved_keys) != len(keys) or set(saved_keys) != set(keys):
        raise ValueError('Historical test entity mismatch.')
    dm = dict(zip(saved_keys, np.load(sf / 'dacore.npy', allow_pickle=False)))
    xm = dict(zip(saved_keys, np.load(sf / 'xvis.npy', allow_pickle=False)))
    ref_d = np.array([dm[k] for k in keys])
    ref_x = np.array([xm[k] for k in keys])
    reference = ref_d if a.worker == 'dacore' else ((ref_d-cal['d']['center'])/cal['d']['scale'] + (ref_x-cal['x']['center'])/cal['x']['scale'])/2
    threshold = cal['thresholds']['dacore' if a.worker == 'dacore' else 'robust_mean']
    for label, (ds, scores, alarms) in [('timing_pass', timed_values), ('memory_pass', memory_values)]:
        table(out / (label + '_entity_outputs.csv'), [dict(sample_key=k, dacore_score=float(dd), score=float(s), alarm=int(b))
              for k, dd, s, b in zip(keys, ds, scores, alarms)])
        # Frozen raw-score reproduction is reported, not a queue gate: the
        # current TEST batching can differ from its historical feature-cache
        # batch context (as diagnosed for Q33). Both execution variants below
        # still receive the same raw entities, batch order, and preprocessing.
        near(label + '/dacore_score', ds, ref_d, required=False)
        near(label + '/final_score', scores, reference, required=False)
        changed = int(np.count_nonzero(alarms != (reference >= threshold)))
        checks.append(dict(check=label + '/exact_alarms', changed_alarms=changed, passed=changed == 0))
        table(out / 'reproduction_checks.csv', checks)
    timed_d, timed_s, timed_a = timed_values
    memory_d, memory_s, memory_a = memory_values
    repeat_check = dict(max_abs_dacore=float(np.max(np.abs(timed_d-memory_d))),
        max_abs_final=float(np.max(np.abs(timed_s-memory_s))),
        changed_dacore_alarms=int(np.count_nonzero((timed_d >= cal['thresholds']['dacore']) !=
                                                   (memory_d >= cal['thresholds']['dacore']))),
        changed_final_alarms=int(np.count_nonzero(timed_a != memory_a)))
    dump(out / 'timing_vs_memory_pass.json', repeat_check)
    for p, h in receipts.items():
        if sha(p) != h:
            raise ValueError('Original fitted artifact changed: ' + p)
    row = dict(method=a.worker+'_'+a.execution, repeat=a.repeat_index, n_entities=492, batch_size=2,
               seconds=seconds, ms_per_entity=seconds*1000/492, entities_per_second=492/seconds, **memory)
    table(out / 'measurement.csv', [row])
    dump(out / 'complete.json', dict(status='complete', measurement=row, fitted_artifact_sha256=receipts,
         script_sha256=sha(__file__), environment_file='environment.json',
         frozen_score_check='reported_not_a_gate', timing_vs_memory_pass=repeat_check))
    (out / 'incomplete.json').unlink()
    print('WORKER COMPLETE:', a.worker, a.repeat_index, json.dumps(row), flush=True)


def multi_partition(a):
    splits=read(a.run_root/'splits.json');plan=read(a.run_root/'plan.json')
    selected=[s['id'] for s in splits] if a.partitions=='all' else [x.strip() for x in a.partitions.split(',')]
    if not selected or len(set(selected))!=len(selected) or not set(selected)<=set(s['id'] for s in splits):
        raise ValueError('Invalid partition selection')
    if a.partitions=='all' and len(selected)!=30:raise ValueError('Expected exactly30 partitions')
    if a.repeats<2 or a.repeats%2 or a.warmup_batches<1:raise ValueError('Even repeats>=2, warmup>=1 required')
    if not (a.run_root/'suite_complete.json').is_file():raise FileNotFoundError('Completed historical suite required')
    diagnosis=read(a.diagnosis_dir/'diagnosis.json')
    if diagnosis.get('status')!='complete' or diagnosis.get('partition')!='h4012' or diagnosis.get('sample_key')!='9_crack/normal/Q33':
        raise ValueError('Expected completed h4012/Q33 diagnostic')
    diagnosis_files=['diagnosis.json','cache_location.json','feature_differences.csv','raw_image_receipts.csv','score_comparison.csv']
    for name in diagnosis_files:
        if not (a.diagnosis_dir/name).is_file():raise FileNotFoundError(a.diagnosis_dir/name)
    print('Q33 diagnostic recorded; benchmark will report frozen-score differences and compare execution paths directly.',flush=True)
    for name in ['model.safetensors','config.json','preprocessor_config.json']:
        if not (a.weights_dir/name).is_file():raise FileNotFoundError(a.weights_dir/name)
    sys.path.insert(0,str(a.project_root/'src'))
    from libad_complementary.data import FeaturePool,validate_split
    from libad_complementary.extraction import image_path
    pool=FeaturePool(plan['paths'],open_arrays=False);barrier=read(a.run_root/'calibration_barrier.json');inputs={}
    # Audit all required artifacts and input paths before launching expensive work.
    for split in [s for s in splits if s['id'] in selected]:
        validate_split(split,pool);rid=f"{split['id']}__real__t{plan['protocol']['train_seed']}"
        for dirname,names in [(split['id']+'__bank',['vis_bank.pt','xray_l_bank.pt','fuser.joblib']),(rid,['last.pt','stats.npz'])]:
            folder=a.run_root/'fits'/dirname;receipt=read(folder/'complete.json')
            if sha(folder/'complete.json')!=barrier['fit_receipts'][dirname]:raise ValueError('Fit receipt changed: '+dirname)
            for name in names:
                path=folder/name;value=sha(path)
                if value!=receipt['files'].get(name):raise ValueError('Fitted artifact changed: '+str(path))
                inputs[str(path)]=value
        calibration=a.run_root/'calibrations'/(rid+'.json')
        if sha(calibration)!=barrier['calibration_sha256'][rid]:raise ValueError('Calibration changed: '+rid)
        inputs[str(calibration)]=sha(calibration)
        score=a.run_root/'scores'/rid;receipt=read(score/'complete.json')
        for name in ['dacore.npy','xvis.npy','test_records.json']:
            path=score/name;value=sha(path)
            if value!=receipt['files'].get(name):raise ValueError('Reference score changed: '+str(path))
            inputs[str(path)]=value
        for key in set(split['test']+pool.split(split,head=True)['val'][:2]):
            for suffix in ['A','B','L']:image_path(a.dataset_root,pool.records[key],suffix)
    out=a.output or a.output_parent/('dacore_mcpf_30_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=True)
    identity=dict(script_sha256=sha(__file__),partitions=selected,repeats=a.repeats,warmup_batches=a.warmup_batches,
        paths={k:str(getattr(a,k).resolve()) for k in ['project_root','run_root','dataset_root','weights_dir']},
        plan_sha256=sha(a.run_root/'plan.json'),splits_sha256=sha(a.run_root/'splits.json'),fitted_and_reference_sha256=inputs,
        weights_sha256={n:sha(a.weights_dir/n) for n in ['model.safetensors','config.json','preprocessor_config.json']})
    reuse_identity=None
    if a.reuse_output:
        if a.reuse_output.resolve()==out.resolve():raise ValueError('Reuse source and new output must differ')
        reuse_identity=read(a.reuse_output/'protocol.json')['identity']
        if reuse_identity.get('script_sha256')!='4f7830b4c9794202e93532fd7981b8d92afa70be3585a67e83ecc85d8567a9b3':
            raise ValueError('Reuse source is not the recorded original benchmark script')
        if {k:v for k,v in reuse_identity.items() if k!='script_sha256'} != {k:v for k,v in identity.items() if k!='script_sha256'}:
            raise ValueError('Original queue inputs, partitions, or repeats differ; cannot reuse workers')
    identity['reuse_output']=str(a.reuse_output.resolve()) if a.reuse_output else None
    identity['reuse_protocol_sha256']=sha(a.reuse_output/'protocol.json') if a.reuse_output else None
    identity['diagnosis_dir']=str(a.diagnosis_dir.resolve())
    identity['diagnosis_file_sha256']={n:sha(a.diagnosis_dir/n) for n in diagnosis_files}
    if (out/'protocol.json').exists():
        if read(out/'protocol.json')['identity']!=identity:raise ValueError('Resume identity mismatch; use fresh output')
    else:
        dump(out/'protocol.json',dict(identity=identity,batch_size=2,entities_per_partition=492,views_per_entity=3,
            time_scope='raw TIFF read + preprocessing + shared teacher + scoring + alarm; excludes model loading,warmup,checks,saving',
            memory_scope='separate full pass; PyTorch peak allocated including resident models; excludes startup peak and driver memory',
            execution=dict(historical='CPU FP16 feature handoff',resident='GPU FP16 feature retention; same quantization; OCSVM on CPU'),
            aggregation='average repeats within each partition; then mean and sample SD across partitions; repeated shared entities are not independent datasets',
            training=False,threshold_selection=False,notes=['Keep other GPU jobs stopped.','OS file cache not flushed.','No batch1 latency or production line throughput claim.',
            'Frozen-score differences are reported; historical and resident paths are paired on identical live inputs.']))
    if (out/'complete.json').exists():
        receipt=read(out/'complete.json')
        for name,value in receipt['artifact_sha256'].items():
            if sha(out/name)!=value:raise ValueError('Changed result: '+name)
        print('Already COMPLETE:',out);return
    dump(out/'incomplete.json',dict(status='incomplete'));print('Output:',out,flush=True);print(gpu_snapshot(),flush=True)
    systems=['dacore_historical','mcpf_historical','dacore_resident','mcpf_resident'];results=[]
    for si,partition in enumerate(selected):
        for rep in range(a.repeats):
            rotation=(si//2)%4;base=systems[rotation:]+systems[:rotation]
            order=base if (si+rep)%2==0 else list(reversed(base))
            for system in order:
                method,execution=system.rsplit('_',1);label=f'{system}_r{rep+1:02d}';folder=out/partition/label
                folder.parent.mkdir(exist_ok=True);checkfile=folder/'queue_verified.json'
                if checkfile.exists():
                    saved=read(checkfile)
                    for name,value in saved['files'].items():
                        if sha(folder/name)!=value:raise ValueError('Changed completed worker: '+str(folder/name))
                    result=read(folder/'complete.json')
                else:
                    if folder.exists():
                        stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                        aside=folder.with_name(folder.name+'.partial_preserved_'+stamp)
                        folder.rename(aside)
                        print('PRESERVED PARTIAL WORKER:',aside,flush=True)
                    previous=a.reuse_output/partition/label if a.reuse_output else None
                    if previous and (previous/'queue_verified.json').is_file():
                        saved=read(previous/'queue_verified.json')
                        for name,value in saved['files'].items():
                            if sha(previous/name)!=value:raise ValueError('Changed completed source worker: '+str(previous/name))
                        result=read(previous/'complete.json')
                        if result.get('status')!='complete' or result.get('script_sha256')!=reuse_identity['script_sha256']:
                            raise ValueError('Invalid previous worker receipt: '+str(previous))
                        if result['measurement']['method']!=system or result['measurement']['repeat']!=rep or result['measurement']['n_entities']!=492:
                            raise ValueError('Previous worker identity mismatch: '+str(previous))
                        import shutil
                        shutil.copytree(previous,folder)
                        dump(folder/'reused_from.json',dict(source=str(previous),source_protocol_sha256=identity['reuse_protocol_sha256'],
                            measurement_scope_unchanged=True,reason='Hash-verified completed worker; timed code unchanged'))
                        dump(checkfile,dict(files={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*')
                            if p.is_file() and p.name!='queue_verified.json'}))
                        result=read(folder/'complete.json')
                        print('REUSED VERIFIED WORKER:',partition,system,rep+1,flush=True)
                    else:
                        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--server-run','--worker',method,'--execution',execution,
                            '--worker-output',str(folder),'--repeat-index',str(rep),'--warmup-batches',str(a.warmup_batches),'--partition',partition]
                        for arg in ['project_root','run_root','dataset_root','weights_dir']:cmd+=['--'+arg.replace('_','-'),str(getattr(a,arg))]
                        print('START',partition,system,rep+1,'/',a.repeats,flush=True)
                        log=folder.parent/(label+'.log')
                        with log.open('w',encoding='utf-8') as f:proc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
                        if proc.returncode:raise RuntimeError('Worker failed; inspect '+str(log))
                        result=read(folder/'complete.json')
                        if result['status']!='complete' or result['script_sha256']!=sha(__file__):raise ValueError('Invalid worker receipt')
                        dump(checkfile,dict(files={str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file()}))
                row=dict(partition=partition,**result['measurement']);results.append(row)
                table(out/'timings_memory_raw.csv',results)
                print('DONE',partition,system,rep+1,'ms/entity=',round(row['ms_per_entity'],3),flush=True)
    per_partition=[];fields=['ms_per_entity','entities_per_second','peak_allocated_mib','peak_reserved_mib','resident_allocated_mib']
    for partition in selected:
        for system in systems:
            rs=[r for r in results if r['partition']==partition and r['method']==system]
            if len(rs)!=a.repeats:raise ValueError('Missing repeat')
            row=dict(partition=partition,method=system,repeats=len(rs))
            for field in fields:
                values=[r[field] for r in rs];row[field+'_mean']=statistics.mean(values);row[field+'_repeat_sd']=statistics.stdev(values)
                if field.startswith('peak'):row[field+'_max']=max(values)
            per_partition.append(row)
    table(out/'per_partition_cost.csv',per_partition);summary=[]
    for system in systems:
        rs=[r for r in per_partition if r['method']==system];row=dict(method=system,n_partitions=len(rs),repeats_per_partition=a.repeats)
        for field in fields:
            values=[r[field+'_mean'] for r in rs];row[field+'_mean']=statistics.mean(values);row[field+'_partition_sd']=statistics.stdev(values) if len(values)>1 else 0
            if field.startswith('peak'):row[field+'_maximum_observed']=max(r[field+'_max'] for r in rs)
        summary.append(row)
    table(out/'table6_cost_comparison30.csv',summary);paired=[]
    for partition in selected:
        for execution in ['historical','resident']:
            dr=next(r for r in per_partition if r['partition']==partition and r['method']=='dacore_'+execution)
            mr=next(r for r in per_partition if r['partition']==partition and r['method']=='mcpf_'+execution)
            paired.append(dict(partition=partition,execution=execution,extra_ms_per_entity=mr['ms_per_entity_mean']-dr['ms_per_entity_mean'],
                extra_time_percent=100*(mr['ms_per_entity_mean']/dr['ms_per_entity_mean']-1),extra_peak_allocated_mib=mr['peak_allocated_mib_mean']-dr['peak_allocated_mib_mean']))
    table(out/'paired_overhead30.csv',paired)
    # Verify the two measured execution paths directly, entity by entity.
    # Historical cache differences remain separately visible in each worker's
    # reproduction_checks.csv and are not hidden by a tolerance change.
    execution_checks=[];frozen_audits=[];pass_checks=[]
    for partition in selected:
        for rep in range(a.repeats):
            for method in ['dacore','mcpf']:
                h=out/partition/f'{method}_historical_r{rep+1:02d}'
                r=out/partition/f'{method}_resident_r{rep+1:02d}'
                for pass_name in ['timing_pass','memory_pass']:
                    files_by_exec=[]
                    for folder in [h,r]:
                        with (folder/f'{pass_name}_entity_outputs.csv').open(encoding='utf-8-sig',newline='') as f:
                            files_by_exec.append(list(csv.DictReader(f)))
                    left,right=files_by_exec
                    if len(left)!=492 or len(right)!=492:raise ValueError('Expected 492 entity outputs: '+partition+'/'+method)
                    lm={x['sample_key']:x for x in left};rm={x['sample_key']:x for x in right}
                    if len(lm)!=492 or set(lm)!=set(rm):raise ValueError('Execution path entity keys differ: '+partition+'/'+method)
                    dd=[];sd=[];alarm_changes=0;dacore_alarm_changes=0
                    for key in lm:
                        x,y=lm[key],rm[key]
                        dd.append(abs(float(x['dacore_score'])-float(y['dacore_score'])))
                        sd.append(abs(float(x['score'])-float(y['score'])))
                        alarm_changes+=int(int(x['alarm'])!=int(y['alarm']))
                        if method=='dacore':dacore_alarm_changes+=int(int(x['alarm'])!=int(y['alarm']))
                    execution_checks.append(dict(partition=partition,repeat=rep,method=method,pass_name=pass_name,
                        max_abs_dacore=max(dd),mean_abs_dacore=statistics.mean(dd),
                        max_abs_final_score=max(sd),mean_abs_final_score=statistics.mean(sd),
                        changed_alarm_entities=alarm_changes,exact_alarm_match=alarm_changes==0))
            for method in ['dacore','mcpf']:
                for execution in ['historical','resident']:
                    folder=out/partition/f'{method}_{execution}_r{rep+1:02d}'
                    check_path=folder/'reproduction_checks.csv'
                    if check_path.is_file():
                        with check_path.open(encoding='utf-8-sig',newline='') as f:
                            for item in csv.DictReader(f):
                                frozen_audits.append(dict(partition=partition,repeat=rep,method=method,execution=execution,**item))
                    two_pass=[]
                    for pass_name in ['timing_pass','memory_pass']:
                        with (folder/f'{pass_name}_entity_outputs.csv').open(encoding='utf-8-sig',newline='') as f:
                            two_pass.append({x['sample_key']:x for x in csv.DictReader(f)})
                    if len(two_pass[0])!=492 or set(two_pass[0])!=set(two_pass[1]):
                        raise ValueError('Timing/memory pass entity keys differ: '+partition+'/'+method+'/'+execution)
                    ddelta=[abs(float(two_pass[0][k]['dacore_score'])-float(two_pass[1][k]['dacore_score'])) for k in two_pass[0]]
                    sdelta=[abs(float(two_pass[0][k]['score'])-float(two_pass[1][k]['score'])) for k in two_pass[0]]
                    achanges=sum(int(two_pass[0][k]['alarm']!=two_pass[1][k]['alarm']) for k in two_pass[0])
                    pass_checks.append(dict(partition=partition,repeat=rep,method=method,execution=execution,
                        max_abs_dacore=max(ddelta),mean_abs_dacore=statistics.mean(ddelta),
                        max_abs_final_score=max(sdelta),mean_abs_final_score=statistics.mean(sdelta),
                        changed_alarm_entities=achanges,exact_alarm_match=achanges==0))
    table(out/'paired_execution_equivalence30.csv',execution_checks)
    table(out/'frozen_score_audit30.csv',frozen_audits)
    table(out/'timing_vs_memory_pass30.csv',pass_checks)
    changed=sum(int(x['changed_alarm_entities']) for x in execution_checks)
    if len(selected)!=30 or len(results)!=30*4*4 or len(execution_checks)!=30*4*2*2:
        raise ValueError('30-partition queue is incomplete; do not write complete.json')
    files=['protocol.json','timings_memory_raw.csv','per_partition_cost.csv','table6_cost_comparison30.csv',
           'paired_overhead30.csv','paired_execution_equivalence30.csv','frozen_score_audit30.csv','timing_vs_memory_pass30.csv']
    dump(out/'complete.json',dict(status='complete',n_partitions=len(selected),workers_completed=len(results),training=False,
        paired_execution_changed_alarm_entities=changed,paired_execution_alarm_equivalent=(changed==0),
        frozen_score_differences='reported_in_frozen_score_audit30.csv',
        artifact_sha256={name:sha(out/name) for name in files}))
    (out/'incomplete.json').unlink();print('COMPLETE:',out,flush=True)


def main():
    a = parser().parse_args()
    for name in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'PYTHONDONTWRITEBYTECODE']:
        os.environ[name] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    sys.dont_write_bytecode = True
    if a.worker:
        worker(a)
        return
    if a.partitions is not None:
        multi_partition(a)
        return
    if a.repeats < 2 or a.repeats % 2 or a.warmup_batches < 1:
        raise ValueError('Use an even repeat count >=2 and warmup-batches >=1.')
    if not (a.run_root / 'suite_complete.json').is_file():
        raise FileNotFoundError('Completed historical suite required.')
    # Fail on the previously incorrect dataset root before loading any model.
    if not (a.dataset_root / '1_wrinkling/anomaly/A01A.tiff').is_file():
        raise FileNotFoundError('Dataset check failed: ' + str(a.dataset_root / '1_wrinkling/anomaly/A01A.tiff'))
    for n in ['model.safetensors', 'config.json', 'preprocessor_config.json']:
        if not (a.weights_dir / n).is_file():
            raise FileNotFoundError(a.weights_dir / n)
    out = a.output_parent / ('dacore_mcpf_pair_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'incomplete.json', dict(status='incomplete'))
    snapshot = gpu_snapshot()
    print('Output:', out, flush=True)
    print(snapshot, flush=True)
    systems = ['dacore_historical','mcpf_historical','dacore_resident','mcpf_resident']
    schedule = [(rep, m) for rep in range(a.repeats) for m in
                (systems if rep % 2 == 0 else list(reversed(systems)))]
    dump(out / 'protocol.json', dict(partition=a.partition, repeats_per_method=a.repeats,
         batch_size=2, entities=492, views_per_entity=3, warmup_batches=a.warmup_batches,
         dataset_root=str(a.dataset_root), weights_dir=str(a.weights_dir),
         project_root=str(a.project_root), run_root=str(a.run_root), schedule=schedule,
         gpu_start=snapshot, training=False, threshold_selection=False,
         shared_preprocessing='historical TIFF scaling, resize640x512, same local frozen teacher, CPU FP16 feature handoff',
         time_scope='raw TIFF to final entity alarm; model loading, warmup, checks and file saving excluded',
         memory_scope='separate full492 pass; PyTorch CUDA allocated/reserved peak including resident teacher and method-specific banks/head; not NVSMI total device memory',
         notes=['Fresh process per method/repeat; no extra conditional head loaded in DA-Core.',
                'Even repeat count balances order; OS disk cache is not flushed.',
                'Timing includes empty-allocator-cache first batch after warmup for both methods.',
                'Same shared backbone used once per modality in MCPF-AD; no duplicated extraction.',
                'No claim of batch1 latency, peak startup memory, or ranking metric equivalence.',
                'Keep other GPU jobs stopped throughout the benchmark.'],
         script_sha256=sha(__file__)))
    results = []
    for rep, system in schedule:
        method, execution = system.rsplit('_',1)
        folder = out / f'{system}_r{rep+1:02d}'
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--server-run',
               '--worker', method, '--execution', execution, '--worker-output', str(folder), '--repeat-index', str(rep),
               '--warmup-batches', str(a.warmup_batches), '--partition', a.partition]
        for arg in ['project_root', 'run_root', 'dataset_root', 'weights_dir']:
            cmd += ['--' + arg.replace('_', '-'), str(getattr(a, arg))]
        print('START:', method, 'repeat', rep+1, '/', a.repeats, flush=True)
        with (out / f'{system}_r{rep+1:02d}.log').open('w', encoding='utf-8') as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError('Worker failed. Preserve output; inspect: ' + str(out / f'{system}_r{rep+1:02d}.log'))
        result = read(folder / 'complete.json')
        if result['status'] != 'complete':
            raise ValueError('Worker not complete: ' + str(folder))
        results.append(result['measurement'])
        table(out / 'timings_memory_raw.csv', results)
        print('DONE:', method, 'ms/entity=', round(results[-1]['ms_per_entity'], 3),
              'peak allocated MiB=', round(results[-1]['peak_allocated_mib'], 2), flush=True)
    summary = []
    for method in systems:
        rs = [r for r in results if r['method'] == method]
        row = dict(method=method, repeats=len(rs))
        for field in ['seconds', 'ms_per_entity', 'entities_per_second', 'resident_allocated_mib',
                      'peak_allocated_mib', 'peak_reserved_mib', 'incremental_peak_allocated_mib']:
            values = [r[field] for r in rs]
            row[field + '_mean'] = statistics.mean(values)
            row[field + '_sd'] = statistics.stdev(values)
            if field.startswith('peak_'):
                row[field + '_max'] = max(values)
        summary.append(row)
    table(out / 'table6_cost_comparison.csv', summary)
    paired = []
    for rep, execution in [(r,e) for r in range(a.repeats) for e in ['historical','resident']]:
        dr = next(r for r in results if r['repeat'] == rep and r['method'] == 'dacore_'+execution)
        mr = next(r for r in results if r['repeat'] == rep and r['method'] == 'mcpf_'+execution)
        paired.append(dict(repeat=rep, execution=execution, extra_ms_per_entity=mr['ms_per_entity']-dr['ms_per_entity'],
             extra_time_percent=100*(mr['seconds']/dr['seconds']-1),
             extra_peak_allocated_mib=mr['peak_allocated_mib']-dr['peak_allocated_mib'],
             extra_peak_reserved_mib=mr['peak_reserved_mib']-dr['peak_reserved_mib']))
    table(out / 'paired_overhead.csv', paired)
    dump(out / 'complete.json', dict(status='complete', methods=systems,
         repeats_per_method=a.repeats, workers_completed=len(results), training=False,
         artifact_sha256={n:sha(out/n) for n in ['protocol.json', 'timings_memory_raw.csv',
                          'table6_cost_comparison.csv', 'paired_overhead.csv']}))
    (out / 'incomplete.json').unlink()
    print('COMPLETE:', out, flush=True)


if __name__ == '__main__':
    main()
