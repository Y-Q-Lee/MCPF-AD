"""Server-only paired global-versus-local X-to-VIS mapping on 30 frozen partitions.

Reuse the original global head. Fit a spatial-condition head with exactly
the same tensors at initialization, parameter count, data order and schedule.
All normal-only fits and calibrations finish before new TEST scoring begins.
This is a post-hoc mechanism control, not a blind generalization experiment.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, p)


def table(p, rows):
    if not rows:
        raise ValueError('Empty required table: ' + str(p))
    p = Path(p)
    tmp = p.with_suffix(p.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)


def checked(folder, names):
    receipt = read(folder / 'complete.json')
    if not isinstance(receipt.get('files'), dict):
        raise ValueError('Invalid completion receipt: ' + str(folder))
    if 'status' in receipt:
        if receipt['status'] != 'complete':
            raise ValueError('Incomplete artifact: ' + str(folder))
    elif not isinstance(receipt.get('signature'), str) or len(receipt['signature']) != 64:
        raise ValueError('Historical receipt lacks a valid signature: ' + str(folder))
    for name in names:
        name = str(name).replace('\\', '/')
        if name not in receipt['files'] or sha(folder / name) != receipt['files'][name]:
            raise ValueError('Artifact changed: ' + str(folder / name))


def seal(folder):
    names = [p for p in folder.iterdir() if p.is_file() and p.name != 'complete.json']
    dump(folder / 'complete.json', dict(status='complete', files={p.name: sha(p) for p in names}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path('D:/LIBAD_FromScratch/libad-complementary'))
    p.add_argument('--run-root', type=Path, default=Path('D:/LIBAD_FromScratch/outputs/complementary30_fix2'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--server-run', action='store_true', required=True)
    a = p.parse_args()
    a.project_root = a.project_root.resolve()
    if not (a.project_root / 'src/libad_complementary/__init__.py').is_file():
        nested = a.project_root / 'libad-complementary'
        if not (nested / 'src/libad_complementary/__init__.py').is_file():
            raise FileNotFoundError('Supply package directory or its parent as --project-root')
        a.project_root = nested
    a.run_root, a.output = a.run_root.resolve(), a.output.resolve()
    for name in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'PYTHONDONTWRITEBYTECODE']:
        os.environ[name] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(a.project_root / 'src'))
    import numpy as np
    import torch
    from libad_complementary import conditional as c, evaluation as ev
    import libad_complementary
    if Path(libad_complementary.__file__).resolve().parent != a.project_root / 'src/libad_complementary':
        raise ValueError('A different libad_complementary package was imported')
    from libad_complementary.data import FeaturePool, validate_split

    run, out = a.run_root, a.output
    plan, splits = read(run / 'plan.json'), read(run / 'splits.json')
    if not (run / 'suite_complete.json').is_file() or len(splits) != 30 or len({s['id'] for s in splits}) != 30:
        raise ValueError('Completed 30-partition suite required')
    for rel in ['src/libad_complementary/conditional.py', 'src/libad_complementary/data.py',
                'src/libad_complementary/evaluation.py']:
        if sha(a.project_root / rel) != plan['source_hashes'].get(rel):
            raise ValueError('Frozen source mismatch: ' + rel)
    seed, proto = int(plan['protocol']['train_seed']), plan['protocol']
    identity = dict(script=sha(__file__), plan=sha(run / 'plan.json'), splits=sha(run / 'splits.json'),
                    project_root=str(a.project_root.resolve()), run_root=str(run.resolve()), seed=seed,
                    modes=['global_reused', 'local'], n_partitions=30,
                    mechanism='GAP-expanded X vs spatial X coarse grid; identical head and last50; not canonical CFM',
                    selection='last epoch only; no TEST tuning', normal_only_fit=True)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        previous = read(out / 'protocol.json')
        if previous != identity:
            same_inputs = {k:v for k,v in previous.items() if k != 'script'} == {k:v for k,v in identity.items() if k != 'script'}
            has_fit = any(out.rglob('last.pt')) or any(out.rglob('fit_pointer.json')) or (out/'complete.json').exists()
            if not same_inputs or has_fit:
                raise ValueError('Resume identity changed after fitting or inputs changed; choose a new output')
            dump(out / ('protocol_before_receipt_fix_' + str(time.time_ns()) + '.json'), previous)
            dump(out / 'protocol.json', identity)
            print('Migrated empty pre-fit protocol after receipt-check repair; no fit artifacts changed.', flush=True)
    else:
        dump(out / 'protocol.json', identity)
    if (out / 'complete.json').exists():
        checked(out, read(out / 'complete.json')['files'])
        print('Already COMPLETE:', out)
        return
    # Inspect every historical receipt before starting any of the 30 fits.
    # This preflight checks frozen saved files only; it does not evaluate a model.
    historical_barrier = read(run / 'calibration_barrier.json')
    for split in splits:
        rid = f"{split['id']}__real__t{seed}"
        checked(run / 'fits' / rid, ['initial.pt', 'last.pt', 'stats.npz', 'val.npy', 'val_keys.json'])
        checked(run / 'fits' / (split['id'] + '__bank'), ['val.npy', 'val_keys.json'])
        checked(run / 'scores' / rid, ['dacore.npy', 'xvis.npy', 'test_records.json'])
        cf = run / 'calibrations' / (rid + '.json')
        if sha(cf) != historical_barrier['calibration_sha256'][rid]:
            raise ValueError('Baseline calibration changed: ' + rid)
    print('Historical receipt/file preflight passed for all 30 partitions.', flush=True)
    c.configure(seed, proto['strict_determinism'])
    from libad_complementary.data import cache_hashes
    if cache_hashes(plan['paths']) != plan['cache_sha256']:
        raise ValueError('Frozen raw feature-cache hashes differ')
    pool = FeaturePool(plan['paths'], open_arrays=True)
    original = c.initial_head

    original_inputs = c.inputs

    def local_inputs(z):
        x = torch.nn.functional.avg_pool2d(z['xray_l'], 4)
        target = torch.cat([torch.nn.functional.avg_pool2d(z[m], 4)
                            for m in ('vis_a', 'vis_b')], 1)
        return x, target

    def local_head(s):
        # Same head and exact initialization; only remove condition GAP/expansion.
        return original(s)

    for split in splits:
        validate_split(split, pool)
        rid = f"{split['id']}__real__t{seed}"
        base = run / 'fits' / rid
        checked(base, ['last.pt', 'stats.npz', 'val.npy', 'val_keys.json'])
        bank = run / 'fits' / (split['id'] + '__bank')
        checked(bank, ['val.npy', 'val_keys.json'])
        folder = out / split['id']
        if (folder / 'complete.json').exists():
            checked(folder, read(folder / 'complete.json')['files'])
            continue
        # Preserve a failed attempt; restart this small fit in a new attempt directory.
        attempts = out / 'attempts' / split['id']
        attempts.mkdir(parents=True, exist_ok=True)
        attempt = attempts / ('attempt_' + str(time.time_ns()))
        attempt.mkdir()
        keys = pool.split(split, head=True)
        started = time.perf_counter()
        c.initial_head = local_head
        c.inputs = local_inputs
        try:
            val = c.fit(pool.view(keys['train']), pool.view(keys['val']), keys['train'],
                        'real', seed, proto, attempt)
        finally:
            c.initial_head = original
            c.inputs = original_inputs
        # Confirm initialization exactly matches the historically saved initial tensors.
        if not (base / 'initial.pt').is_file():
            raise FileNotFoundError('Original initial.pt required: ' + str(base))
        state0 = torch.load(base / 'initial.pt', map_location='cpu', weights_only=True)
        state1 = torch.load(attempt / 'initial.pt', map_location='cpu', weights_only=True)
        if state0.keys() != state1.keys() or any(not torch.equal(state0[k], state1[k]) for k in state0):
            raise ValueError('Paired initialization differs')
        stats0 = c.load_stats(base)
        stats1 = c.load_stats(attempt)
        if any(not np.array_equal(stats0[k], stats1[k]) for k in stats0):
            raise ValueError('Normalization differs')
        dm = dict(zip(read(bank / 'val_keys.json'), np.load(bank / 'val.npy', allow_pickle=False)))
        xm = dict(zip(keys['val'], val))
        ordered = sorted(keys['val'])
        cal = ev.calibrate([dm[k] for k in ordered], [xm[k] for k in ordered], proto)
        np.save(attempt / 'val.npy', val)
        dump(attempt / 'val_keys.json', keys['val'])
        dump(attempt / 'calibration.json', cal)
        dump(attempt / 'fit_info.json', dict(partition=split['id'], seed=seed, parameters=194496,
             seconds=time.perf_counter() - started, initial_tensors_equal=True, normalization_equal=True))
        seal(attempt)
        # A receipt points to the successful attempt, leaving all failures untouched.
        folder.mkdir(exist_ok=True)
        dump(folder / 'fit_pointer.json', dict(path=str(attempt.resolve()), receipt=sha(attempt / 'complete.json')))
        seal(folder)
        print('FIT COMPLETE:', split['id'], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    dump(out / 'calibration_barrier.json', dict(all_30_fits_frozen=True, test_scored=False,
         receipts={s['id']: sha(out / s['id'] / 'complete.json') for s in splits}))

    rows, classrows, probes = [], [], []
    barrier = read(run / 'calibration_barrier.json')
    for split in splits:
        rid = f"{split['id']}__real__t{seed}"
        sf = run / 'scores' / rid
        checked(sf, ['dacore.npy', 'xvis.npy', 'test_records.json'])
        cf = run / 'calibrations' / (rid + '.json')
        if sha(cf) != barrier['calibration_sha256'][rid]:
            raise ValueError('Baseline calibration changed')
        records = read(sf / 'test_records.json')
        keys = [r['sample_key'] for r in records]
        if len(keys) != 492 or set(keys) != set(split['test']):
            raise ValueError('TEST membership mismatch')
        dscore = np.load(sf / 'dacore.npy', allow_pickle=False)
        labels = np.array([r['source'] == 'anomaly' for r in records], dtype=int)
        pointer = read(out / split['id'] / 'fit_pointer.json')
        folder = Path(pointer['path'])
        if sha(folder / 'complete.json') != pointer['receipt']:
            raise ValueError('Fit receipt changed')
        checked(folder, read(folder / 'complete.json')['files'])
        models = [('global', run / 'fits' / rid, read(cf), original),
                  ('local', folder, read(folder / 'calibration.json'), local_head)]
        for mode, fit, cal, initializer in models:
            c.initial_head = initializer
            c.inputs = original_inputs if mode == 'global' else local_inputs
            try:
                model = c.load(fit, seed)
                stats = c.load_stats(fit)
                vk_all = read(fit / 'val_keys.json')
                actual_val, _ = c.score(model, pool.view(vk_all), stats, batch_size=proto['batch_size'])
                saved_val = np.load(fit / 'val.npy', allow_pickle=False)
                if actual_val.shape != saved_val.shape or not np.isfinite(actual_val).all():
                    raise ValueError('Invalid normal-VAL reload')
                delta = float(np.max(np.abs(actual_val-saved_val)))
                checkdir = out / 'reload_checks'
                checkdir.mkdir(exist_ok=True)
                dump(checkdir / (split['id']+'_'+mode+'.json'),dict(max_abs=delta,
                     tolerance=proto['val_reload_tolerance'],test_scored=False))
                if delta > proto['val_reload_tolerance']:
                    raise ValueError('Normal-VAL reload differs; TEST not scored')
                with torch.inference_mode():
                    # VAL-only structural probe; raw predictions, not residual anomaly maps.
                    vk = read(fit / 'val_keys.json')[:8]
                    x, target = c.inputs(c.batch(pool.view(vk), list(range(len(vk))), stats))
                    pred = model(x)
                    interior = pred[:, :, 1:-1, 1:-1]
                    interior_delta = (interior - interior[:, :, :1, :1]).abs().max().item()
                    spatial_sd = pred.std(dim=(2, 3), unbiased=False).mean().item()
                    probes.append(dict(partition=split['id'], mode=mode, n_normal_val=len(vk),
                        spatial_std_mean=spatial_sd, interior_max_abs=interior_delta,
                        all_positions_max_abs=(pred - pred[:, :, :1, :1]).abs().max().item()))
                if mode == 'global':
                    xscore = np.load(sf / 'xvis.npy', allow_pickle=False)
                else:
                    xscore, _ = c.score(model, pool.view(keys), stats, batch_size=proto['batch_size'])
                    xscore = ev.finite(xscore, 492)
                    scorefolder = out / 'scores' / split['id']
                    scorefolder.mkdir(parents=True, exist_ok=True)
                    np.save(scorefolder / 'conditional.npy', xscore)
                    dump(scorefolder / 'test_keys.json', keys)
            finally:
                c.initial_head = original
                c.inputs = original_inputs
                if 'model' in locals():
                    del model
                gc.collect()
                torch.cuda.empty_cache()
            values = ev.combine(dscore, xscore, cal)
            scorefolder = out / 'scores' / split['id']
            scorefolder.mkdir(parents=True, exist_ok=True)
            table(scorefolder / (mode+'_entity_scores.csv'),[
                dict(sample_key=k,label=int(labels[i]),dacore=float(dscore[i]),xvis=float(xscore[i]),
                     fused=float(values['robust_mean'][i]),threshold=cal['thresholds']['robust_mean'])
                for i,k in enumerate(keys)])
            for method in ['xvis', 'robust_mean']:
                v, threshold = values[method], cal['thresholds'][method]
                rows.append(dict(partition=split['id'], mode=mode, method=method, seed=seed,
                                 **ev.metrics(labels, v, threshold)))
                for cls in sorted({r['class_name'] for r in records if r['source'] == 'anomaly'}):
                    ix = np.array([r['source'] == 'anomaly' and r['class_name'] == cls for r in records])
                    classrows.append(dict(partition=split['id'], mode=mode, method=method,
                         class_name=cls, n=int(ix.sum()), recall=float(np.mean(v[ix] >= threshold))))
        table(out / 'per_partition.csv', rows)
        table(out / 'per_class.csv', classrows)
        table(out / 'normal_val_spatial_probe.csv', probes)
        print('SCORED:', split['id'], flush=True)
    summary, deltas = [], []
    for mode in ['global', 'local']:
        for method in ['xvis', 'robust_mean']:
            selected = [r for r in rows if r['mode'] == mode and r['method'] == method]
            row = dict(mode=mode, method=method, n_partitions=len(selected))
            for metric in ev.METRICS:
                vals = [r[metric] * 100 for r in selected]
                row[metric + '_mean_percent'] = statistics.mean(vals)
                row[metric + '_partition_sd_pp'] = statistics.stdev(vals)
            summary.append(row)
    for split in splits:
        for method in ['xvis', 'robust_mean']:
            pair = {r['mode']: r for r in rows if r['partition'] == split['id'] and r['method'] == method}
            deltas.append(dict(partition=split['id'], method=method,
                 **{m: 100 * (pair['local'][m] - pair['global'][m]) for m in ev.METRICS}))
    table(out / 'summary30_percent.csv', summary)
    table(out / 'paired_delta_local_minus_global_pp.csv', deltas)
    seal(out)
    print('COMPLETE:', out, flush=True)


if __name__ == '__main__':
    main()
