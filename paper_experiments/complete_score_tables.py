"""Server-only score post-processing. No models, training or feature extraction.

Run in libad_reproduce on the research server. All calibration parameters and
operational thresholds use only the 55 saved normal validation scores.
f1_max_test_diagnostic is retrospective TEST threshold search, never deployment.
"""
import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


METHODS = (
    'dacore', 'xvis', 'raw_max', 'raw_mean', 'standard_max',
    'standard_mean', 'ecdf_max', 'ecdf_mean', 'robust_max', 'robust_mean',
    'mad_mean', 'iqr_mean',
)
METRICS = ('auroc', 'ap', 'fpr95', 'fixed_fpr', 'fixed_recall',
           'fixed_precision', 'fixed_f1', 'f1_max_test_diagnostic')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def save_csv(path, rows):
    if not rows:
        raise ValueError('Refuse empty output: ' + str(path))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array(path, count):
    value = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    require(value.shape == (count,) and np.isfinite(value).all(), 'Bad score vector: ' + str(path))
    return value


def parameters(value, kind):
    if kind == 'standard':
        center, scale = float(value.mean()), float(value.std(ddof=0))
    else:
        center = float(np.median(value))
        mad = 1.4826 * float(np.median(np.abs(value - center)))
        q25, q75 = np.quantile(value, [.25, .75], method='linear')
        iqr = float(q75 - q25) / 1.349
        scale = {'robust': max(mad, iqr), 'mad': mad, 'iqr': iqr}[kind]
    fallback = 'none'
    if scale <= 1e-12:
        scale = float(value.std(ddof=0))
        fallback = 'population_std'
    if scale <= 1e-12:
        scale, fallback = 1., 'constant_scale_one'
    return dict(center=center, scale=scale, fallback=fallback)


def combine(d, x, reference_d, reference_x, parameter_map):
    values = dict(dacore=d, xvis=x, raw_max=np.maximum(d, x), raw_mean=(d + x) / 2)
    for kind in ('standard', 'robust', 'mad', 'iqr'):
        pd, px = parameter_map[kind]
        zd, zx = (d - pd['center']) / pd['scale'], (x - px['center']) / px['scale']
        values[kind + '_mean'] = (zd + zx) / 2
        if kind in ('standard', 'robust'):
            values[kind + '_max'] = np.maximum(zd, zx)
    ed = np.searchsorted(reference_d, d, side='right') / len(reference_d)
    ex = np.searchsorted(reference_x, x, side='right') / len(reference_x)
    values.update(ecdf_max=np.maximum(ed, ex), ecdf_mean=(ed + ex) / 2)
    return values


def measure(y, value, threshold):
    pred = value >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    fpr, tpr, _ = roc_curve(y, value, drop_intermediate=False)
    precision, recall, _ = precision_recall_curve(y, value)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) != 0)
    return dict(auroc=float(roc_auc_score(y, value)), ap=float(average_precision_score(y, value)),
                fpr95=float(fpr[np.flatnonzero(tpr >= .95)[0]]), fixed_fpr=fp / (fp + tn),
                fixed_recall=tp / (tp + fn), fixed_precision=tp / (tp + fp) if tp + fp else 0.,
                fixed_f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
                f1_max_test_diagnostic=float(f1.max()), tp=tp, fp=fp, fn=fn, tn=tn)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-parent', type=Path)
    args = parser.parse_args()
    root = args.input.resolve()
    require(root.is_dir(), 'Missing result directory')
    plan = read_json(root / 'plan.json')['protocol']
    require(plan['normal_val_count'] == 55 and plan['normal_test_count'] == 109
            and plan['anomaly_test_count'] == 383, 'Unexpected entity counts')
    require(plan['threshold_quantile'] == .95 and plan['alarm_rule'] == '>='
            and plan['threshold_quantile_method'] == 'linear', 'Unexpected threshold protocol')
    jobs = [r for r in read_csv(root / 'job_plan.csv')
            if r['cohort'] == 'main30' and r['condition'] == 'real'
            and int(r['train_seed']) == int(plan['train_seed'])]
    require(len(jobs) == 30 and len({r['partition'] for r in jobs}) == 30, 'Expected 30 main paired jobs')
    old = {(r['partition'], r['method']): r for r in read_csv(root / 'tables/per_run_metrics.csv')
           if r['cohort'] == 'main30' and r['condition'] == 'real'
           and int(r['train_seed']) == int(plan['train_seed'])}
    data, provenance = [], {}

    def track(path):
        require(path.is_file(), 'Missing input: ' + str(path))
        provenance[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    for job in sorted(jobs, key=lambda r: r['partition']):
        part, run = job['partition'], job['run_id']
        bank, head = part + '__bank', run
        vd = array(track(root / 'fits' / bank / 'val.npy'), 55)
        vx = array(track(root / 'fits' / head / 'val.npy'), 55)
        kd = read_json(track(root / 'fits' / bank / 'val_keys.json'))
        kx = read_json(track(root / 'fits' / head / 'val_keys.json'))
        require(kd == kx and len(set(kd)) == 55, 'Unpaired normal VAL: ' + part)
        records = read_json(track(root / 'scores' / run / 'test_records.json'))
        keys = [r['sample_key'] for r in records]
        require(len(keys) == len(set(keys)) == 492, 'Nonunique TEST keys: ' + part)
        require(not set(keys) & set(kd), 'VAL/TEST entity leakage: ' + part)
        require(all('/normal/' in key for key in kd), 'Non-normal calibration entity: ' + part)
        for label in (bank, head):
            require(read_json(track(root / 'branch_scores' / label / 'test_keys.json')) == keys,
                    'TEST alignment mismatch: ' + label)
        td = array(track(root / 'scores' / run / 'dacore.npy'), 492)
        tx = array(track(root / 'scores' / run / 'xvis.npy'), 492)
        require(np.array_equal(td, array(track(root / 'branch_scores' / bank / 'test.npy'), 492)),
                'Stored DA-Core score mismatch: ' + part)
        require(np.array_equal(tx, array(track(root / 'branch_scores' / head / 'test.npy'), 492)),
                'Stored conditional score mismatch: ' + part)
        require(all(r['source'] in ('normal', 'anomaly') for r in records), 'Unknown entity source')
        y = np.asarray([r['source'] == 'anomaly' for r in records], dtype=int)
        require(int(y.sum()) == 383, 'Unexpected anomaly count: ' + part)
        require(set(METHODS[:2]) <= {method for partition, method in old if partition == part},
                'Missing historical metrics: ' + part)
        data.append((job, vd, vx, td, tx, records, y))

    per_run, per_class, transitions, calibration = [], [], [], []
    max_reproduction_error = 0.
    for job, vd, vx, td, tx, records, y in data:
        part = job['partition']
        params = {kind: (parameters(vd, kind), parameters(vx, kind))
                  for kind in ('standard', 'robust', 'mad', 'iqr')}
        rd, rx = np.sort(vd), np.sort(vx)
        val = combine(vd, vx, rd, rx, params)
        test = combine(td, tx, rd, rx, params)
        alarms = {}
        classes = sorted({r['class_name'] for r, label in zip(records, y) if label},
                         key=lambda s: int(s.split('_')[0]))
        for kind, branch_params in params.items():
            for branch, p in zip(('DA-Core', 'conditional'), branch_params):
                calibration.append(dict(partition=part, scale_kind=kind, branch=branch, **p))
        for method in METHODS:
            threshold = float(np.quantile(val[method], .95, method='linear'))
            result = measure(y, test[method], threshold)
            if (part, method) in old:
                ref = old[(part, method)]
                for metric in METRICS[:-1]:
                    error = abs(result[metric] - float(ref[metric]))
                    max_reproduction_error = max(max_reproduction_error, error)
                    require(error <= 1e-10, 'Historical result mismatch: ' + part + '/' + method + '/' + metric)
                require(abs(threshold - float(ref['threshold'])) <= 1e-10, 'Historical threshold mismatch')
            per_run.append(dict(partition=part, family=job['family'], method=method,
                                threshold=threshold, **result))
            alarm = test[method] >= threshold
            alarms[method] = alarm
            for cls in classes:
                ix = np.asarray([r['class_name'] == cls and bool(label) for r, label in zip(records, y)])
                per_class.append(dict(partition=part, method=method, class_name=cls,
                                      n=int(ix.sum()), tp=int(np.sum(alarm & ix)), recall=float(alarm[ix].mean())))
        for cls in classes:
            ix = np.asarray([r['class_name'] == cls and bool(label) for r, label in zip(records, y)])
            d, m = alarms['dacore'][ix], alarms['robust_mean'][ix]
            transitions.append(dict(partition=part, class_name=cls, n=len(d),
                                    both_detected=int(np.sum(d & m)), only_dacore=int(np.sum(d & ~m)),
                                    only_mcpf=int(np.sum(~d & m)), both_missed=int(np.sum(~d & ~m))))
        print('Verified and processed:', part, flush=True)

    summary = []
    for method in METHODS:
        subset = [r for r in per_run if r['method'] == method]
        require(len(subset) == 30, 'Incomplete method: ' + method)
        for metric in METRICS:
            v = [r[metric] for r in subset]
            summary.append(dict(method=method, metric=metric, n=30, mean=statistics.mean(v),
                                sample_sd=statistics.stdev(v)))
    transition_summary = []
    for cls in sorted({r['class_name'] for r in transitions}, key=lambda s: int(s.split('_')[0])):
        subset = [r for r in transitions if r['class_name'] == cls]
        n = subset[0]['n']
        require(len(subset) == 30 and all(r['n'] == n for r in subset), 'Class count mismatch')
        row = dict(class_name=cls, n=n)
        for key in ('both_detected', 'only_dacore', 'only_mcpf', 'both_missed'):
            row[key + '_mean_count'] = statistics.mean(r[key] for r in subset)
            row[key + '_mean_pct'] = row[key + '_mean_count'] / n * 100
        transition_summary.append(row)

    out = (args.output_parent or root.parent) / ('paper_score_completion_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    save_csv(out / 'per_run.csv', per_run)
    save_csv(out / 'summary.csv', summary)
    save_csv(out / 'per_class.csv', per_class)
    save_csv(out / 'entity_transitions_per_partition.csv', transitions)
    save_csv(out / 'entity_transitions_summary.csv', transition_summary)
    save_csv(out / 'scale_parameters.csv', calibration)
    lookup = {(r['method'], r['metric']): r for r in summary}
    formatted = []
    for method in METHODS:
        row = dict(method=method)
        for metric in METRICS:
            r = lookup[(method, metric)]
            row[metric] = f"{r['mean'] * 100:.2f} +/- {r['sample_sd'] * 100:.2f}"
        formatted.append(row)
    save_csv(out / 'word_table_percent.csv', formatted)
    manifest = dict(status='complete', original_results_modified=False, models_loaded=False,
                    training=False, post_hoc_score_analysis=True, normal_val_count=55,
                    normal_test_count=109, anomaly_test_count=383, n_partitions=30,
                    threshold='normal VAL linear quantile 0.95; alarm >=',
                    standard_scale='normal VAL mean and population SD; <=1e-12 -> 1',
                    robust_scale='max(1.4826*MAD, IQR/1.349); population SD then one fallback',
                    ecdf='right-continuous; count(reference <= score)/55; endpoint saturation retained',
                    f1_max_test_diagnostic='retrospective maximum across TEST PR thresholds; not an operational threshold',
                    max_historical_metric_error=max_reproduction_error,
                    uncertainty='sample SD across overlapping partitions; not independent datasets',
                    environment=dict(python=sys.version, numpy=np.__version__, sklearn=sklearn.__version__,
                                     platform=platform.platform()),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    input_root=str(root), input_sha256=provenance)
    (out / 'complete.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('COMPLETE:', out, flush=True)
    print('No training, inference, model loading or original result modifications.', flush=True)


if __name__ == '__main__':
    main()
