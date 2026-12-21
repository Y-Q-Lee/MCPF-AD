"""Server-only export/plot of SAVED normal TRAIN/VAL losses; no torch or inference.

Bands show partition SD, not a confidence interval. TEST detection performance
cannot be inferred from these losses. No epoch selection or model refitting.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics


def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(p, rs):
    with Path(p).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, default=Path('D:/LIBAD_FromScratch/outputs/complementary30_fix2'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--plot', action='store_true')
    p.add_argument('--server-run', action='store_true', required=True)
    a = p.parse_args()
    source = a.run_root / 'tables/learning_curves.csv'
    raw = rows(source)
    groups = {}
    for r in raw:
        match = re.fullmatch(r'(.+)__(real|shuffled_train|mean_train)__t(\d+)', r['run_id'])
        if not match:
            raise ValueError('Unexpected run_id: ' + r['run_id'])
        part, cond, seed = match.groups()
        record = dict(partition=part, condition=cond, seed=int(seed), epoch=int(r['epoch']),
                      train_cosine=float(r['train_cosine']), normal_val_cosine=float(r['normal_val_cosine']))
        groups.setdefault(r['run_id'], []).append(record)
    for run, group in groups.items():
        if sorted(r['epoch'] for r in group) != list(range(1, 51)):
            raise ValueError('Incomplete/duplicate 50-epoch curve: ' + run)
    a.output.mkdir(parents=True, exist_ok=True)
    flat = [r for run in sorted(groups) for r in sorted(groups[run], key=lambda r: r['epoch'])]
    table(a.output / 'normal_loss_curves.csv', flat)
    summary, convergence = [], []
    for cond, seed in sorted({(r['condition'], r['seed']) for r in flat}):
        for epoch in range(1, 51):
            selected = [r for r in flat if (r['condition'], r['seed'], r['epoch']) == (cond, seed, epoch)]
            row = dict(condition=cond, seed=seed, epoch=epoch, n_partitions=len(selected))
            for metric in ['train_cosine', 'normal_val_cosine']:
                vals = [r[metric] for r in selected]
                row[metric + '_mean'] = statistics.mean(vals)
                row[metric + '_partition_sd'] = statistics.stdev(vals) if len(vals) > 1 else 0.
            summary.append(row)
    for run, group in sorted(groups.items()):
        group = sorted(group, key=lambda r: r['epoch'])
        tail = [r['normal_val_cosine'] for r in group[-10:]]
        convergence.append(dict(run_id=run, final_train=group[-1]['train_cosine'],
            final_normal_val=group[-1]['normal_val_cosine'], tail10_val_mean=statistics.mean(tail),
            tail10_val_sd=statistics.stdev(tail), tail10_val_max_minus_min=max(tail)-min(tail),
            final_minus_epoch40_val=group[-1]['normal_val_cosine']-group[39]['normal_val_cosine']))
    table(a.output / 'normal_loss_summary.csv', summary)
    table(a.output / 'normal_loss_tail_diagnostics.csv', convergence)
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        import numpy as np
        installed = {f.name for f in font_manager.fontManager.ttflist}
        chinese = next((x for x in ['Microsoft YaHei', 'SimSun', 'SimHei'] if x in installed), None)
        if chinese is None:
            raise RuntimeError('Chinese plot font unavailable. CSVs saved; install a Chinese font to export both languages.')
        colors = dict(real='#5E91AD', shuffled_train='#CA9D87', mean_train='#90AB8F')
        for lang in ['en', 'zh']:
            plt.rcParams.update({'font.family': ['Times New Roman', chinese], 'font.size': 10,
                                 'axes.spines.top': False, 'axes.spines.right': False,
                                 'pdf.fonttype': 42, 'axes.unicode_minus': False})
            labels = (dict(real='Paired condition', shuffled_train='Shuffled condition', mean_train='Mean condition')
                      if lang == 'en' else dict(real='真实配对条件', shuffled_train='打乱配对条件', mean_train='训练均值条件'))
            fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), layout='constrained')
            for ax, metric in zip(axes, ['train_cosine', 'normal_val_cosine']):
                for cond in ['real', 'shuffled_train', 'mean_train']:
                    rs = [r for r in summary if r['condition'] == cond and r['seed'] == 7345]
                    if len(rs) != 50 or any(r['n_partitions'] != 30 for r in rs):
                        raise ValueError('Each main curve must have all 30 partitions')
                    x = np.array([r['epoch'] for r in rs]); y = np.array([r[metric+'_mean'] for r in rs])
                    sd = np.array([r[metric+'_partition_sd'] for r in rs])
                    ax.plot(x, y, color=colors[cond], lw=1.7, label=labels[cond])
                    ax.fill_between(x, y-sd, y+sd, color=colors[cond], alpha=.13, linewidth=0)
                ax.set_xlabel('Epoch' if lang == 'en' else '训练轮次')
                ax.set_ylabel(('Training loss' if metric == 'train_cosine' else 'Normal validation loss')
                              if lang == 'en' else ('训练损失' if metric == 'train_cosine' else '正常验证损失'))
                ax.set_xlim(1, 50);ax.grid(axis='y', color='#E6E6E6', linewidth=.55)
            axes[0].legend(frameon=False, fontsize=8)
            for ext in ['pdf', 'svg', 'png']:
                fig.savefig(a.output / f'normal_learning_curves_{lang}.{ext}', dpi=400)
            plt.close(fig)
    receipt = dict(status='complete', source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        n_curves=len(groups), test_read=False, training=False, band='partition SD; not CI',
        interpretation='Normal loss convergence only; no claim about epoch-wise anomaly detection performance')
    (a.output/'complete.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print('COMPLETE:', a.output)


if __name__ == '__main__':
    main()
