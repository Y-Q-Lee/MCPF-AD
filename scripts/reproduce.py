"""Explicit server-only reproduction dispatcher. Never downloads model files."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'libad-complementary'
EXPERIMENTS = ROOT / 'paper_experiments'
COMMANDS = ('main', 'mean-supplement', 'fusion-tables', 'baselines', 'padim-r18',
            'fps-conditional', 'cfm', 'fbr', 'global-local', 'padding',
            'group-fit', 'group-score', 'group-audit', 'conservative',
            'translation', 'bootstrap', 'timing-diagnosis', 'timing')


def require_file(path):
    if path is None or not path.is_file():
        raise FileNotFoundError(f'Required local file: {path}')


def require_dir(path):
    if path is None or not path.is_dir():
        raise FileNotFoundError(f'Required local directory: {path}')


def read(path):
    require_file(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2) + '\n'
    if path.exists() and path.read_text(encoding='utf-8') != text:
        raise ValueError(f'Existing configuration differs; preserve it and choose another --work-root: {path}')
    path.write_text(text, encoding='utf-8')


def local_inputs(dataset, weights):
    require_dir(dataset)
    require_dir(weights)
    for name in ('config.json', 'preprocessor_config.json', 'model.safetensors'):
        require_file(weights/name)
    cfg = read(weights/'config.json')
    if (cfg.get('model_type'), cfg.get('hidden_size'), cfg.get('patch_size'), cfg.get('num_register_tokens')) != ('dinov3_vit', 384, 16, 4):
        raise ValueError('Exact local DINOv3 ViT-S/16 (384 channels, patch16, four register tokens) required')
    manifest = ENGINE/'splits/historical/LIBAD_normal70base_val15normal_seed7345.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    if len(records) != 744:
        raise ValueError('Bundled manifest must contain 744 entities')
    for r in records:
        for suffix in ('A', 'B', 'L'):
            require_file(dataset/r['class_name']/r['source']/(r['sample_name']+suffix+'.tiff'))


def launch(script, *args):
    cmd = [sys.executable, '-u', str(script), *map(str, args)]
    print('SERVER COMMAND:', subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    parser.add_argument('--work-root', type=Path, required=True, help='Fresh server working directory; outputs and configs are stored here')
    parser.add_argument('--source-run', type=Path, help='Completed main run; defaults to WORK/outputs/main30')
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--weights-dir', type=Path)
    parser.add_argument('--normal-cache', type=Path)
    parser.add_argument('--test-cache', type=Path)
    parser.add_argument('--r18-weights', type=Path)
    parser.add_argument('--fbr-author-source', type=Path)
    parser.add_argument('--fps-run', type=Path)
    parser.add_argument('--group-run', type=Path)
    parser.add_argument('--diagnosis-dir', type=Path)
    parser.add_argument('--failed-worker-dir', type=Path)
    parser.add_argument('--pilot', action='store_true', help='Main command only: anchor fitting only; no TEST or complete results')
    parser.add_argument('--server-run', action='store_true', required=True,
                        help='Acknowledge this command executes only on the research CUDA server')
    a = parser.parse_args()
    if a.pilot and a.command != 'main':
        parser.error('--pilot is supported only for main')
    work = a.work_root.resolve()
    if work == ROOT or ROOT in work.parents:
        parser.error('--work-root must be outside the release folder to preserve its inventory')
    for k in ('dataset_root','weights_dir','normal_cache','test_cache','r18_weights','fbr_author_source','failed_worker_dir'):
        p = getattr(a,k)
        if p is not None:
            setattr(a,k,p.resolve())
    run = (a.source_run or work/'outputs/main30').resolve()
    fps = (a.fps_run or work/'outputs/baselines30').resolve()
    group = (a.group_run or work/'outputs/group11').resolve()
    diagnosis = (a.diagnosis_dir or work/'outputs/timing_diagnosis').resolve()
    outputs = work/'outputs'
    if run == ROOT or ROOT in run.parents:
        parser.error('--source-run cannot be inside the immutable release')
    outputs.mkdir(parents=True, exist_ok=True)
    env = os.environ
    env['PYTHONPATH'] = str(ENGINE/'src') + os.pathsep + env.get('PYTHONPATH','')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['HF_HUB_OFFLINE'] = '1'
    env['TRANSFORMERS_OFFLINE'] = '1'
    env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    env['PYTHONIOENCODING'] = 'utf-8'
    # A static inventory gate runs before any research entry point.
    launch(ROOT/'scripts/verify_public_release.py')
    launch(ENGINE/'scripts/verify_release.py')
    c = a.command
    if c == 'main':
        if a.source_run is not None:
            parser.error('main creates WORK/outputs/main30; --source-run is for extensions only. Do not resume a historical run with this release.')
        if (a.normal_cache is None) != (a.test_cache is None):
            parser.error('Supply both --normal-cache and --test-cache, or neither')
        if a.normal_cache is not None:
            normal, test = a.normal_cache, a.test_cache
            for root, parts in ((normal, ('train','val')), (test, ('test',))):
                require_file(root/'index.json')
                for part in parts:
                    for mod in ('vis_a','vis_b','xray_l'):
                        require_file(root/f'{part}_{mod}.npy')
        else:
            local_inputs(a.dataset_root, a.weights_dir)
            config = work/'configs/extraction.json'
            save(config, dict(dataset_root=str(a.dataset_root), weights_dir=str(a.weights_dir),
                              cache_root=str(work/'cache/raw_features'), batch_size=2))
            launch(ENGINE/'scripts/extract_features.py', '--config', config, '--server-run')
            normal, test = work/'cache/raw_features/normal', work/'cache/raw_features/test'
        paths = work/'configs/paths.json'
        save(paths, dict(normal_cache=str(normal), test_cache=str(test),
                         historical_split_dir=str(ENGINE/'splits/historical'), output=str(run)))
        args = ['run', '--paths', paths, '--server-run']
        if a.pilot:
            args.append('--pilot')
        launch(ENGINE/'scripts/run_suite.py', *args)
        return
    require_file(run/'suite_complete.json')
    if c == 'mean-supplement':
        launch(ENGINE/'scripts/run_mean_supplement.py','--existing',run,'--output',outputs/'mean_supplement','--server-run')
    elif c == 'fusion-tables':
        launch(EXPERIMENTS/'complete_score_tables.py','--input',run,'--output-parent',outputs)
    elif c in ('baselines','padim-r18'):
        args = ['--project-root',ENGINE,'--run-root',run,'--output',outputs/('baselines30' if c == 'baselines' else 'padim_r18'), '--server-run']
        if c == 'padim-r18':
            require_file(a.r18_weights)
            require_dir(a.dataset_root)
            args += ['--methods','padim_r18','--r18-weights',a.r18_weights,'--dataset-root',a.dataset_root]
        launch(EXPERIMENTS/'run_libad_baselines30_onefile.py',*args)
    elif c == 'fps-conditional':
        require_file(fps/'complete.json')
        launch(EXPERIMENTS/'run_libad_fps_conditional30.py','--project-root',ROOT,'--source-run',run,
               '--fps-run',fps,'--output',outputs/'fps_conditional30','--server-run')
    elif c in ('cfm','fbr','global-local','padding'):
        scripts = dict(cfm='run_libad_cfm30_onefile.py',fbr='run_libad_fbr30_external.py',
                       **{'global-local':'run_libad_global_local30_onefile.py','padding':'run_mcpf_head_mechanism_onefile.py'})
        args=['--project-root',ENGINE,'--run-root',run,'--output',outputs/c.replace('-','_'),'--server-run']
        if c == 'fbr':
            require_file(a.fbr_author_source)
            args+=['--author-source',a.fbr_author_source]
        launch(EXPERIMENTS/scripts[c],*args)
    elif c in ('group-fit','group-score'):
        launch(EXPERIMENTS/'run_libad_group_holdout_onefile.py','--project-root',ROOT,'--source-run',run,
               '--output',group,'--stage','fit' if c == 'group-fit' else 'score','--server-run')
    elif c == 'group-audit':
        require_dir(group)
        launch(EXPERIMENTS/'audit_libad_group_holdout_calibration.py','--run-root',group,
               '--output',outputs/'group_audit','--server-run')
    elif c == 'conservative':
        require_dir(group)
        launch(EXPERIMENTS/'audit_libad_conservative_fusion_onefile.py','--group-run',group,
               '--output',outputs/'conservative','--server-run')
    elif c == 'translation':
        local_inputs(a.dataset_root,a.weights_dir)
        require_dir(group)
        launch(EXPERIMENTS/'run_libad_xray_misalignment_onefile.py','--project-root',ROOT,'--source-run',run,
               '--group-run',group,'--dataset-root',a.dataset_root,'--weights-dir',a.weights_dir,
               '--output',outputs/'translation','--server-run')
    elif c == 'bootstrap':
        launch(EXPERIMENTS/'supplement_libad_evidence_onefile.py','--project-root',ENGINE,
               '--run-root',run,'--stage','statistics','--server-run')
    elif c in ('timing-diagnosis','timing'):
        local_inputs(a.dataset_root,a.weights_dir)
        args=['--project-root',ENGINE,'--run-root',run,'--dataset-root',a.dataset_root,
              '--weights-dir',a.weights_dir,'--server-run']
        if c == 'timing-diagnosis':
            # The historical diagnostic optionally reads a failed-worker CSV.
            # Its raw/cache comparison itself does not require that old failure.
            failed_worker = a.failed_worker_dir or work/'optional_historical_failed_worker'
            if a.failed_worker_dir is not None:
                require_dir(a.failed_worker_dir)
            launch(EXPERIMENTS/'diagnose_libad_score_mismatch_onefile.py',*args,
                   '--failed-worker-dir',failed_worker,'--output',diagnosis)
        else:
            require_file(diagnosis/'diagnosis.json')
            launch(EXPERIMENTS/'benchmark_libad_execution30_complete_onefile.py',*args,
                   '--partitions','all','--diagnosis-dir',diagnosis,'--output',outputs/'timing30')


if __name__ == '__main__':
    main()
