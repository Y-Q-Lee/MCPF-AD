# Paper experiment map

All research commands below are **server-only**, including saved-score evaluation and bootstrap. The packaging laptop is limited to static validation. Run from the release root in the environment described in README. `--work-root` is required and must be outside the release. Defaults refer to `WORK/outputs`, never the release tree.

Use the same `--work-root` throughout. The examples use `D:/LIBAD_FromScratch/mcpf_public_run`. For an already completed main study, additionally pass `--source-run D:/LIBAD_FromScratch/outputs/complementary30_fix2` to every extension, retaining the original server cache locations. Read actual per-command output paths; several historical table exporters create timestamped output directories rather than fixed names.

| Paper content | Dispatcher command | Existing implementation | Dependencies |
|---|---|---|---|
| DA-Core, conditional only, main MCPF-AD, real/shuffled/mean conditions, three-split seed repeats | `main` | `libad-complementary/src/libad_complementary/runner.py` | raw data+local DINO weights or original caches |
| Table 3 mean-fusion condition controls; width 48/96/192; threshold quantiles | `mean-supplement` | `mean_supplement.py` | completed main; 18 new heads plus nine reused width96 fits |
| Complete fusion/scale rules, precision/F1 and quantiles | `fusion-tables` | `complete_score_tables.py` | saved main scores; no new training |
| Table 2 FPS memory and DINOv3-64 PaDiM | `baselines` | `run_libad_baselines30_onefile.py` | main+frozen features |
| Table 2 ResNet18 PaDiM | `padim-r18` | same baseline script | manually supplied R18 weights and raw TIFFs |
| Table 2 FPS + existing conditional branch | `fps-conditional` | `run_libad_fps_conditional30.py` | main and baseline `complete.json`, keys and raw saved scores |
| CFM, 50 epochs and 300-update adaptation | `cfm` | `run_libad_cfm30_onefile.py` | main+frozen features |
| FBR, 50-epoch adaptation | `fbr` | `run_libad_fbr30_external.py` | main+frozen features+external author payload |
| Global versus local conditioning | `global-local` | `run_libad_global_local30_onefile.py` | main+frozen features |
| Replication versus zero padding (Table S1) | `padding` | `run_mcpf_head_mechanism_onefile.py` | main; zero-padding head reused, replication head refitted |
| Group-held-out fit and score | `group-fit`, then `group-score` | `run_libad_group_holdout_onefile.py` | main caches, 11 cyclic folds |
| Normal score shift / normalized channel moments / calibration counterfactual | `group-audit` | `audit_libad_group_holdout_calibration.py` | completed group run and original features |
| Fixed λ=0, 0.25, 0.5 diagnostic | `conservative` | `audit_libad_conservative_fusion_onefile.py` | completed group run |
| X-ray translations incl. freshly extracted zero control | `translation` | `run_libad_xray_misalignment_onefile.py` | group+main+raw images+local DINO weights |
| Paired test-entity and validation-calibration bootstrap | `bootstrap` | `supplement_libad_evidence_onefile.py --stage statistics` | main; default 2,000 draws |
| Historical raw/cache batch-context diagnosis | `timing-diagnosis` | `diagnose_libad_score_mismatch_onefile.py` | main+images+local DINO; preserved failed worker CSV optional |
| Table 6 matched full pipeline timing | `timing` | `benchmark_libad_execution30_complete_onefile.py` | main+images+local DINO+completed timing diagnosis |

Example commands:

```powershell
python -u scripts/reproduce.py fusion-tables --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --server-run
python -u scripts/reproduce.py global-local --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --server-run
python -u scripts/reproduce.py padding --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --server-run
python -u scripts/reproduce.py cfm --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --server-run
python -u scripts/reproduce.py bootstrap --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --server-run
python -u scripts/reproduce.py group-audit --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --server-run
python -u scripts/reproduce.py conservative --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --server-run
python -u scripts/reproduce.py padim-r18 --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --dataset-root 'D:/LIBAD_FromScratch/dataset/LIBAD' --r18-weights 'D:/LIBAD_FromScratch/weights/resnet18-f37072fd.pth' --server-run
python -u scripts/reproduce.py fbr --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --fbr-author-source 'D:/LIBAD_FromScratch/outputs/fbr30_v1/FBR_ADAPTER_SOURCE.py' --server-run
python -u scripts/reproduce.py translation --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --dataset-root 'D:/LIBAD_FromScratch/dataset/LIBAD' --weights-dir 'D:/ElectrodeResearch/weights/dinov3_vits16' --server-run
python -u scripts/reproduce.py timing-diagnosis --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --dataset-root 'D:/LIBAD_FromScratch/dataset/LIBAD' --weights-dir 'D:/ElectrodeResearch/weights/dinov3_vits16' --server-run
python -u scripts/reproduce.py timing --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --dataset-root 'D:/LIBAD_FromScratch/dataset/LIBAD' --weights-dir 'D:/ElectrodeResearch/weights/dinov3_vits16' --server-run
```

The timing diagnosis retains an old h4012/Q33 batch-context investigation. Its extra failed-worker comparison is optional. The timing benchmark requires the resulting diagnostic record but does not use its scalar outputs to set thresholds. It measures four paired repetitions per split with alternating method order and reports original CPU feature handoff versus GPU-resident features. Absolute timing depends on the server, I/O and runtime.

## Fixed inputs and output interpretation

* `reference/main30/splits.json` and `memberships.csv` retain exact entity assignments and ordering. Added splits stratify normal entities by `class_name`, a defect-associated source directory; source groups can occur in more than one subset.
* Normalization and memory parameters use normal TRAIN; score centers/scales and alarm thresholds use normal VAL. No anomalous examples train the head. The same 383 anomalous samples occur in all main splits.
* Group folds overlap: six groups for normal fitting, three for normal calibration, two for testing. Group identity is not independently verified production-batch identity.
* The held-out-normal recalibration CSV is a **retrospective diagnostic using test normals**, not a valid deployable calibration result or an independent test estimate. It is separated from reported frozen-threshold performance.
* The historical fusion exporter includes `f1_max_test_diagnostic`, an explicitly retrospective test-threshold search. That field is not the paper's normal-validation threshold, and must not be used as deployment F1 or to select a method.
* The public reference tables are copied returned results, not fresh package executions. A run omitted from `reference/returned-inventory.json` has not been silently represented as reproduced. Full models/features remain server-side; table-only files cannot resume training or substitute for required artifacts.
* Public FBR loader changes and the addition of the mean supplement mean that a fresh full run has a new source signature. This does not invalidate the 36 byte-identical original source files. Never mutate a historical frozen plan to make a signature check pass.

## FBR external-source limitation

The exact trained adaptation used a bundled author-code fragment (see `third_party/FBR-source-requirements.json` for its line count and hash), generated from the listed upstream commit. This fragment is excluded from public redistribution because its repository license restricts use and rights. The current owner can point the adapter at the file preserved in the returned server run. An external reproducer must obtain that exact fragment lawfully from the authors or obtain permission for its distribution; a generic checkout file is not guaranteed to match it. FBR therefore has an explicit external prerequisite; it is not an out-of-the-box public dependency. Main MCPF-AD, FPS, PaDiM and LIBAD-derived CFM do not require this fragment.
