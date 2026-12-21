# MCPF-AD: memory and conditional prediction fusion for anomaly detection

Reproduction source for **Multimodal anomaly detection for lithium-ion battery electrode inspection using a normal feature memory bank and global conditional prediction**.

The detector combines a DA-Core normal-feature memory score and a visible-light prediction residual conditioned on a global X-ray descriptor. The paper's MCPF-AD configuration is **`real / robust_mean`**, width 96, normal-validation quantile 0.95. It does not use `robust_max` as the final paper method.

## What is included

| Location | Contents |
|---|---|
| `libad-complementary/` | Frozen research engine, vendored LIBAD components and licenses, ten original split CSVs, anchor ordering, protocols, server-only checks |
| `scripts/reproduce.py` | New server-only dispatcher using explicit local inputs and an external working directory |
| `scripts/start_server.ps1` | ASCII PowerShell convenience launcher |
| `environment/` | Actual server freeze, minimal version pins, conda bootstrap environment |
| `paper_experiments/` | Baselines, FPS fusion, condition/width sensitivity, global/local, padding, bootstrap, group holdout, translations, timing and diagnostics |
| `reference/` | Exact 30 split memberships/order, recorded protocol, source-hash verification and returned result tables |
| `docs/EXPERIMENTS.md` | Complete experiment command map and prerequisites |
| `docs/PAPER_ALIGNMENT.md` | Chinese paper/code audit with copy-ready English corrections |
| `docs/MCPF_AD_PROCESS.md` | Detailed Chinese account of the actual algorithm |
| `CHECKSUMS.sha256` | Public package file inventory |

No raw TIFFs, pretrained weights, feature arrays, trained models, local usernames, credentials or repository secrets are included. The sample identifiers in the split manifests are dataset identifiers.

## Validation status and study scope

The 36 source files recorded in the returned main-run plan match the frozen engine byte-for-byte. Returned server completion records and tables exist for the main and listed supplemental experiments. The new public dispatcher has undergone **static Python/PowerShell syntax, JSON, hash and archive checks only**. No training, inference or metric evaluation was run on the packaging laptop. A clean full server replay of this public package remains to be performed; bitwise equivalence across GPUs, package versions or a freshly extracted cache is not promised.

Four checked supplemental runners (FPS fusion, padding, global/local and complete timing) also match their returned script hashes. Where the local checkout used LF and the server used CRLF, the release restores the recorded line endings without changing the program text. `.gitattributes` preserves byte identity; avoid editor-wide newline conversion before running integrity checks.

The initial suite output metadata names `real/robust_max vs real/dacore` as its primary contrast. Both maximum and mean fusion were computed in that suite. The manuscript focuses on `robust_mean`; later mean-oriented controls and sensitivity studies are recorded as post-hoc. This package preserves that history rather than relabeling the original result as a preregistered mean-fusion confirmation. All 30 splits reuse the same 383 anomalous samples. Earlier LIBAD test results informed development. These results are within-benchmark paired comparisons, not independent confirmation on a new anomaly cohort or a new production batch.

## 1. Environment on the research server

Recorded execution: Windows, Python 3.12.15, NVIDIA RTX A4000, PyTorch 2.5.1+cu118, torchvision 0.20.1+cu118, CUDA 11.8. Driver compatibility and BF16-capable CUDA are required; there is no CPU or precision fallback.

From this directory on the server:

```powershell
conda env create -f environment/environment.yml
conda activate mcpf_ad
python -m pip install torch==2.5.1+cu118 torchvision==0.20.1+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r environment/requirements-core.txt
python -m pip install -r environment/requirements-extraction.txt
# Optional, for plotting/exporting figures:
python -m pip install -r environment/requirements-figures.txt
python scripts/verify_public_release.py
```

`requirements-server-freeze.txt` is the complete environment returned by the server; the smaller requirements files select relevant packages from that record. These install commands have not been tested in a new environment on the laptop. If a recorded wheel is unavailable, obtain it manually or document the replacement environment as a separate reproduction; do not silently change versions. Environment installation downloads software packages, **never datasets or Hugging Face model weights**.

Do **not** run `pip install .[extraction]` in the frozen engine: its historical metadata contains `transformers<5`, whereas the returned server freeze records 5.13.0. The public dispatcher uses the checkout directly through `PYTHONPATH`, so installation of the historical package is unnecessary. The pinned original metadata is kept to preserve experiment source identity.

## 2. Manually obtain data and pretrained weights

Use the relevant access conditions and your university VPN to obtain these files yourself:

* LIBAD dataset: https://huggingface.co/datasets/Evenrose/LIBAD
* LIBAD upstream implementation: https://github.com/evenrose/LIBAD
* DINOv3 ViT-S/16: https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m

Required local model files: `config.json`, `preprocessor_config.json`, `model.safetensors`. Required configuration: `model_type=dinov3_vit`, hidden size 384, patch size 16, four register tokens. Supply the actual model directory; the scripts do not contact Hugging Face or substitute another model.

Dataset layout follows the bundled manifest:

```text
LIBAD/
  <class_name>/
    normal/<sample_name>A.tiff
    normal/<sample_name>B.tiff
    normal/<sample_name>L.tiff
    anomaly/<sample_name>A.tiff
    anomaly/<sample_name>B.tiff
    anomaly/<sample_name>L.tiff
```

Only A, B and low-resolution L are used. High-resolution X-ray images are excluded. There must be 744 entities, each with three observations. Manifest identifiers/order are part of the protocol.

## 3. Main experiment from raw TIFFs

Example server placement: release at `D:/LIBAD_FromScratch/MCPF-AD`; a **separate** fresh working directory at `D:/LIBAD_FromScratch/mcpf_public_run`. Do not use laptop paths on the server.

```powershell
Set-Location 'D:/LIBAD_FromScratch/MCPF-AD'
python -u scripts/reproduce.py main --work-root 'D:/LIBAD_FromScratch/mcpf_public_run' --dataset-root 'D:/LIBAD_FromScratch/dataset/LIBAD' --weights-dir 'D:/ElectrodeResearch/weights/dinov3_vits16' --pilot --server-run
```

This validates all required files, extracts frozen features, then fits the anchor bank/head. The pilot **does not score TEST** or produce the complete experiment. After checking its logs, run the identical command without `--pilot` to continue the full suite. Completed stages are reused only when their receipts, inputs and environment match. Partial stages are preserved and produce an error; the scripts do not silently delete them or invent a completed run.

The raw extraction entry point is included, but exact agreement between a newly extracted complete cache and the published historical cache has not yet been verified on the server. BF16 extraction and batch composition can affect saved FP16 features. Use the original caches for the closest replay of the reported experiment.

## 4. Main experiment from existing frozen features

The original normal-cache directory contains `index.json`, `train_{vis_a,vis_b,xray_l}.npy` and `val_{vis_a,vis_b,xray_l}.npy`. The test-cache directory contains `index.json` and `test_{vis_a,vis_b,xray_l}.npy`. Arrays must retain their original metadata, FP16 dtype and shape `[N,1280,384]`; arbitrary arrays without provenance are rejected.

```powershell
python -u scripts/reproduce.py main --work-root 'D:/LIBAD_FromScratch/mcpf_cache_replay' --normal-cache 'D:/LIBAD_FromScratch/outputs/relation_gate1_s7345_20261102_192822/features' --test-cache 'D:/LIBAD_FromScratch/outputs/conditional_test_s7345_20261102_225351/test_features' --server-run
```

A complete main run fits 30 memory-branch configurations and 96 conditional heads: 30 splits × three conditions plus six additional seed repetitions. It freezes every model and normal-validation calibration before TEST scoring, then writes per-run metrics and tables. Main paper values are the `condition=real, method=robust_mean` rows. The extra seeds are kept separate from the 30 primary splits.

For the condition-input mean-fusion table and width/threshold sensitivity, run `mean-supplement`. For ECDF mean, mean/std and alternative scales, run `fusion-tables`. These use saved branch scores and additional controlled fits as documented in [the experiment map](docs/EXPERIMENTS.md).

## 5. Baselines and supplemental experiments

```powershell
python -u scripts/reproduce.py baselines --work-root 'D:/LIBAD_FromScratch/mcpf_cache_replay' --server-run
python -u scripts/reproduce.py fps-conditional --work-root 'D:/LIBAD_FromScratch/mcpf_cache_replay' --server-run
python -u scripts/reproduce.py mean-supplement --work-root 'D:/LIBAD_FromScratch/mcpf_cache_replay' --server-run
python -u scripts/reproduce.py group-fit --work-root 'D:/LIBAD_FromScratch/mcpf_cache_replay' --server-run
python -u scripts/reproduce.py group-score --work-root 'D:/LIBAD_FromScratch/mcpf_cache_replay' --server-run
```

Use `--source-run` to apply an extension to an existing completed run. Preserve its original absolute cache paths, feature files and environment; some historical integrity checks deliberately include those identities. Do not edit a completed plan to move its inputs. A new full run records its own paths and source fingerprint.

See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for CFM, FBR, PaDiM-R18, padding, global/local controls, bootstrap, diagnostics, translations and end-to-end timing. The paper adapters are comparisons under the declared LIBAD protocol, not reproductions of the original methods on their native datasets.

## Licenses and attribution

Original MCPF-AD orchestration and method code use the MIT notice in `LICENSE`. Vendored LIBAD code and the LIBAD-derived CFM classes retain `libad-complementary/vendor/LICENSE.LIBAD` (BSD-3-Clause). Their provenance is recorded; it is not a blanket claim about every upstream implementation or dependency.

The FBR repository snapshot includes a separate restrictive research/teaching license. Its embedded author-code payload is **not redistributed here**. `paper_experiments/run_libad_fbr30_external.py` is an adapter that requires an explicitly supplied, hash-matching `FBR_ADAPTER_SOURCE.py`; see `third_party/FBR-source-requirements.json` and `third_party/FBR-LICENSE.txt`. This is an adaptation of the original bundled runner and has a new script hash. Do not call the whole release unconditionally MIT-licensed. Software developed by Alma Mater Studiorum - University of Bologna (Italy) and SACMI IMOLA S.C. (Italy). Alma Mater Studiorum - University of Bologna (Italy) and SACMI IMOLA S.C. (Italy), makes no warranties of any kind on the software and shall in no event be liable for damages of any kind in connection with the use and exploitation of the software.

Dataset, pretrained model and other third-party dependency licenses remain with their respective owners. Author names, accepted-paper bibliographic details and the future GitHub URL should be inserted when finalized; no nonexistent DOI or repository is supplied.
