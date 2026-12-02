# GBC-VAD

**Diagnosis-Guided Graph Branch Calibration for CLIP-Based Weakly Supervised Video Anomaly Detection**

This repository releases the inference-time code of GBC-VAD. It is a **training-free** calibration layer on top of the official [VadCLIP](https://github.com/nwpu-zxr/VadCLIP) checkpoint and features. No weights are modified and no new learnable parameters are introduced.

> Chinese note: 本仓库只发布论文对应的方法代码；VadCLIP 官方代码、预训练权重和 CLIP 特征均不包含在本仓库中，请按 VadCLIP 官方说明准备。

## Method

VadCLIP concatenates two GCN branches before its classifier:

- `x1`: content-similarity graph (`cos > 0.7`, thresholded and softmax-normalized);
- `x2`: temporal-distance graph (`exp(-|i-j|/e)`).

Our diagnosis shows that, at inference time, `x1` injects noise while the temporal-distance prior is the useful inductive bias. GBC-VAD therefore applies two calibrations:

1. **DBS (Distance-Branch Suppression)**  
   `w1 = 0`, `w2 = 1.5`.

2. **MSDG (Multi-Scale Distance Graph)**  
   `A(i,j) = alpha * exp(-|i-j|/tau1) + (1-alpha) * exp(-|i-j|/tau2)`  
   with `tau1 = 2.0`, `tau2 = e`, `alpha = 0.5`.

The implementation also retains the negative-control switches used in the manuscript (continuity-gated window attention, adjacency gating, higher-order graphs, row normalization, top-k sparsification). They are disabled by default.

## Reported results

All numbers are obtained from the official VadCLIP checkpoints. The baseline row exactly reproduces the official numbers (UCF AUC1 `0.8802`, XD AP2 `0.8450`).

| Configuration | UCF-Crime AUC1 | XD-Violence AP2 |
|---|---:|---:|
| Official VadCLIP baseline | 0.8802 | 0.8450 |
| DBS | 0.8816 | 0.8492 |
| DBS + MSDG | **0.8816** | **0.8508** |

Machine-readable results are in [`results/results.jsonl`](results/results.jsonl).

### Cross-model transferability

The same inference-time wrapper was applied to two additional detectors that use the same pre-extracted CLIP features. Primary metrics are UCF-Crime AUC1 and XD-Violence AP2.

| Host model | Dataset | Baseline | GBC (DBS+MSDG) | Delta |
|---|---|---:|---:|---:|
| EDSS (in-house, unpublished) | UCF-Crime | 0.8616 | 0.8618 | +0.02 |
| EDSS (in-house, unpublished) | XD-Violence | 0.8396 | 0.8450 | +0.54 |
| [DSANet](https://github.com/lessiYin/DSANet) | UCF-Crime | 0.8770 | 0.8741 | -0.29 |
| DSANet | XD-Violence | 0.8371 | 0.8368 | -0.03 |

EDSS confirms that the calibration transfers within the VadCLIP/EDSS-style dual-GCN family. DSANet defines the boundary. **Disclosure:** EDSS is unpublished work of the same authors; it is an internal replication, not independent external validation. The manuscript describes it as in-house work and treats DSANet as the only published, authorship-independent host. EDSS code and checkpoints are not distributed with this release, so its rows cannot be reproduced from this repository alone; see the reproducibility status below.

Branch isolation (`--branch-ablation`, results in `branch_edss.jsonl` and `branch_dsanet.jsonl`) explains why:

| Host | Dataset | Baseline | Similarity only | Distance only |
|---|---|---:|---:|---:|
| EDSS | UCF AUC1 | 0.8616 | 0.7989 | **0.8627** |
| EDSS | XD AP2 | 0.8396 | 0.5804 | **0.8441** |
| DSANet | UCF AUC1 | **0.8770** | 0.3063 | 0.8741 |
| DSANet | XD AP2 | **0.8371** | 0.5863 | 0.8366 |

The similarity branch is weak as a standalone scorer in both models. The difference is its marginal contribution inside the fused classifier: EDSS `baseline - distance_only = -0.0011 / -0.0045` (harmful), whereas DSANet `+0.0029 / +0.0005` (mildly helpful). DSANet's event/background semantic-alignment losses and normality-refiner consistency co-adapt the classifier to this small complement, so suppressing it loses information. The wider scan in `results/transfer_dsanet_scan.jsonl` found no DSANet configuration that improves both primary metrics.

## Repository layout

```text
GBC-VAD/
  README.md
  LICENSE
  requirements.txt
  .gitignore
  results/
    results.jsonl              # VadCLIP three-arm reproduction
    transfer_edss.jsonl        # EDSS transfer check
    transfer_dsanet.jsonl      # DSANet transfer check
    transfer_dsanet_scan.jsonl # wider DSANet branch-weight scan
    branch_edss.jsonl          # EDSS branch isolation
    branch_dsanet.jsonl        # DSANet branch isolation
  src/gbc/
    __init__.py
    paths.py          # resolves the external VadCLIP checkout
    model.py          # GBCVadCLIP + evaluation utilities
    evaluate.py       # VadCLIP three-arm reproduction entry point
    transfer_eval.py  # transferability harness for EDSS / DSANet
```

## Prerequisites

1. Clone or download the official VadCLIP repository and prepare its features, checkpoints, and `list/` files according to its README:

   ```bash
   git clone https://github.com/nwpu-zxr/VadCLIP.git VadCLIP-main
   ```

   Expected files include:

   ```text
   VadCLIP-main/src/model.py
   VadCLIP-main/data/model_ucf.pth
   VadCLIP-main/data/model_xd.pth
   VadCLIP-main/list/ucf_CLIP_rgbtest.csv
   VadCLIP-main/list/xd_CLIP_rgbtest.csv
   VadCLIP-main/list/gt_ucf.npy
   VadCLIP-main/list/gt.npy
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   pip install git+https://github.com/openai/CLIP.git
   ```

   The second command is the OpenAI CLIP package required by VadCLIP; it is not vendored here.

## Reproduce

Set `VADCLIP_ROOT` to your local VadCLIP checkout:

```bash
export VADCLIP_ROOT=/path/to/VadCLIP-main
export PYTHONPATH=$PWD/src:$PYTHONPATH
python -m gbc.evaluate
```

On Windows (Git Bash), adapt the paths to your own checkout and Python environment:

```bash
export VADCLIP_ROOT=/path/to/VadCLIP-main
export PYTHONPATH=/path/to/GBC-VAD/src:$PYTHONPATH
python -m gbc.evaluate
```

You can also pass the path directly:

```bash
python -m gbc.evaluate --vadclip-root /path/to/VadCLIP-main --device cuda
```

The script rewrites `results/results.jsonl` and prints a summary. Use `--results-dir` to write elsewhere.

To run the cross-model transfer check, prepare an EDSS and/or DSANet checkout with checkpoints and `list/` files, then run:

```bash
python -m gbc.transfer_eval --host edss --host-root /path/to/EDSS
python -m gbc.transfer_eval --host dsanet --host-root /path/to/DSANet
python -m gbc.transfer_eval --host edss --host-root /path/to/EDSS --branch-ablation --out results/branch_edss.jsonl
python -m gbc.transfer_eval --host dsanet --host-root /path/to/DSANet --branch-ablation --out results/branch_dsanet.jsonl
```

The transfer harness needs Python 3.10+ for the EDSS checkpoint loader. Pass `--scan` to reproduce the wider DSANet branch-weight sweep.

### Reproducibility status of the released hosts

| Host | Externally reproducible from this release? | Requirement |
|---|---|---|
| VadCLIP | Yes | Official VadCLIP checkout, checkpoints, CLIP features, `list/` files |
| DSANet | Yes | Public DSANet checkout and its checkpoints |
| EDSS | **No** | Unpublished in-house work; code and checkpoints are not distributed here |

The EDSS values are reported as internal replication evidence only. The negative-control switches in `gbc.model` can be exercised with:

```bash
python -m gbc.model --dataset ucf --rho 0 0.2 0.5 1.0 --mode gate
```

## Scope and limitations

- This is a **diagnostic, training-free** method. It does not claim a new backbone or a learned module.
- The calibration constants (`w1=0`, `w2=1.5`, `tau1=2.0`, `tau2=e`, `alpha=0.5`) were selected through diagnostic analysis on the public benchmarks. For an unbiased evaluation protocol, select them on a held-out validation split and evaluate the test set once.
- The transfer check covers VadCLIP, EDSS, and DSANet only. GBC helps the first two but not DSANet, so it should be read as a calibration of the VadCLIP/EDSS-style dual-GCN path rather than a universal plug-in.
- Only the code is released. Dataset features, checkpoints, and third-party model code remain external inputs and are governed by their original providers.

## Attribution

If you use this code, please cite VadCLIP, on which this release depends:

```bibtex
@inproceedings{wu2024vadclip,
  title={VadCLIP: Adapting Vision-Language Models for Weakly Supervised Video Anomaly Detection},
  author={Wu, Peng and Zhou, Xuerong and Pang, Guansong and Zhou, Lingru and Yan, Qingsen and Wang, Peng and Zhang, Yanning},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={38},
  number={6},
  pages={6074--6082},
  year={2024},
  doi={10.1609/aaai.v38i6.28423}
}
```

The transfer harness builds on an in-house EDSS implementation (unpublished work of the same authors; not distributed with this repository) and on the public [DSANet](https://github.com/lessiYin/DSANet) implementation (Yin et al., AAAI 2026, DOI `10.1609/aaai.v40i14.38191`). Please cite the DSANet paper if you use that host. The EDSS transfer rows are an internal replication check and should not be cited as independent external validation.

## License

MIT. See [LICENSE](LICENSE). Third-party dependencies retain their own licenses.
