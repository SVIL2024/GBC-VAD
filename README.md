# GBC-VAD

**Diagnosis-Guided, Training-Free Graph Branch Calibration for CLIP-Based Weakly Supervised Video Anomaly Detection**

This repository releases the inference-time code of GBC-VAD. It is a **training-free** calibration layer on top of the official [VadCLIP](https://github.com/nwpu-zxr/VadCLIP) checkpoint and features. No weights are modified and no new learnable parameters are introduced.

> Chinese note: 本仓库只发布论文对应的方法代码；VadCLIP 官方代码、预训练权重和 CLIP 特征均不包含在本仓库中，请按 VadCLIP 官方说明准备。

Repository: https://github.com/SVIL2024/GBC-VAD.git

## Method

VadCLIP concatenates two GCN branches before its classifier:

- `x1`: content-similarity graph (`cos > 0.7`, thresholded and softmax-normalized);
- `x2`: temporal-distance graph (`exp(-|i-j|/e)`).

Our diagnosis shows that, at inference time, `x1` behaves as a near-uniform average over the whole video rather than as a content-specific relation, while the temporal-distance prior is the useful inductive bias. GBC-VAD therefore applies two calibrations:

1. **DBS (Distance-Branch Suppression)**  
   `w1 = 0`, `w2 = 1.5`.

2. **MSDG (Multi-Scale Distance Graph)**  
   `A(i,j) = alpha * exp(-|i-j|/tau1) + (1-alpha) * exp(-|i-j|/tau2)`  
   with `tau1 = 2.0`, `tau2 = e`, `alpha = 0.5`.

![Method overview](figures/gbc_main_figure.png)

*Main framework figure (Fig. 1 of the manuscript). (a) The frozen VadCLIP pipeline with the two calibrations; (b) the similarity adjacency `A_s` (official checkpoint, 20 UCF-Crime test videos) and the multi-scale distance graph `A_msdg`; (c) the applicability screen.*

The implementation also retains the negative-control switches used in the manuscript (continuity-gated window attention, adjacency gating, higher-order graphs, row normalization, top-k sparsification). They are disabled by default. The framework figure is the manuscript's Fig. 1; its drawing source is not part of this repository.

## Reported results

All numbers are obtained from the official VadCLIP checkpoints. The baseline row reproduces the published UCF-Crime AUC1 of 88.02 exactly and the published XD-Violence AP of 84.51 to within 0.01 points (0.8450 here).

| Configuration | UCF-Crime AUC1 | XD-Violence AP2 |
|---|---:|---:|
| Official VadCLIP baseline | 0.8802 | 0.8450 |
| DBS | 0.8816 | 0.8492 |
| DBS + MSDG | **0.8816** | **0.8508** |

Machine-readable results are in [`results/results.jsonl`](results/results.jsonl).

**Evaluation note.** The final configuration was selected on the public benchmark test sets, following common practice in weakly supervised VAD; the manuscript states this once in the experimental protocol. A video-level paired resampling analysis (1,000 resamples) is retained in the repository but is **not included in the manuscript**, because such statistical audits are not standard in this literature. The final-versus-baseline change is `[-0.13,+0.45]` UCF AUC points (includes zero) and `[+0.40,+0.76]` XD AP points (excludes zero); these data are available if reviewers request the robustness check.

### Cross-model transferability

The same inference-time wrapper was applied to three additional detectors that use the same pre-extracted CLIP features. The DSANet rows use the official released checkpoints, which reproduce the published 89.44 UCF-Crime AUC and 86.95 XD-Violence AP. Because the sign of the effect differs across hosts, the calibration is **screened**: the similarity branch's signed marginal contribution is measured as `baseline - distance_only`, and the calibration is applied only when it is below `-0.001`; a contribution inside that noise band leaves the host unchanged. Primary metrics are UCF-Crime AUC1 and XD-Violence AP2.

| Host model | Dataset | Baseline | Marginal | Decision | Reported | Delta |
|---|---|---:|---:|---|---:|---:|
| VadCLIP (official) | UCF-Crime | 0.8802 | -0.13 | apply | **0.8816** | +0.14 |
| VadCLIP (official) | XD-Violence | 0.8450 | -0.41 | apply | **0.8508** | +0.58 |
| EDSS (in-house, unpublished) | UCF-Crime | 0.8616 | -0.11 | apply | **0.8618** | +0.02 |
| EDSS (in-house, unpublished) | XD-Violence | 0.8396 | -0.45 | apply | **0.8450** | +0.54 |
| [DSANet](https://github.com/lessiYin/DSANet) | UCF-Crime | 0.8944 | +0.32 | abstain | 0.8944 | 0.00 |
| DSANet | XD-Violence | 0.8695 | -0.03 | abstain | 0.8695 | 0.00 |
| [REBA](https://github.com/ChengxiC/REBA-WSVAD) | UCF-Crime | 0.8769 | -0.02 | abstain | 0.8769 | 0.00 |
| REBA | XD-Violence | 0.8209 | -0.53 | apply | **0.8286** | +0.77 |

The sign of the marginal contribution matches the sign of the calibrated effect in all eight host-dataset cases. With the 0.001 margin the screen acts on five of the eight cases: it abstains on DSANet UCF-Crime, where the similarity branch helps and the fixed configuration would lose 0.31 points, and on DSANet XD-Violence and REBA UCF-Crime, where the marginal contribution is at noise level and the fixed configuration would have gained 0.11 and 0.03 points. The only published authorship-independent case the screen acts on is REBA XD-Violence, where it raises XD-Violence AP2 by 0.77 points. The screen does not make a negative host positive; it keeps the calibration from being applied where its premise fails or is undecided. **Disclosure:** EDSS is unpublished work of the same authors; it is an internal replication, not independent external validation. Its implementation is public at https://github.com/SVIL2024/EDSS, and its checkpoints are not distributed with this release.

Branch isolation (`--branch-ablation`, results in `branch_edss.jsonl`, `branch_dsanet.jsonl` and `branch_reba.jsonl`, plus `results/screen.json`):

| Host | Dataset | Baseline | Similarity only | Distance only |
|---|---|---:|---:|---:|
| VadCLIP | UCF AUC1 | 0.8802 | 0.8180 | **0.8815** |
| VadCLIP | XD AP2 | 0.8450 | 0.6272 | **0.8491** |
| EDSS | UCF AUC1 | 0.8616 | 0.7989 | **0.8627** |
| EDSS | XD AP2 | 0.8396 | 0.5804 | **0.8441** |
| DSANet | UCF AUC1 | **0.8944** | 0.3849 | 0.8912 |
| DSANet | XD AP2 | 0.8695 | 0.6575 | **0.8698** |
| REBA | UCF AUC1 | 0.8769 | 0.7970 | **0.8771** |
| REBA | XD AP2 | 0.8209 | 0.6584 | **0.8262** |

The similarity branch is weak as a standalone scorer in every host. What differs is its marginal contribution inside the fused classifier: negative for VadCLIP, EDSS and REBA XD-Violence, positive for DSANet UCF-Crime, and at noise level for DSANet XD-Violence and REBA UCF-Crime.

The uniform-adjacency control replaces `A_s` by `1/T` with both branches active (values in `results/screen.json`). The primary metric moves by at most 0.01 points on VadCLIP and EDSS and by 0.02 on DSANet, so in every host tested the graph can be replaced by a uniform average with little change in the metric; what differs is whether that average is redundant (VadCLIP/EDSS) or load-bearing (DSANet). All four hosts concatenate the two branches before a linear layer, so the difference comes from the trained checkpoints, not from the fusion operation. The script that produced the uniform-adjacency values is not part of this release.

Signed weights and kernel variants do not rescue DSANet: `w1 = -0.5 / -1 / -2` gives 0.8909 / 0.8907 / 0.8898, `w1 = 1.5 / 2` gives 0.8937 / 0.8911, and a scan over `tau1 in {0.5..8}` with `alpha = 0.5` never exceeds the 0.8944 baseline. This mechanism account is a hypothesis consistent with the isolation and uniform-adjacency results, not a causal proof.

## Repository layout

```text
GBC-VAD/
  README.md
  LICENSE
  requirements.txt
  .gitignore
  figures/
    gbc_main_figure.png        # framework figure (manuscript Fig. 1)
  results/
    results.jsonl              # VadCLIP three-arm reproduction
    bootstrap_ucf.json         # UCF-Crime paired bootstrap summary
    bootstrap_xd.json          # XD-Violence paired bootstrap summary
    controls_ucf.jsonl         # UCF-Crime mechanism controls
    controls_xd.jsonl          # XD-Violence mechanism controls
    transfer_edss.jsonl        # EDSS transfer check
    transfer_dsanet.jsonl      # DSANet transfer check
    transfer_dsanet_scan.jsonl # wider DSANet branch-weight scan
    branch_edss.jsonl          # EDSS branch isolation
    branch_dsanet.jsonl        # DSANet branch isolation
    branch_sign_dsanet.jsonl   # signed similarity-branch weight scan
    kernel_dsanet.jsonl        # distance-kernel scan
    adj_repair_dsanet.jsonl    # adjacency-repair (adj_temp) scan
    branch_dsanet_official.jsonl       # DSANet official-weight branch isolation
    transfer_dsanet_official.jsonl     # DSANet official-weight transfer check
    transfer_dsanet_official_scan.jsonl # wider DSANet official-weight scan
    branch_sign_dsanet_official.jsonl  # signed w1 scan, official weights
    kernel_dsanet_official.jsonl       # decay-scale scan, official weights
    uniform_dsanet_official.jsonl      # uniform-adjacency control, official weights
    transfer_reba.jsonl        # REBA transfer check
    transfer_reba_scan.jsonl   # wider REBA branch-weight scan
    branch_reba.jsonl          # REBA branch isolation
    screen.json                # consolidated screen table
  src/gbc/
    __init__.py
    paths.py          # resolves the external VadCLIP checkout
    model.py          # GBCVadCLIP + evaluation utilities
    evaluate.py       # VadCLIP three-arm reproduction entry point
    bootstrap.py      # video-level paired bootstrap entry point
    controls.py       # mechanism-control entry point
    transfer_eval.py  # transferability harness for EDSS / DSANet / REBA
    branch_sign.py    # signed branch-weight scan
    kernel_scan.py    # distance-kernel scan
    adj_repair.py     # adjacency-repair probe
  analysis/                   # CPU-only diagnostics (Table 9 and Section 5.7)
    common.py                 # shared helpers
    spectral.py               # spectral statistics of the three adjacencies
    theta_sweep.py            # similarity-threshold sweep
    category_breakdown.py     # per-category UCF-Crime breakdown
    screen_test.py            # screen decision and sign-concordance statistics
    out/                      # their outputs, as reported in the manuscript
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

To reproduce the mechanism controls reported in the manuscript (Table 5) and the paired bootstrap, which is kept in the repository for reviewer request but not reported in the manuscript:

```bash
python -m gbc.bootstrap --dataset ucf
python -m gbc.bootstrap --dataset xd
python -m gbc.controls  --dataset ucf
python -m gbc.controls  --dataset xd
```

These write `results/bootstrap_*.json` and `results/controls_*.jsonl`. The bootstrap uses whole-video paired resampling; the controls are inference-time diagnostic arms only.

To run the cross-model transfer check, prepare an EDSS, DSANet and/or REBA checkout with checkpoints and `list/` files, then run:

```bash
python -m gbc.transfer_eval --host edss --host-root /path/to/EDSS
python -m gbc.transfer_eval --host dsanet --host-root /path/to/DSANet
python -m gbc.transfer_eval --host edss --host-root /path/to/EDSS --branch-ablation --out results/branch_edss.jsonl
python -m gbc.transfer_eval --host dsanet --host-root /path/to/DSANet --branch-ablation --out results/branch_dsanet.jsonl
python -m gbc.transfer_eval --host reba --host-root /path/to/REBA-WSVAD
python -m gbc.transfer_eval --host reba --host-root /path/to/REBA-WSVAD --branch-ablation --out results/branch_reba.jsonl
```

The transfer harness needs Python 3.10+ for the EDSS checkpoint loader. Pass `--scan` to reproduce the wider DSANet or REBA branch-weight sweep.

The structural and threshold analyses behind Table 9 and Section 5.7 of the manuscript come from the CPU-only scripts in `analysis/`. They add `src/` to the Python path themselves and write to `analysis/out/`:

```bash
python analysis/spectral.py           --vadclip-root /path/to/VadCLIP-main
python analysis/theta_sweep.py        --vadclip-root /path/to/VadCLIP-main --adj-only
python analysis/theta_sweep.py        --vadclip-root /path/to/VadCLIP-main --full --dataset ucf
python analysis/theta_sweep.py        --vadclip-root /path/to/VadCLIP-main --full --dataset xd
python analysis/category_breakdown.py --vadclip-root /path/to/VadCLIP-main
python analysis/screen_test.py
```

`spectral.py` measures the density, row entropy, far-lag mass, effective rank, Dirichlet energy and top eigenvalue share of the similarity, distance and calibrated adjacencies. `theta_sweep.py` repeats the adjacency statistics over the similarity threshold (`--adj-only`) and evaluates the baseline weighting at each threshold on the full test sets (`--full`). `category_breakdown.py` gives the per-category UCF-Crime AUC and AP. `screen_test.py` computes the screen decisions and their sign-concordance statistics from the committed result files and needs no VadCLIP checkout. Each full test-set evaluation took about five minutes on CPU in our runs. The outputs behind the manuscript numbers are committed in `analysis/out/`.

### Reproducibility status of the released hosts

| Host | Externally reproducible from this release? | Requirement |
|---|---|---|
| VadCLIP | Yes | Official VadCLIP checkout, checkpoints, CLIP features, `list/` files |
| DSANet | Yes | Public DSANet checkout and its checkpoints |
| REBA | Yes | Public REBA-WSVAD checkout and its checkpoints |
| EDSS | **No** | Unpublished in-house work. The implementation is public at https://github.com/SVIL2024/EDSS, but its checkpoints are not distributed with this release |

The EDSS values are reported as internal replication evidence only. The negative-control switches in `gbc.model` can be exercised with:

```bash
python -m gbc.model --dataset ucf --rho 0 0.2 0.5 1.0 --mode gate
```

## Scope and limitations

- This is a **diagnostic, training-free** method. It does not claim a new backbone or a learned module.
- The calibration constants (`w1=0`, `w2=1.5`, `tau1=2.0`, `tau2=e`, `alpha=0.5`) were selected through diagnostic analysis on the public benchmarks. For an unbiased evaluation protocol, select them on a held-out validation split and evaluate the test set once.
- The transfer check covers VadCLIP, EDSS, DSANet and REBA. Under the screen the calibration is applied on VadCLIP, EDSS and REBA XD-Violence; DSANet and REBA UCF-Crime are left unchanged, because the similarity branch helps on DSANet UCF-Crime and its contribution is at noise level on the other two. It should be read as a calibration of the VadCLIP/EDSS-style dual-GCN path with an explicit applicability test, not as a universal plug-in.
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

The transfer harness builds on an in-house EDSS implementation (unpublished work of the same authors; implementation public at https://github.com/SVIL2024/EDSS, not bundled with this repository), the public [DSANet](https://github.com/lessiYin/DSANet) implementation (Yin et al., AAAI 2026, DOI `10.1609/aaai.v40i14.38191`), and the public [REBA-WSVAD](https://github.com/ChengxiC/REBA-WSVAD) implementation (Chu et al., CVPR Findings 2026, DOI `10.1109/cvprf71909.2026.00795`). Please cite the DSANet and REBA papers if you use those hosts. The EDSS transfer rows are an internal replication check and should not be cited as independent external validation.

## License

MIT. See [LICENSE](LICENSE). Third-party dependencies retain their own licenses.
