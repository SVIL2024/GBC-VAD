# Analysis scripts (manuscript revision)

CPU-only analyses on the released VadCLIP checkpoints and CLIP features. They
do not modify the released method, checkpoint weights, or `results/`.

## Requirements

- Python 3.8+, torch, numpy, pandas, scikit-learn, scipy (all in `requirements.txt`
  at the repository root)
- VadCLIP checkout including `data/model_{ucf,xd}.pth` and `list/`, passed with
  `--vadclip-root`; `screen_test.py` reads only the committed result files and
  needs no checkout

Run from the repository root. The scripts add `src/` to the Python path
themselves, so `PYTHONPATH` is not needed. Without `--vadclip-root` they use
`E:/program/referCode/VadCLIP-main`, the checkout on the machine where the
committed outputs were produced:

```powershell
python analysis/spectral.py --vadclip-root E:/path/to/VadCLIP-main
```

## Scripts

| Script | What it measures | Cost |
|---|---|---|
| `spectral.py` | Density, row entropy, far-lag mass, effective rank, Dirichlet energy and top eigenvalue share of `A_s`, `A_d`, `A_msdg` (10+10 windows per dataset). | ~2 min |
| `theta_sweep.py --adj-only` | Same statistics for the similarity graph over `theta = 0.50..0.90`. | ~2 min |
| `theta_sweep.py --full` | Full test-set evaluation of the baseline weighting over `theta` (`--dataset ucf`: 0.7/0.6/0.8/0.9; `--dataset xd`: 0.7/0.9). | ~4.5 min/arm |
| `category_breakdown.py` | Frame-level per-category AUC/AP for baseline, DBS, DBS+MSDG on UCF-Crime. | ~5 min/arm |
| `screen_test.py` | Sign concordance, exact binomial test, Spearman correlation and threshold sensitivity of the branch-sign screen on the six host-dataset cases. | instant |

Outputs go to `analysis/out/` (`spectral.json`, `theta_adjacency.jsonl`,
`theta_sweep_ucf.jsonl`, `theta_sweep_xd.jsonl`, `category_ucf.json`,
`screen_test.json`); the `.log` and `.err` files there are the console output
of the runs behind the committed numbers.

Smoke tests use `--max-videos 6`. The `theta=0.7` reproduction check
(`auc1 == 0.8802`) is enforced only on full runs.
