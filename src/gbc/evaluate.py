"""Reproduce the three reported arms of GBC-VAD.

    python -m gbc.evaluate --vadclip-root /path/to/VadCLIP

Arms:
    baseline   : official VadCLIP graph configuration
    dbs        : branch_w1=0, branch_w2=1.5
    dbs_msdg   : dbs + two-scale temporal distance graph
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from gbc import paths as P
from gbc.model import GBCVadCLIP, evaluate

PRIMARY = {'ucf': 'auc1', 'xd': 'ap2'}
OFFICIAL = {'ucf': {'auc1': 0.8802}, 'xd': {'ap2': 0.8450}}
ARMS = [
    ('baseline', 1.0, 1.0, float(np.e), float(np.e), 1.0),
    ('dbs', 0.0, 1.5, float(np.e), float(np.e), 1.0),
    ('dbs_msdg', 0.0, 1.5, 2.0, float(np.e), 0.5),
]


def main():
    ap = argparse.ArgumentParser(description='Evaluate GBC-VAD on UCF-Crime and XD-Violence.')
    ap.add_argument('--vadclip-root', default=None,
                    help='Path to the official VadCLIP checkout (or set VADCLIP_ROOT).')
    ap.add_argument('--results-dir', default=None,
                    help='Directory for results.jsonl (default: <repo>/results).')
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = ap.parse_args()

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    p = P.resolve(args.vadclip_root, args.results_dir)
    print(f'[gbc] VadCLIP root : {p.vadclip_root}', flush=True)
    print(f'[gbc] results dir  : {p.results_dir}', flush=True)
    print(f'[gbc] device       : {device}', flush=True)

    results = []
    for ds in ['ucf', 'xd']:
        model = GBCVadCLIP(ds, device, vadclip_root=args.vadclip_root,
                           results_dir=args.results_dir)
        for name, w1, w2, t1, t2, alpha in ARMS:
            model.branch_w1, model.branch_w2 = w1, w2
            model.dist_tau, model.dist_tau2, model.dist_alpha = t1, t2, alpha
            m = evaluate(model, ds, device, p)
            row = {'dataset': ds, 'arm': name, 'w1': w1, 'w2': w2,
                   'tau1': round(t1, 4), 'tau2': round(t2, 4),
                   'alpha': alpha, **m}
            results.append(row)
            print(json.dumps(row), flush=True)

    out_file = p.results_dir / 'results.jsonl'
    with open(out_file, 'w', encoding='utf-8') as f:
        for r in results:
            f.write(json.dumps(r) + '\n')

    print('\nSUMMARY')
    for ds in ['ucf', 'xd']:
        key = PRIMARY[ds]
        rows = {r['arm']: r for r in results if r['dataset'] == ds}
        base, dbs, ours = rows['baseline'], rows['dbs'], rows['dbs_msdg']
        reproduced = abs(base[key] - OFFICIAL[ds][key]) < 1e-4
        print(f'{ds} {key}: official/base {base[key]:.4f} '
              f'(reproduced={reproduced}) -> DBS {dbs[key]:.4f} -> '
              f'DBS+MSDG {ours[key]:.4f} '
              f'(total {100 * (ours[key] - base[key]):+.2f} pts)')
    print(f'\n[ gbc ] wrote {out_file}')


if __name__ == '__main__':
    main()
