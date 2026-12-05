"""Adjacency-repair probe: normalise a degenerate similarity adjacency at inference.

The content-similarity adjacency of CLIP-feature detectors is built as
``softmax(threshold(cos, 0.7))``.  When almost every pair exceeds the
threshold the softmax degenerates into a near-uniform average.  One way to
remove that degeneracy is to *suppress* the branch (DBS).  Another is to
*repair* the adjacency by removing its row-wise common mode and rescaling by
the row standard deviation before the softmax, which is what a host with an
``adj_temp`` knob (DSANet) already supports.

This script evaluates repair alone and repair combined with branch weights,
without touching any learned weight.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gbc.transfer_eval import HOSTS, build_model, evaluate, install_gbc

E = float(np.e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', choices=sorted(HOSTS), required=True)
    ap.add_argument('--host-root', required=True)
    ap.add_argument('--ds', nargs='+', choices=['ucf', 'xd'], default=['ucf'])
    ap.add_argument('--adj-temp', nargs='+', type=float,
                    default=[0.0, 0.05, 0.1, 0.2, 0.5])
    ap.add_argument('--arms', default='baseline',
                    help="comma list of w1:w2 pairs, e.g. 1:1,0:1.5")
    ap.add_argument('--msdg', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    host_root = Path(args.host_root).expanduser().resolve()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[2] / 'results'
        / f'adj_repair_{args.host}.jsonl')

    pairs = [tuple(float(x) for x in a.split(':')) for a in args.arms.split(',')]
    rows = []
    for ds in args.ds:
        ckpt = (host_root / HOSTS[args.host]['ckpt'][ds]).resolve()
        model, host_args = build_model(args.host, ds, host_root, ckpt, device)
        configure = install_gbc(model, device)
        has_knob = hasattr(model, 'adj_temp')
        for t in args.adj_temp:
            if t == 0.0:
                continue
            if not has_knob:
                print(f'[skip] {args.host} has no adj_temp knob')
                break
            model.adj_temp = float(t)
            for w1, w2 in pairs:
                t1, t2, a = (2.0, E, 0.5) if args.msdg else (E, E, 1.0)
                configure(False, w1, w2, t1, t2, a)
                m = evaluate(model, args.host, ds, host_root, host_args, device)
                row = {'host': args.host, 'dataset': ds, 'adj_temp': t,
                       'w1': w1, 'w2': w2, 'msdg': args.msdg, **m}
                rows.append(row)
                print(json.dumps(row), flush=True)
        model.adj_temp = 0.0
        for w1, w2 in pairs:
            configure(False, w1, w2, E, E, 1.0)
            m = evaluate(model, args.host, ds, host_root, host_args, device)
            row = {'host': args.host, 'dataset': ds, 'adj_temp': 0.0,
                   'w1': w1, 'w2': w2, 'msdg': False, **m}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(f'[ adj-repair ] wrote {out}')


if __name__ == '__main__':
    main()
