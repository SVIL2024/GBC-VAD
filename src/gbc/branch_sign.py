"""Signed branch-weight scan across hosts.

DBS fixes ``w1 = 0``.  This script asks whether the *sign* of the similarity
branch weight should instead follow the branch's measured marginal
contribution, which differs between hosts.

Usage::

    python -m gbc.branch_sign --host dsanet --host-root E:/program/DSANet --ds ucf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gbc.transfer_eval import HOSTS, build_model, evaluate, install_gbc

E = float(np.e)


def arms_for(w2_values, msdg):
    arms = []
    for w2 in w2_values:
        for w1 in (-2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
            name = f"w1_{w1:+.2f}_w2_{w2:.1f}" + ("_msdg" if msdg else "")
            t1, t2, a = (2.0, E, 0.5) if msdg else (E, E, 1.0)
            arms.append((name, False, w1, w2, t1, t2, a))
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', choices=sorted(HOSTS), required=True)
    ap.add_argument('--host-root', required=True)
    ap.add_argument('--ds', nargs='+', choices=['ucf', 'xd'], default=['ucf'])
    ap.add_argument('--w2', nargs='+', type=float, default=[1.0])
    ap.add_argument('--msdg', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    host_root = Path(args.host_root).expanduser().resolve()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[2] / 'results'
        / f'branch_sign_{args.host}{"_msdg" if args.msdg else ""}.jsonl')

    rows = []
    for ds in args.ds:
        ckpt = (host_root / HOSTS[args.host]['ckpt'][ds]).resolve()
        model, host_args = build_model(args.host, ds, host_root, ckpt, device)
        configure = install_gbc(model, device)
        for name, plain, w1, w2, t1, t2, a in arms_for(args.w2, args.msdg):
            configure(plain, w1, w2, t1, t2, a)
            m = evaluate(model, args.host, ds, host_root, host_args, device)
            row = {'host': args.host, 'dataset': ds, 'arm': name, 'w1': w1,
                   'w2': w2, 'tau1': round(t1, 4), 'tau2': round(t2, 4),
                   'alpha': a, **m}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(f'[ branch-sign ] wrote {out}')


if __name__ == '__main__':
    main()
