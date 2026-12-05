"""Distance-kernel scan: does any MSDG variant help a host at its own optimum?"""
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
    ap.add_argument('--tau1', nargs='+', type=float, default=[0.5, 1.0, 2.0, 3.0, 5.0, 8.0])
    ap.add_argument('--alpha', nargs='+', type=float, default=[0.5])
    ap.add_argument('--w1', type=float, default=1.0)
    ap.add_argument('--w2', type=float, default=1.0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    host_root = Path(args.host_root).expanduser().resolve()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[2] / 'results' / f'kernel_{args.host}.jsonl')

    rows = []
    for ds in args.ds:
        ckpt = (host_root / HOSTS[args.host]['ckpt'][ds]).resolve()
        model, host_args = build_model(args.host, ds, host_root, ckpt, device)
        configure = install_gbc(model, device)
        arms = [('stock', E, E, 1.0)]
        arms += [(f'tau{t:g}_a{a:g}', t, E, a) for a in args.alpha for t in args.tau1]
        for name, t1, t2, a in arms:
            configure(False, args.w1, args.w2, t1, t2, a)
            m = evaluate(model, args.host, ds, host_root, host_args, device)
            row = {'host': args.host, 'dataset': ds, 'arm': name, 'tau1': round(t1, 4),
                   'alpha': a, 'w1': args.w1, 'w2': args.w2, **m}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(f'[ kernel ] wrote {out}')


if __name__ == '__main__':
    main()
