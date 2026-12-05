"""Uniform-adjacency control for the DSANet transfer host.

Replaces the content-similarity adjacency with a uniform 1/L matrix while
keeping both graph branches and all learned weights unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gbc.transfer_eval import HOSTS, build_model, evaluate


def install_uniform(model):
    def uniform(x, seq_len):
        batch, length, _ = x.shape
        adj = torch.zeros(batch, length, length, device=x.device, dtype=x.dtype)
        for i in range(batch):
            valid = int(seq_len[i]) if seq_len is not None else length
            adj[i, :valid, :valid] = 1.0 / valid
        return adj

    object.__setattr__(model, 'adj4', uniform)


def main():
    parser = argparse.ArgumentParser(description='Uniform-adjacency control.')
    parser.add_argument('--host', default='dsanet')
    parser.add_argument('--host-root', required=True)
    parser.add_argument('--ds', nargs='+', choices=['ucf', 'xd'], default=['ucf', 'xd'])
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = parser.parse_args()

    host_root = Path(args.host_root).expanduser().resolve()
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in args.ds:
        ckpt = (host_root / HOSTS[args.host]['ckpt'][ds]).resolve()
        model, host_args = build_model(args.host, ds, host_root, ckpt, device)
        baseline = evaluate(model, args.host, ds, host_root, host_args, device)
        rows.append({'host': args.host, 'dataset': ds, 'arm': 'baseline', **baseline})
        install_uniform(model)
        uniform = evaluate(model, args.host, ds, host_root, host_args, device)
        rows.append({'host': args.host, 'dataset': ds, 'arm': 'uniform', **uniform})
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    with open(out, 'w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row) + '\n')
    for row in rows:
        print(json.dumps(row), flush=True)
    print(f'\n[ uniform ] wrote {out}')


if __name__ == '__main__':
    main()
