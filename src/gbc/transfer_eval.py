"""Transferability check of GBC-VAD on other CLIP-feature VAD models.

This script does not modify third-party repositories. It loads an existing
checkpoint, installs a minimal inference-time wrapper around the two GCN
branches, and evaluates three arms:

    baseline   : untouched host model
    dbs        : similarity branch off, distance branch x1.5
    dbs_msdg   : dbs + two-scale temporal distance graph

Supported hosts: ``edss``, ``dsanet`` and ``reba``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

HOSTS = {
    'edss': {
        'class': 'CLIPVAD',
        'ckpt': {'ucf': 'model/best_ucf.pth', 'xd': 'model/best_xd.pth'},
        'score': 'softmax',
    },
    'dsanet': {
        'class': 'DSANet',
        'ckpt': {'ucf': 'model/ucf_base_s789.pth', 'xd': 'model/xd_base_s789.pth'},
        'score': 'hierarchical',
    },
    'reba': {
        'class': 'MoeClipVAD',
        'src': '.',
        'ckpt': {'ucf': 'model/model_ucf.pth', 'xd': 'model/model_xd.pth'},
        'score': 'softmax',
        'alpha': {'ucf': 0.2, 'xd': 0.1},
        'units': ['expert_s1', 'expert_s2', 'expert_s3'],
    },
}

UCF_MAP = {'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson',
           'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion',
           'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery',
           'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing',
           'Vandalism': 'Vandalism'}
XD_MAP = {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot',
          'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'}

ARMS = [
    ('baseline', True, 1.0, 1.0, float(np.e), float(np.e), 1.0),
    ('dbs', False, 0.0, 1.5, float(np.e), float(np.e), 1.0),
    ('dbs_msdg', False, 0.0, 1.5, 2.0, float(np.e), 0.5),
]

BRANCH_ARMS = [
    ('baseline', True, 1.0, 1.0, float(np.e), float(np.e), 1.0),
    ('similarity_only', False, 1.0, 0.0, float(np.e), float(np.e), 1.0),
    ('distance_only', False, 0.0, 1.0, float(np.e), float(np.e), 1.0),
    ('dbs', False, 0.0, 1.5, float(np.e), float(np.e), 1.0),
    ('dbs_msdg', False, 0.0, 1.5, 2.0, float(np.e), 0.5),
]

SCAN_ARMS = [
    ('baseline', True, 1.0, 1.0, float(np.e), float(np.e), 1.0),
    ('msdg_only', False, 1.0, 1.0, 2.0, float(np.e), 0.5),
    ('w2_1.5', False, 1.0, 1.5, float(np.e), float(np.e), 1.0),
    ('w2_1.5_msdg', False, 1.0, 1.5, 2.0, float(np.e), 0.5),
    ('w1_0.5_w2_1.5', False, 0.5, 1.5, float(np.e), float(np.e), 1.0),
    ('w1_0.5_w2_1.5_msdg', False, 0.5, 1.5, 2.0, float(np.e), 0.5),
    ('dbs', False, 0.0, 1.5, float(np.e), float(np.e), 1.0),
    ('dbs_msdg', False, 0.0, 1.5, 2.0, float(np.e), 0.5),
]


def load_host_model(host_root: Path, host: str):
    src = host_root / HOSTS[host].get('src', 'src')
    if not src.is_dir():
        raise FileNotFoundError(f"Missing host src directory: {src}")
    shim = host_root / '_win_shim'
    if shim.is_dir() and str(shim) not in sys.path:
        sys.path.insert(0, str(shim))
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    target = src / 'model.py'
    spec = importlib.util.spec_from_file_location('gbc_transfer_host_model', target)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    cls = getattr(module, HOSTS[host]['class'])
    return cls


def install_gbc(model, device):
    """Install configurable branch weights and distance graph, without weight edits."""
    cfg = dict(plain=True, w1=1.0, w2=1.0,
               tau1=float(np.e), tau2=float(np.e), alpha=1.0)

    def wrap_unit(unit):
        orig_gc2, orig_gc4, orig_disadj = unit.gc2, unit.gc4, unit.disAdj

        def gc2(x, adj):
            if cfg['plain']:
                return orig_gc2(x, adj)
            return cfg['w1'] * orig_gc2(x, adj)

        def gc4(x, adj):
            if cfg['plain']:
                return orig_gc4(x, adj)
            return cfg['w2'] * orig_gc4(x, adj)

        def disadj(batch_size, max_seqlen):
            if cfg['plain'] or cfg['alpha'] == 1.0 and cfg['tau1'] == cfg['tau2']:
                return orig_disadj(batch_size, max_seqlen)
            idx = torch.arange(max_seqlen, device=device)
            dist = (idx[:, None] - idx[None, :]).abs().float()
            adj = (cfg['alpha'] * torch.exp(-dist / cfg['tau1'])
                   + (1.0 - cfg['alpha']) * torch.exp(-dist / cfg['tau2']))
            return adj.unsqueeze(0).expand(batch_size, -1, -1)

        # Use object.__setattr__ so PyTorch keeps the original modules registered
        # in state_dict while instance lookup resolves to the lightweight wrappers.
        object.__setattr__(unit, 'gc2', gc2)
        object.__setattr__(unit, 'gc4', gc4)
        object.__setattr__(unit, 'disAdj', disadj)

    for unit in getattr(model, '_gbc_units', [model]):
        wrap_unit(unit)

    def configure(plain, w1, w2, tau1, tau2, alpha):
        cfg.update(plain=plain, w1=w1, w2=w2,
                   tau1=tau1, tau2=tau2, alpha=alpha)

    return configure


def refine_scores_hierarchical(logits_mlp, logits_align, temp):
    epsilon = 1e-12
    total_abn = torch.sigmoid(logits_mlp / temp)
    total_nor = 1.0 - total_abn
    p_align = F.softmax(logits_align / temp, dim=1)
    p_abn = p_align[:, 1:]
    p_abn = p_abn / (p_abn.sum(dim=1, keepdim=True) + epsilon)
    return torch.cat([total_nor, total_abn * p_abn], dim=1)


@torch.no_grad()
def evaluate(model, host, ds, host_root, args, device):
    from utils.dataset import UCFDataset, XDDataset
    from utils.tools import get_batch_mask, get_prompt_text

    label_map = UCF_MAP if ds == 'ucf' else XD_MAP
    test_list = host_root / 'list' / ('ucf_CLIP_rgbtest.csv' if ds == 'ucf'
                                      else 'xd_CLIP_rgbtest.csv')
    gt_path = host_root / 'list' / ('gt_ucf.npy' if ds == 'ucf' else 'gt.npy')
    dataset = (UCFDataset if ds == 'ucf' else XDDataset)(
        256, str(test_list), True, label_map)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    gt = np.load(gt_path)
    prompt_text = get_prompt_text(label_map)

    p1s, p2s = [], []
    for item in loader:
        visual = item[0].squeeze(0)
        length = int(item[2])
        len_cur = length
        if len_cur < 256:
            visual = visual.unsqueeze(0)
        visual = visual.to(device)

        lengths = torch.zeros(int(length / 256) + 1)
        rem = length
        for j in range(int(length / 256) + 1):
            if j == 0 and length < 256:
                lengths[j] = length
            elif j == 0 and length > 256:
                lengths[j] = 256
                rem -= 256
            elif rem > 256:
                lengths[j] = 256
                rem -= 256
            else:
                lengths[j] = rem
        lengths = lengths.to(int)
        pm = get_batch_mask(lengths, 256).to(device)

        if host == 'dsanet':
            out = model(visual, pm, prompt_text, lengths, args.DNP_use)
            logits1, logits2 = out[1], out[2]
        else:
            _, logits1, logits2 = model(visual, pm, prompt_text, lengths)

        logits1 = logits1.reshape(logits1.shape[0] * logits1.shape[1], logits1.shape[2])
        logits2 = logits2.reshape(logits2.shape[0] * logits2.shape[1], logits2.shape[2])

        if host == 'dsanet':
            probs = refine_scores_hierarchical(
                logits1[:len_cur], logits2[:len_cur], args.temp)
            prob2 = 1 - probs[:, 0]
        else:
            prob2 = 1 - logits2[:len_cur].softmax(dim=-1)[:, 0]
        prob1 = torch.sigmoid(logits1[:len_cur].squeeze(-1))
        p1s.append(prob1.cpu().numpy())
        p2s.append(prob2.cpu().numpy())

    f1 = np.repeat(np.concatenate(p1s), 16)
    f2 = np.repeat(np.concatenate(p2s), 16)
    g = gt[:len(f1)]
    return {
        'auc1': round(float(roc_auc_score(g, f1)), 4),
        'ap1': round(float(average_precision_score(g, f1)), 4),
        'auc2': round(float(roc_auc_score(g, f2)), 4),
        'ap2': round(float(average_precision_score(g, f2)), 4),
    }


def build_model(host, ds, host_root, ckpt, device):
    cls = load_host_model(host_root, host)
    cfg = {'ucf': (14, 2, 8), 'xd': (7, 1, 64)}[ds]
    classes, layers, window = cfg
    common = (classes, 512, 256, 512, 1, layers, window, 10, 10)
    args = None
    if host == 'dsanet':
        option_mod = importlib.import_module('ucf_option' if ds == 'ucf' else 'xd_option')
        args = option_mod.parser.parse_args([])
        args.model_path = str(ckpt)
        args.DNP_use = True
        model = cls(*common, args, device)
        state = torch.load(ckpt, map_location='cpu')
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        model.load_state_dict(state)
    elif host == 'reba':
        alpha = HOSTS[host]['alpha'][ds]
        model = cls(*common, alpha, device)
        state = torch.load(ckpt, map_location='cpu')
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        model.load_state_dict(state)
        units = [getattr(model, n) for n in HOSTS[host]['units']]
        object.__setattr__(model, '_gbc_units', units)
    else:
        from utils.runner import load_checkpoint
        model = cls(*common, device)
        load_checkpoint(model, str(ckpt), device=device)

    model.to(device)
    model.eval()
    return model, args


def main():
    ap = argparse.ArgumentParser(description='GBC-VAD transferability check.')
    ap.add_argument('--host', choices=sorted(HOSTS), required=True)
    ap.add_argument('--host-root', required=True, help='Root of the host VAD repository.')
    ap.add_argument('--ds', nargs='+', choices=['ucf', 'xd'], default=['ucf', 'xd'])
    ap.add_argument('--ckpt-ucf', default=None)
    ap.add_argument('--ckpt-xd', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    ap.add_argument('--scan', action='store_true', help='Run the wider branch-weight scan.')
    ap.add_argument('--branch-ablation', action='store_true',
                    help='Run similarity-only / distance-only branch ablation.')
    args = ap.parse_args()

    host_root = Path(args.host_root).expanduser().resolve()
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    out = Path(args.out).expanduser().resolve() if args.out else (
        Path(__file__).resolve().parents[2] / 'results' / f'transfer_{args.host}.jsonl')
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in args.ds:
        ckpt_arg = getattr(args, f'ckpt_{ds}')
        ckpt = (Path(ckpt_arg).expanduser().resolve() if ckpt_arg
                else (host_root / HOSTS[args.host]['ckpt'][ds]).resolve())
        model, host_args = build_model(args.host, ds, host_root, ckpt, device)
        configure = install_gbc(model, device)
        if args.scan:
            arms = SCAN_ARMS
        elif args.branch_ablation:
            arms = BRANCH_ARMS
        else:
            arms = ARMS
        for name, plain, w1, w2, t1, t2, alpha in arms:
            configure(plain, w1, w2, t1, t2, alpha)
            m = evaluate(model, args.host, ds, host_root, host_args, device)
            row = {'host': args.host, 'dataset': ds, 'arm': name,
                   'w1': w1, 'w2': w2, 'tau1': round(t1, 4),
                   'tau2': round(t2, 4), 'alpha': alpha, **m}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    with open(out, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')

    print('\nSUMMARY')
    for ds in args.ds:
        key = 'auc1' if ds == 'ucf' else 'ap2'
        rs = {r['arm']: r for r in rows if r['dataset'] == ds}
        b, o = rs['baseline'], rs['dbs_msdg']
        print(f"{args.host}/{ds} {key}: {b[key]:.4f} -> {o[key]:.4f} "
              f"({100 * (o[key] - b[key]):+.2f} pts)")
    print(f'\n[ gbc ] wrote {out}')


if __name__ == '__main__':
    main()
