"""GBC-VAD: diagnosis-guided graph branch calibration on top of VadCLIP.

The released method has two inference-time steps:

* DBS  -- set the similarity-GCN branch weight to zero and up-weight the
          temporal-distance branch (``branch_w1=0``, ``branch_w2=1.5``).
* MSDG -- replace the single exponential distance graph with a two-scale
          mixture (``tau1=2.0``, ``tau2=e``, ``alpha=0.5``).

Neither step changes checkpoint weights. The continuity-gated window attention
(``rho > 0``) and the adjacency probes are retained only for reproducing the
negative-control experiments reported in the manuscript.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from . import paths as P

UCF_MAP = {'Normal': 'Normal', 'Abuse': 'Abuse', 'Arrest': 'Arrest', 'Arson': 'Arson',
           'Assault': 'Assault', 'Burglary': 'Burglary', 'Explosion': 'Explosion',
           'Fighting': 'Fighting', 'RoadAccidents': 'RoadAccidents', 'Robbery': 'Robbery',
           'Shooting': 'Shooting', 'Shoplifting': 'Shoplifting', 'Stealing': 'Stealing',
           'Vandalism': 'Vandalism'}
XD_MAP = {'A': 'normal', 'B1': 'fighting', 'B2': 'shooting', 'B4': 'riot',
          'B5': 'abuse', 'B6': 'car accident', 'G': 'explosion'}

CFG = {
    'ucf': dict(num_class=14, embed_dim=512, visual_length=256, visual_width=512,
                visual_head=1, visual_layers=2, attn_window=8,
                prompt_prefix=10, prompt_postfix=10, ckpt='model_ucf.pth',
                test_list='ucf_CLIP_rgbtest.csv', gt='gt_ucf.npy', primary='auc1'),
    'xd': dict(num_class=7, embed_dim=512, visual_length=256, visual_width=512,
               visual_head=1, visual_layers=1, attn_window=64,
               prompt_prefix=10, prompt_postfix=10, ckpt='model_xd.pth',
               test_list='xd_CLIP_rgbtest.csv', gt='gt.npy', primary='ap2'),
}

_OFFICIAL_MODEL_CACHE = {}


def _official_clipvad(src: Path):
    """Load VadCLIP's official CLIPVAD class under a private module name."""
    key = str(src)
    if key not in _OFFICIAL_MODEL_CACHE:
        target = src / 'model.py'
        if not target.is_file():
            raise FileNotFoundError(f"Missing official VadCLIP model file: {target}")
        spec = importlib.util.spec_from_file_location('vadclip_official_model', target)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        _OFFICIAL_MODEL_CACHE[key] = module.CLIPVAD
    return _OFFICIAL_MODEL_CACHE[key]


class GBCVadCLIP:
    """VadCLIP with configurable graph-branch calibration."""

    def __init__(self, ds: str, device, vadclip_root=None, results_dir=None,
                 rho=0.0, beta=2.0, nu=-2.0, mode='gate', shuffle_seed=0,
                 block=30.0, offset=0, input_mode='none', input_w=3):
        if ds not in CFG:
            raise ValueError(f"Unknown dataset: {ds}. Expected 'ucf' or 'xd'.")
        self.ds = ds
        self.device = device
        self.paths = P.resolve(vadclip_root, results_dir)
        CLIPVAD = _official_clipvad(self.paths.vadclip_src)

        c = CFG[ds]
        self._base = CLIPVAD(c['num_class'], c['embed_dim'], c['visual_length'],
                             c['visual_width'], c['visual_head'], c['visual_layers'],
                             c['attn_window'], c['prompt_prefix'], c['prompt_postfix'], device)

        self.rho = float(rho)
        self.beta = float(beta)
        self.nu = float(nu)
        self.mode = mode
        self.shuffle_seed = int(shuffle_seed)
        self.block = float(block)
        T, W = self.visual_length, self.attn_window
        self.window_offset = int(offset)
        self.input_mode = input_mode
        self.input_w = int(input_w)
        self.adj_thresh = 0.7
        self.branch_w1 = 1.0
        self.branch_w2 = 1.0
        self.adj_gate_rho = 0.0
        self.adj_gate_beta = 2.0
        self.adj_gate_nu = -2.0
        self.dist_tau = float(np.e)
        self.dist_tau2 = float(np.e)
        self.dist_alpha = 1.0
        self.dist_hop2 = 0.0
        self.dist_rownorm = False
        self.dist_topk = 0

        if self.window_offset:
            starts = [0] + list(range(self.window_offset, T, W))
            m = torch.full((T, T), float('-inf'))
            for a, b in zip(starts[:-1], starts[1:]):
                m[a:b, a:b] = 0.0
            m[starts[-1]:T, starts[-1]:T] = 0.0
            self.base_mask = m
        else:
            self.base_mask = self._base.build_attention_mask(W)

        ckpt = self.paths.data_dir / c['ckpt']
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing VadCLIP checkpoint: {ckpt}")
        state = torch.load(ckpt, map_location='cpu')
        missing, unexpected = self._base.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        self._base.to(device)
        for p in self._base.clipmodel.parameters():
            p.requires_grad = False
        self._base.eval()

    # ---- attribute forwarding keeps the official module untouched ----
    def __getattr__(self, name):
        return getattr(self._base, name)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, visual, padding_mask, text, lengths):
        """Mirror the official VadCLIP forward pass, but use our encode_video."""
        visual_features = self.encode_video(visual, padding_mask, lengths)
        logits1 = self.classifier(visual_features + self.mlp2(visual_features))

        text_features_ori = self._base.encode_textprompt(text)
        text_features = text_features_ori

        logits_attn = logits1.permute(0, 2, 1)
        visual_attn = logits_attn @ visual_features
        visual_attn = visual_attn / visual_attn.norm(dim=-1, keepdim=True)
        visual_attn = visual_attn.expand(
            visual_attn.shape[0], text_features_ori.shape[0], visual_attn.shape[2])

        text_features = text_features_ori.unsqueeze(0)
        text_features = text_features.expand(
            visual_attn.shape[0], text_features.shape[1], text_features.shape[2])
        text_features = text_features + visual_attn
        text_features = text_features + self.mlp1(text_features)

        visual_features_norm = visual_features / visual_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features_norm.permute(0, 2, 1)
        logits2 = visual_features_norm @ text_features_norm.type(visual_features_norm.dtype) / 0.07
        return text_features_ori, logits1, logits2

    def custom_disAdj(self, batch_size, max_seqlen):
        idx = torch.arange(max_seqlen, device=self.device)
        dist = (idx[:, None] - idx[None, :]).abs().float()
        adj = (self.dist_alpha * torch.exp(-dist / self.dist_tau)
               + (1.0 - self.dist_alpha) * torch.exp(-dist / self.dist_tau2))
        if self.dist_hop2 > 0:
            adj = adj + self.dist_hop2 * (adj @ adj)
        if self.dist_rownorm:
            adj = adj / adj.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        if self.dist_topk > 0:
            keep = torch.topk(adj, self.dist_topk, dim=-1).indices
            mask = torch.zeros_like(adj).scatter_(-1, keep, 1.0)
            adj = adj * mask
        return adj.unsqueeze(0).repeat(batch_size, 1, 1)

    def adj4(self, x, seq_len):
        soft = nn.Softmax(1)
        x2 = x.matmul(x.permute(0, 2, 1))
        x_norm = torch.norm(x, p=2, dim=2, keepdim=True)
        x_norm_x = x_norm.matmul(x_norm.permute(0, 2, 1))
        x2 = x2 / (x_norm_x + 1e-20)
        output = torch.zeros_like(x2)
        if seq_len is None:
            for i in range(x.shape[0]):
                output[i] = soft(F.threshold(x2[i], self.adj_thresh, 0))
        else:
            for i in range(len(seq_len)):
                adj2 = F.threshold(x2[i, :seq_len[i], :seq_len[i]], self.adj_thresh, 0)
                if self.adj_gate_rho > 0:
                    W = self.attn_window
                    dis, ks = [], []
                    for k in range(x.shape[1] // W - 1):
                        if int(seq_len[i]) < (k + 1) * W + 1:
                            continue
                        a = x[i, k * W + W - 1]
                        b = x[i, (k + 1) * W]
                        dis.append(1.0 - F.cosine_similarity(a, b, dim=0, eps=1e-8))
                        ks.append(k)
                    if dis:
                        dis = torch.stack(dis)
                        med = torch.median(dis)
                        mad = torch.median(torch.abs(dis - med)) + 1e-6
                        z = (dis - med) / mad
                        gate = torch.exp(-self.adj_gate_rho * F.softplus(
                            self.adj_gate_nu + self.adj_gate_beta * z))
                        for k, gv in zip(ks, gate.tolist()):
                            a0, a1 = k * W, (k + 1) * W
                            b0, b1 = a1, (k + 2) * W
                            adj2[a0:a1, b0:b1] *= gv
                            adj2[b0:b1, a0:a1] *= gv
                output[i, :seq_len[i], :seq_len[i]] = soft(adj2)
        return output

    def dynamic_mask(self, visual, lengths):
        bsz, total, _ = visual.shape
        W = self.attn_window
        nb = total // W
        mask = self.base_mask.to(visual.device).unsqueeze(0).expand(bsz, -1, -1).clone()
        if self.rho <= 0.0:
            return mask
        for b in range(bsz):
            valid, dis = [], []
            for k in range(nb - 1):
                if int(lengths[b]) < (k + 1) * W + 1:
                    continue
                a = visual[b, k * W + W - 1]
                c = visual[b, (k + 1) * W]
                dis.append(1.0 - F.cosine_similarity(a, c, dim=0, eps=1e-8))
                valid.append(k)
            if not valid:
                continue
            dis = torch.stack(dis)
            med = torch.median(dis)
            mad = torch.median(torch.abs(dis - med)) + 1e-6
            z = (dis - med) / mad
            if self.mode == 'shuffle':
                g = torch.Generator(device=z.device).manual_seed(self.shuffle_seed + b)
                z = z[torch.randperm(z.numel(), generator=g)]
            sign = -1.0 if self.mode == 'inverse' else 1.0
            close = self.block * max(0.0, 1.0 - self.rho) ** 8
            bias = -close - self.rho * F.softplus(self.nu + sign * self.beta * z)
            for k, bv in zip(valid, bias.tolist()):
                mask[b, k * W:(k + 1) * W, (k + 1) * W:(k + 2) * W] = bv
                mask[b, (k + 1) * W:(k + 2) * W, k * W:(k + 1) * W] = bv
        return mask

    def encode_video(self, images, padding_mask, lengths):
        images = images.to(torch.float)
        if self.input_mode == 'smooth':
            arr = uniform_filter1d(images.detach().cpu().numpy(), size=self.input_w,
                                   axis=1, mode='nearest')
            images = torch.from_numpy(arr).to(images.device)
        elif self.input_mode == 'norm':
            images = F.normalize(images, dim=-1)
        elif self.input_mode == 'center':
            images = images - images.mean(dim=1, keepdim=True)

        pos_ids = torch.arange(self.visual_length, device=self.device).unsqueeze(0).expand(
            images.shape[0], -1)
        pe = self.frame_position_embeddings(pos_ids).permute(1, 0, 2)
        x = images.permute(1, 0, 2) + pe

        dyn = self.dynamic_mask(images, lengths)
        old = []
        for rb in self.temporal.resblocks:
            old.append(rb.attn_mask)
            rb.attn_mask = dyn
        x, _ = self.temporal((x, None))
        for rb, o in zip(self.temporal.resblocks, old):
            rb.attn_mask = o
        x = x.permute(1, 0, 2)

        adj = self.adj4(x, lengths)
        disadj = self.custom_disAdj(x.shape[0], x.shape[1])
        x1_h = self.gelu(self.gc1(x, adj))
        x2_h = self.gelu(self.gc3(x, disadj))
        x1 = self.gelu(self.gc2(x1_h, adj))
        x2 = self.gelu(self.gc4(x2_h, disadj))
        return self.linear(torch.cat((self.branch_w1 * x1, self.branch_w2 * x2), 2))


# Backward-compatible name used by earlier diagnostic scripts.
CGWVadCLIP = GBCVadCLIP


def get_dataset(ds, paths=None):
    from utils.dataset import UCFDataset, XDDataset
    p = paths or P.resolve()
    c = CFG[ds]
    if ds == 'ucf':
        return UCFDataset(256, str(p.list_dir / c['test_list']), True, UCF_MAP)
    return XDDataset(256, str(p.list_dir / c['test_list']), True, XD_MAP)


@torch.no_grad()
def evaluate(model, ds, device, paths=None, max_videos=None, dump=None,
             return_arrays=False, temperature=1.0, prompts=None):
    from utils.tools import get_batch_mask, get_prompt_text

    p = paths or model.paths
    c = CFG[ds]
    dataset = get_dataset(ds, p)
    gt = np.load(p.list_dir / c['gt'])
    prompts = prompts or get_prompt_text(UCF_MAP if ds == 'ucf' else XD_MAP)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    p1s, p2s = [], []
    n = len(dataset) if max_videos is None else min(max_videos, len(dataset))
    for i, item in enumerate(loader):
        if i >= n:
            break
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

        _, l1, l2 = model(visual, pm, prompts, lengths)
        l1 = l1.reshape(l1.shape[0] * l1.shape[1], l1.shape[2])
        l2 = l2.reshape(l2.shape[0] * l2.shape[1], l2.shape[2])
        p1s.append(torch.sigmoid(l1[:len_cur, 0]).cpu().numpy())
        p2s.append((1 - (l2[:len_cur] / temperature).softmax(dim=-1)[:, 0]).cpu().numpy())

    f1 = np.repeat(np.concatenate(p1s), 16)
    f2 = np.repeat(np.concatenate(p2s), 16)
    g = gt[:len(f1)]
    if dump:
        np.savez(dump, p1=f1, p2=f2, gt=g)
    metrics = {
        'auc1': round(float(roc_auc_score(g, f1)), 4),
        'ap1': round(float(average_precision_score(g, f1)), 4),
        'auc2': round(float(roc_auc_score(g, f2)), 4),
        'ap2': round(float(average_precision_score(g, f2)), 4),
    }
    if return_arrays:
        return metrics, (p1s, p2s, g)
    return metrics


def main():
    ap = argparse.ArgumentParser(description='GBC-VAD negative-control scanner.')
    ap.add_argument('--dataset', choices=['ucf', 'xd'], default='ucf')
    ap.add_argument('--vadclip-root', default=None)
    ap.add_argument('--rho', type=float, nargs='+', default=[0.0])
    ap.add_argument('--beta', type=float, default=2.0)
    ap.add_argument('--nu', type=float, default=-2.0)
    ap.add_argument('--mode', default='gate',
                    choices=['gate', 'shuffle', 'inverse', 'allopen'])
    ap.add_argument('--max-videos', type=int, default=None)
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    p = P.resolve(args.vadclip_root)
    model = GBCVadCLIP(args.dataset, device, vadclip_root=args.vadclip_root)
    for rho in args.rho:
        model.rho, model.beta, model.nu, model.mode = float(rho), args.beta, args.nu, args.mode
        row = {'dataset': args.dataset, 'rho': rho, 'beta': args.beta,
               'nu': args.nu, 'mode': args.mode,
               'metrics': evaluate(model, args.dataset, device, p, args.max_videos)}
        print(json.dumps(row), flush=True)
        with open(p.results_dir / 'cgw_results.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
