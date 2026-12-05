"""Diagnostic mechanism controls for GBC-VAD.

    python -m gbc.controls --dataset ucf
    python -m gbc.controls --dataset xd

All arms start from the official VadCLIP checkpoint. No weight is updated.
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

from gbc import paths as P  # noqa: E402
from gbc.model import GBCVadCLIP, evaluate  # noqa: E402


class ControlGBC(GBCVadCLIP):
    """GBC wrapper with inference-only diagnostic controls."""

    def __init__(self, ds: str, device, vadclip_root=None, results_dir=None, seed: int = 1234):
        super().__init__(ds, device, vadclip_root=vadclip_root, results_dir=results_dir)
        self.control = "none"
        self.temp = 1.0
        self.bias = 0.0
        generator = torch.Generator().manual_seed(seed)
        self.perm = torch.randperm(self.visual_length, generator=generator)

    def custom_disAdj(self, batch_size, max_seqlen):
        adj = super().custom_disAdj(batch_size, max_seqlen)
        if self.control == "random_distance":
            perm = self.perm.to(adj.device)
            adj = adj.index_select(1, perm).index_select(2, perm)
        return adj

    def forward(self, visual, padding_mask, text, lengths):
        text_features, logits1, logits2 = super().forward(visual, padding_mask, text, lengths)
        if self.control == "logit":
            if self.temp != 1.0:
                logits1 = logits1 / self.temp
                logits2 = logits2 / self.temp
            if self.bias != 0.0:
                logits1 = logits1.clone()
                logits2 = logits2.clone()
                logits1[..., 0] = logits1[..., 0] + self.bias
                logits2[..., 0] = logits2[..., 0] + self.bias
        return text_features, logits1, logits2


def configure(model, w1, w2, tau1, tau2, alpha, control="none", temp=1.0, bias=0.0):
    model.branch_w1, model.branch_w2 = w1, w2
    model.dist_tau, model.dist_tau2, model.dist_alpha = tau1, tau2, alpha
    model.control, model.temp, model.bias = control, temp, bias


def main():
    ap = argparse.ArgumentParser(description="Run GBC-VAD mechanism controls.")
    ap.add_argument("--dataset", choices=["ucf", "xd"], required=True)
    ap.add_argument("--vadclip-root", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    p = P.resolve(args.vadclip_root, args.results_dir)
    e = float(np.e)
    model = ControlGBC(args.dataset, device, args.vadclip_root, args.results_dir, args.seed)

    arms = [
        ("baseline", 1.0, 1.0, e, e, 1.0, "none", 1.0, 0.0),
        ("dbs", 0.0, 1.5, e, e, 1.0, "none", 1.0, 0.0),
        ("random_distance", 0.0, 1.5, e, e, 1.0, "random_distance", 1.0, 0.0),
        ("temperature_1.5", 1.0, 1.0, e, e, 1.0, "logit", 1.5, 0.0),
        ("bias_+0.2", 1.0, 1.0, e, e, 1.0, "logit", 1.0, 0.2),
        ("bias_-0.2", 1.0, 1.0, e, e, 1.0, "logit", 1.0, -0.2),
        ("w1_0.01", 0.01, 1.5, e, e, 1.0, "none", 1.0, 0.0),
        ("w1_0.1", 0.1, 1.5, e, e, 1.0, "none", 1.0, 0.0),
    ]

    rows = []
    for name, w1, w2, t1, t2, alpha, control, temp, bias in arms:
        configure(model, w1, w2, t1, t2, alpha, control, temp, bias)
        metrics = evaluate(model, args.dataset, device, p)
        row = {"dataset": args.dataset, "arm": name, "control": control,
               "temp": temp, "bias": bias, **metrics}
        rows.append(row)
        print(json.dumps(row), flush=True)

    out = p.results_dir / f"controls_{args.dataset}.jsonl"
    with open(out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"[gbc] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
