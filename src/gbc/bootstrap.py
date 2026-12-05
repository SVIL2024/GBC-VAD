"""Video-level paired bootstrap for GBC-VAD primary metrics.

    python -m gbc.bootstrap --dataset ucf
    python -m gbc.bootstrap --dataset xd

The bootstrap resamples whole videos with replacement and recomputes the
frame-level metric from weighted snippet scores, without retraining.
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

ARMS = [
    ("baseline", 1.0, 1.0, float(np.e), float(np.e), 1.0),
    ("dbs", 0.0, 1.5, float(np.e), float(np.e), 1.0),
    ("dbs_msdg", 0.0, 1.5, 2.0, float(np.e), 0.5),
]


def _groups(score):
    return np.r_[0, np.nonzero(score[1:] != score[:-1])[0] + 1]


def weighted_auc(score, wpos, wneg):
    order = np.argsort(score, kind="mergesort")
    score = score[order]
    wpos = wpos[order]
    wneg = wneg[order]
    pos = float(wpos.sum())
    neg = float(wneg.sum())
    if pos == 0 or neg == 0:
        return np.nan
    start = _groups(score)
    gp = np.add.reduceat(wpos, start)
    gn = np.add.reduceat(wneg, start)
    cum_lower = np.cumsum(gn) - gn
    return float(np.sum(gp * (cum_lower + 0.5 * gn)) / (pos * neg))


def weighted_ap(score, wpos, wneg):
    order = np.argsort(-score, kind="mergesort")
    score = score[order]
    wpos = wpos[order]
    wneg = wneg[order]
    pos = float(wpos.sum())
    if pos == 0 or float(wneg.sum()) == 0:
        return np.nan
    start = _groups(score)
    gp = np.add.reduceat(wpos, start)
    gn = np.add.reduceat(wneg, start)
    tp = np.cumsum(gp)
    fp = np.cumsum(gn)
    denom = tp + fp
    return float(np.sum((gp / pos) * np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)))


def metric(score, wpos, wneg, ds):
    return weighted_auc(score, wpos, wneg) if ds == "ucf" else weighted_ap(score, wpos, wneg)


def build_video_arrays(per_video_scores, gt):
    scores, wpos, wneg = [], [], []
    offset = 0
    for arr in per_video_scores:
        n = int(len(arr))
        block = gt[offset:offset + n * 16].reshape(n, 16)
        pos = block.sum(axis=1)
        scores.append(arr.astype(np.float64))
        wpos.append(pos.astype(np.float64))
        wneg.append((16.0 - pos).astype(np.float64))
        offset += n * 16
    return scores, wpos, wneg


def concatenate(videos, idx):
    return (
        np.concatenate([videos[0][v] for v in idx]),
        np.concatenate([videos[1][v] for v in idx]),
        np.concatenate([videos[2][v] for v in idx]),
    )


def main():
    ap = argparse.ArgumentParser(description="Paired bootstrap for GBC-VAD.")
    ap.add_argument("--dataset", choices=["ucf", "xd"], required=True)
    ap.add_argument("--vadclip-root", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    p = P.resolve(args.vadclip_root, args.results_dir)
    rng = np.random.default_rng(args.seed)
    model = GBCVadCLIP(args.dataset, device, args.vadclip_root, args.results_dir)
    arms = {}

    for name, w1, w2, t1, t2, alpha in ARMS:
        model.branch_w1, model.branch_w2 = w1, w2
        model.dist_tau, model.dist_tau2, model.dist_alpha = t1, t2, alpha
        m, (p1s, p2s, gt) = evaluate(model, args.dataset, device, p, return_arrays=True)
        videos = build_video_arrays(p1s if args.dataset == "ucf" else p2s, gt)
        score = np.concatenate(videos[0])
        wpos = np.concatenate(videos[1])
        wneg = np.concatenate(videos[2])
        arms[name] = {"metrics": m, "exact": metric(score, wpos, wneg, args.dataset), "videos": videos}

    base = arms["baseline"]
    n_videos = len(base["videos"][0])
    out = {
        "dataset": args.dataset,
        "primary": "auc1" if args.dataset == "ucf" else "ap2",
        "n_videos": n_videos,
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "comparisons": {},
    }

    for name in ["dbs", "dbs_msdg"]:
        deltas = np.empty(args.bootstrap, dtype=np.float64)
        point = arms[name]["exact"] - base["exact"]
        for b in range(args.bootstrap):
            idx = rng.integers(0, n_videos, size=n_videos)
            bscore, bpos, bneg = concatenate(base["videos"], idx)
            ascore, apos, aneg = concatenate(arms[name]["videos"], idx)
            deltas[b] = (metric(ascore, apos, aneg, args.dataset)
                         - metric(bscore, bpos, bneg, args.dataset))
        ci = np.percentile(deltas, [2.5, 97.5])
        per_video = []
        for v in range(n_videos):
            if base["videos"][1][v].sum() == 0 or base["videos"][2][v].sum() == 0:
                continue
            b = metric(*(base["videos"][i][v] for i in range(3)), args.dataset)
            a = metric(*(arms[name]["videos"][i][v] for i in range(3)), args.dataset)
            per_video.append(a - b)
        per_video = np.asarray(per_video)
        out["comparisons"][name] = {
            "point_delta": float(point),
            "ci95": [float(ci[0]), float(ci[1])],
            "positive_fraction": float(np.mean(deltas > 0)),
            "per_video": {
                "n_evaluable": int(len(per_video)),
                "improved_fraction": float(np.mean(per_video > 0)) if len(per_video) else None,
                "median_delta": float(np.median(per_video)) if len(per_video) else None,
            },
        }
        print(json.dumps({name: out["comparisons"][name]}), flush=True)

    dest = p.results_dir / f"bootstrap_{args.dataset}.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[gbc] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
