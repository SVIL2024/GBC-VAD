"""Similarity-threshold sweep: is the similarity graph degenerate at any theta?

Layer 1 (--adj-only, fast): for theta in 0.50..0.90, compute A_s on the same
10+10 windows per dataset and report structural statistics.

Layer 2 (--full, UCF test set): evaluate the untouched baseline weighting with
theta in {0.7, 0.6, 0.8, 0.9} and check whether any threshold recovers a gain.

Usage (from repo root, CPU):
    python analysis/theta_sweep.py --adj-only
    python analysis/theta_sweep.py --full                    # ~8-10 min/arm
    python analysis/theta_sweep.py --full --max-videos 6    # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

THETAS_ADJ = [round(0.50 + 0.05 * i, 2) for i in range(9)]   # 0.50 .. 0.90
THETAS_FULL = {"ucf": [0.7, 0.6, 0.8, 0.9], "xd": [0.7, 0.9]}
PRIMARY = {"ucf": ("auc1", 0.8802), "xd": ("ap2", 0.8450)}
N_VIDEOS = {"ucf": 290, "xd": 800}


def write_row(path: Path, row: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def adj_layer(args, e, prefix):
    path = common.out_dir() / f"{prefix}_adjacency.jsonl"
    if path.exists():
        path.unlink()
    for ds in ["ucf", "xd"]:
        model = common.load_model(ds, "cpu", args.vadclip_root)
        windows = common.collect_windows(ds, 10, 10, args.vadclip_root)
        zs = [common.transform(model, w["feat"]) for w in windows]
        del model
        for theta in THETAS_ADJ:
            stats = []
            for z in zs:
                a_s, keep = common.similarity_adjacency(z, theta)
                stats.append(common.graph_stats(a_s, z, support=keep))
            row = {
                "dataset": ds,
                "theta": theta,
                "n_videos": len(zs),
                **{k: float(np.mean([s[k] for s in stats]))
                   for k in ("density", "row_entropy_norm", "lag_mass_far",
                             "eff_rank", "dirichlet", "top1_share")},
                "_meta": common.meta("python analysis/theta_sweep.py --adj-only",
                                     args.vadclip_root),
            }
            write_row(path, row)
            print(f"[adj] {ds} theta={theta:.2f} density={row['density']:.3f} "
                  f"H/Hmax={row['row_entropy_norm']:.3f} far={row['lag_mass_far']:.3f} "
                  f"effrank={row['eff_rank']:.2f}", flush=True)
    return path


def metric_layer(args, prefix):
    from gbc.model import evaluate

    ds = args.dataset
    thetas = args.thetas or THETAS_FULL[ds]
    path = common.out_dir() / f"{prefix}_sweep_{ds}.jsonl"
    if path.exists():
        path.unlink()
    e = float(np.e)
    model = common.load_model(ds, "cpu", args.vadclip_root)
    for theta in thetas:
        model.branch_w1, model.branch_w2 = 1.0, 1.0
        model.dist_tau, model.dist_tau2, model.dist_alpha = e, e, 1.0
        model.adj_thresh = theta
        t0 = time.time()
        m = evaluate(model, ds, "cpu", max_videos=args.max_videos)
        dt = time.time() - t0
        n = min(args.max_videos or N_VIDEOS[ds], N_VIDEOS[ds])
        row = {
            "dataset": ds, "theta": theta, "w1": 1.0, "w2": 1.0,
            "max_videos": args.max_videos, "seconds": round(dt, 1),
            **m,
            "_meta": common.meta("python analysis/theta_sweep.py --full",
                                 args.vadclip_root),
        }
        write_row(path, row)
        key = PRIMARY[ds][0]
        print(f"[full] {ds} theta={theta:.2f} auc1={m['auc1']:.4f} ap1={m['ap1']:.4f} "
              f"auc2={m['auc2']:.4f} ap2={m['ap2']:.4f} "
              f"({dt:.0f}s, {dt / max(n, 1):.2f}s/video)", flush=True)
        expected = PRIMARY[ds][1]
        if theta == 0.7 and args.max_videos is None and abs(m[key] - expected) > 1e-4:
            raise SystemExit(f"{ds} theta=0.7 sanity failed: {key}={m[key]} "
                             f"(expected {expected})")
    return path


def main():
    ap = argparse.ArgumentParser(description="Similarity-threshold sweep.")
    ap.add_argument("--adj-only", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--dataset", choices=["ucf", "xd"], default="ucf")
    ap.add_argument("--thetas", type=float, nargs="+", default=None)
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--out-prefix", default="theta")
    ap.add_argument("--vadclip-root", default=common.DEFAULT_VADCLIP)
    args = ap.parse_args()
    if not args.adj_only and not args.full:
        ap.error("choose --adj-only and/or --full")

    e = float(np.e)
    if args.adj_only:
        p = adj_layer(args, e, args.out_prefix)
        print(f"wrote {p}")
    if args.full:
        p = metric_layer(args, args.out_prefix)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
