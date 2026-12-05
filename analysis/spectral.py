"""Spectral and structural comparison of the two VadCLIP graph branches.

For 10 anomaly + 10 normal UCF windows and the same for XD, compute:
  * A_s    : official content-similarity graph (cosine >= 0.7, row softmax)
  * A_d    : official distance graph exp(-|i-j|/e), row-normalized
  * A_msdg : two-scale mixture (tau1=2, tau2=e, alpha=0.5), row-normalized
and summarize density, row entropy, far-lag mass, effective rank, Dirichlet
energy and top eigenvalue share.

Usage (from repo root, CPU):
    python analysis/spectral.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

STATS = ["density", "row_entropy_norm", "lag_mass_far",
         "eff_rank", "dirichlet", "top1_share"]


def adjacency_set(z, e):
    a_s, keep = common.similarity_adjacency(z, 0.7)
    return {
        "similarity": (a_s, keep),
        "distance": (common.row_normalize(common.distance_adjacency(e, e, 1.0)), None),
        "msdg": (common.row_normalize(common.distance_adjacency(2.0, e, 0.5)), None),
    }


def main():
    ap = argparse.ArgumentParser(description="Graph spectral analysis (Fig. 1 diagnosis).")
    ap.add_argument("--vadclip-root", default=common.DEFAULT_VADCLIP)
    args = ap.parse_args()

    e = float(np.e)
    out = {"_meta": common.meta("python analysis/spectral.py", args.vadclip_root)}

    for ds in ["ucf", "xd"]:
        model = common.load_model(ds, "cpu", args.vadclip_root)
        windows = common.collect_windows(ds, 10, 10, args.vadclip_root)
        print(f"[{ds}] windows={len(windows)} "
              f"({sum(w['label'] == (common.UCF_NORMAL if ds == 'ucf' else common.XD_NORMAL) for w in windows)} normal)")

        acc = {name: {s: [] for s in STATS} for name in ("similarity", "distance", "msdg")}
        for w in windows:
            z = common.transform(model, w["feat"])
            for name, (A, keep) in adjacency_set(z, e).items():
                st = common.graph_stats(A, z, support=keep)
                for s in STATS:
                    acc[name][s].append(st[s])
        del model

        out[ds] = {}
        for name in acc:
            out[ds][name] = {
                s: {"mean": float(np.mean(acc[name][s])),
                    "std": float(np.std(acc[name][s]))}
                for s in STATS
            }

    # sanity: reproduce the published UCF adjacency statistics
    ucf_s = out["ucf"]["similarity"]
    assert 0.95 <= ucf_s["density"]["mean"] <= 0.99, ucf_s["density"]
    assert 0.80 <= ucf_s["lag_mass_far"]["mean"] <= 0.93, ucf_s["lag_mass_far"]

    path = common.out_dir() / "spectral.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'dataset':7} {'graph':11} {'dens':>6} {'H/Hmax':>7} {'far>32':>7} "
          f"{'effrank':>8} {'dirich':>7} {'top1':>6}")
    for ds in ["ucf", "xd"]:
        for name in ("similarity", "distance", "msdg"):
            r = out[ds][name]
            print(f"{ds:7} {name:11} {r['density']['mean']:6.3f} "
                  f"{r['row_entropy_norm']['mean']:7.3f} {r['lag_mass_far']['mean']:7.3f} "
                  f"{r['eff_rank']['mean']:8.2f} {r['dirichlet']['mean']:7.3f} "
                  f"{r['top1_share']['mean']:6.3f}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
