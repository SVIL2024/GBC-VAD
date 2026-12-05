"""Per-category breakdown of the DBS effect on UCF-Crime.

Frame-level AUC/AP per anomaly category, using that category's videos as
positives and all Normal videos as negatives (RTFM-style protocol). Reports the
baseline, DBS and DBS+MSDG arms and the deltas versus baseline.

Usage (from repo root, CPU):
    python analysis/category_breakdown.py                # ~8-10 min/arm
    python analysis/category_breakdown.py --max-videos 6 # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def load_results():
    path = common.REPO / "results" / "results.jsonl"
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return {(r["dataset"], r["arm"]): r for r in rows}


def evaluate_arm(model, arm_name, w1, w2, t1, t2, alpha, max_videos):
    from gbc.model import evaluate

    model.branch_w1, model.branch_w2 = w1, w2
    model.dist_tau, model.dist_tau2, model.dist_alpha = t1, t2, alpha
    return evaluate(model, "ucf", "cpu", max_videos=max_videos, return_arrays=True)


def per_category(p1s, g, labels):
    segs, scores, cats = [], [], []
    off = 0
    for i, p in enumerate(p1s):
        L = len(p)
        segs.append(g[off:off + L * 16])
        off += L * 16
        scores.append(np.repeat(p, 16))
        cats.append(np.full(L * 16, labels[i]))
    all_seg = np.concatenate(segs)
    all_score = np.concatenate(scores)
    all_cat = np.concatenate(cats)

    global_auc = float(roc_auc_score(all_seg, all_score))
    neg = all_cat == "Normal"
    out = {"global_auc": round(global_auc, 4),
           "global_ap": round(float(average_precision_score(all_seg, all_score)), 4),
           "n_videos": int(len(p1s)),
           "categories": {}}
    for c in sorted(set(all_cat.tolist())):
        if c == "Normal":
            continue
        pos = all_cat == c
        if pos.sum() == 0 or neg.sum() == 0:
            continue
        y = np.concatenate([np.ones(int(pos.sum())), np.zeros(int(neg.sum()))])
        s = np.concatenate([all_score[pos], all_score[neg]])
        out["categories"][c] = {
            "auc": round(float(roc_auc_score(y, s)), 4),
            "ap": round(float(average_precision_score(y, s)), 4),
            "n_videos": int(sum(1 for v in labels if v == c)),
            "n_frames": int(pos.sum()),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description="Per-category UCF-Crime breakdown.")
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--vadclip-root", default=common.DEFAULT_VADCLIP)
    args = ap.parse_args()

    from gbc.evaluate import ARMS
    from gbc.model import get_dataset

    model = common.load_model("ucf", "cpu", args.vadclip_root)
    paths = common.resolve_paths(args.vadclip_root)
    dataset = get_dataset("ucf", paths)
    labels = [str(x) for x in dataset.df["label"].tolist()]
    results = load_results()

    out_path = common.out_dir() / "category_ucf.json"
    data = {"_meta": common.meta("python analysis/category_breakdown.py",
                                 args.vadclip_root),
            "max_videos": args.max_videos,
            "arms": {}, "delta": {}}
    if out_path.exists():
        out_path.unlink()

    for name, w1, w2, t1, t2, alpha in ARMS:
        t0 = time.time()
        metrics, (p1s, p2s, g) = evaluate_arm(model, name, w1, w2, t1, t2, alpha,
                                              args.max_videos)
        labels_used = labels[:len(p1s)]
        block = per_category(p1s, g, labels_used)
        dt = time.time() - t0

        ref = results.get(("ucf", name))
        if ref is not None and args.max_videos is None:
            assert abs(block["global_auc"] - ref["auc1"]) <= 1e-3, (
                name, block["global_auc"], ref["auc1"])

        data["arms"][name] = {"metrics": metrics, **block,
                              "seconds": round(dt, 1)}
        print(f"[{name}] global auc1={block['global_auc']:.4f} "
              f"(ref {ref['auc1'] if ref else 'n/a'}) "
              f"ap1={block['global_ap']:.4f} ({dt:.0f}s)", flush=True)

        if "baseline" in data["arms"]:
            base = data["arms"]["baseline"]["categories"]
            data["delta"][name] = {
                c: round(v["auc"] - base[c]["auc"], 4)
                for c, v in block["categories"].items() if c in base
            }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    print(f"\n{'category':15} {'n':>3} {'AUC':>7} {'AP':>7} "
          f"{'dDBS':>7} {'dMSDG':>7}")
    base = data["arms"]["baseline"]["categories"]
    for c in sorted(base, key=lambda k: -base[k]["n_videos"]):
        row = base[c]
        d1 = data["delta"].get("dbs", {}).get(c, float("nan"))
        d2 = data["delta"].get("dbs_msdg", {}).get(c, float("nan"))
        print(f"{c:15} {row['n_videos']:3d} {row['auc']:7.4f} {row['ap']:7.4f} "
              f"{d1:7.4f} {d2:7.4f}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
