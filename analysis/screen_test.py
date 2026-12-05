"""Formalize the branch-sign screen on the eight host-dataset cases.

Screen statistic: delta = baseline - distance_only on the primary metric
(positive means the similarity branch helps). Decision: apply the calibration
iff delta < 0. We compare that decision with the observed sign of the full
GBC effect (dbs_msdg - baseline), report sign concordance, an exact binomial
test, Spearman rank correlation, and a threshold-sensitivity table.

VadCLIP branch-isolation values are taken from the manuscript Table 7
(VadCLIP: distance-only 0.8815 AUC1 / 0.8491 AP2); the baseline numbers are
cross-checked against results/results.jsonl. EDSS/DSANet/REBA rows come from the
existing results/branch_*.jsonl files (no new inference).

Usage (from repo root): python analysis/screen_test.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

# Manuscript Table 7 (VadCLIP branch isolation). Provenance: the published
# VadCLIP arm of the branch-isolation experiment; baseline re-checked below.
VADCLIP_REF = {
    "ucf": {"baseline": 0.8802, "distance_only": 0.8815},
    "xd": {"baseline": 0.8450, "distance_only": 0.8491},
}


def read_jsonl(path: Path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def metric(row, ds):
    return float(row["auc1"] if ds == "ucf" else row["ap2"])


def exact_binom_two_sided(k, n):
    # two-sided exact binomial test with p=0.5: sum of tails, capped at 1
    from math import comb
    pmf = [comb(n, i) * 0.5 ** n for i in range(n + 1)]
    obs = pmf[k]
    return min(1.0, sum(p for p in pmf if p <= obs + 1e-15))


def main():
    results = read_jsonl(common.REPO / "results" / "results.jsonl")
    by_arm = {(r["dataset"], r["arm"]): r for r in results}

    for ds in ["ucf", "xd"]:
        got = metric(by_arm[(ds, "baseline")], ds)
        assert abs(got - VADCLIP_REF[ds]["baseline"]) <= 1e-4, (ds, got)

    cases = []
    for ds in ["ucf", "xd"]:
        base = metric(by_arm[(ds, "baseline")], ds)
        effect = metric(by_arm[(ds, "dbs_msdg")], ds) - base
        cases.append({"host": "vadclip", "dataset": ds, "metric":
                      "auc1" if ds == "ucf" else "ap2",
                      "baseline": base,
                      "distance_only": VADCLIP_REF[ds]["distance_only"],
                      "dbs_msdg": metric(by_arm[(ds, "dbs_msdg")], ds),
                      "effect": round(effect, 4)})

    for host, fname in [("edss", "branch_edss.jsonl"),
                        ("dsanet", "branch_dsanet_official.jsonl"),
                        ("reba", "branch_reba.jsonl")]:
        rows = read_jsonl(common.REPO / "results" / fname)
        rows_ds = {}
        for r in rows:
            rows_ds.setdefault(r["dataset"], {})[r["arm"]] = r
        for ds in ["ucf", "xd"]:
            r = rows_ds[ds]
            base = metric(r["baseline"], ds)
            cases.append({
                "host": host, "dataset": ds,
                "metric": "auc1" if ds == "ucf" else "ap2",
                "baseline": base,
                "distance_only": metric(r["distance_only"], ds),
                "dbs_msdg": metric(r["dbs_msdg"], ds),
                "effect": round(metric(r["dbs_msdg"], ds) - base, 4),
            })

    for c in cases:
        c["delta_screen"] = round(c["baseline"] - c["distance_only"], 4)
        c["apply"] = c["delta_screen"] < 0
        # delta_screen < 0 means the similarity branch is harmful standalone, so
        # suppressing it (as DBS does) is predicted to raise the fused score.
        c["predicted_sign"] = 1 if c["apply"] else -1
        c["near_zero"] = abs(c["effect"]) <= 0.0005
        c["sign_agrees"] = (bool(np.sign(c["effect"]) == np.sign(c["predicted_sign"]))
                            if not c["near_zero"] else None)

    decisive = [c for c in cases if not c["near_zero"]]
    agree = sum(1 for c in decisive if c["sign_agrees"])
    n = len(cases)
    k = sum(1 for c in cases if np.sign(c["effect"]) == np.sign(c["predicted_sign"]))

    deltas = np.array([c["delta_screen"] for c in cases])
    effects = np.array([c["effect"] for c in cases])
    rho, p_rho = spearmanr(deltas, effects)

    sensitivity = []
    for m in [0.0, 0.001, 0.002, 0.003]:
        dec = [(c["host"], c["dataset"], c["delta_screen"] < -m) for c in cases]
        applied_harm = sum(1 for c in cases
                           if c["delta_screen"] < -m and c["effect"] < 0)
        missed_help = sum(1 for c in cases
                          if not (c["delta_screen"] < -m) and c["effect"] > 0.0005)
        sensitivity.append({
            "margin": m,
            "applied_cases": [f"{h}/{d}" for h, d, a in dec if a],
            "harmful_applied": applied_harm,
            "beneficial_missed": missed_help,
        })

    out = {
        "_meta": common.meta("python analysis/screen_test.py"),
        "cases": cases,
        "concordance": {
            "all_cases": f"{k}/{n}",
            "decisive_cases": f"{agree}/{len(decisive)}",
            "near_zero_cases": [f"{c['host']}/{c['dataset']}" for c in cases
                                if c["near_zero"]],
            "p_two_sided_all": round(exact_binom_two_sided(k, n), 5),
            "p_two_sided_decisive": round(exact_binom_two_sided(agree, len(decisive)), 5),
            "p_one_sided_all": round(0.5 ** n, 5),
        },
        "spearman": {"rho": round(float(rho), 4), "p": round(float(p_rho), 4)},
        "sensitivity": sensitivity,
    }
    path = common.out_dir() / "screen_test.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"{'host':8} {'ds':4} {'base':>7} {'dist':>7} {'screen_d':>9} "
          f"{'apply':>6} {'effect':>8} {'agree':>6}")
    for c in cases:
        print(f"{c['host']:8} {c['dataset']:4} {c['baseline']:7.4f} "
              f"{c['distance_only']:7.4f} {c['delta_screen']:+9.4f} "
              f"{str(c['apply']):>6} {c['effect']:+8.4f} "
              f"{str(c['sign_agrees']):>6}")
    print(f"\nconcordance: all {k}/{n}, decisive {agree}/{len(decisive)}, "
          f"near-zero {out['concordance']['near_zero_cases']}")
    print(f"binomial p (two-sided, all {n}): {out['concordance']['p_two_sided_all']}; "
          f"decisive {len(decisive)}: {out['concordance']['p_two_sided_decisive']}")
    print(f"spearman rho={rho:.3f} (p={p_rho:.4f})")
    for s in sensitivity:
        print(f"margin {s['margin']:.3f}: applied={s['applied_cases']} "
              f"harmful_applied={s['harmful_applied']} "
              f"beneficial_missed={s['beneficial_missed']}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
