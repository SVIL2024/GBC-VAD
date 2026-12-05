"""Shared helpers for the GBC-VAD revision analyses (CPU, Python 3.8).

These are analysis-only utilities: they do not change the released method or
any checkpoint. Adjacency construction follows figures/make_adjacency_figure.py
in the manuscript package, which reproduces the published 97.7% density and
87% lag mass.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DEFAULT_VADCLIP = "E:/program/referCode/VadCLIP-main"
T = 256
FAR = 32
UCF_NORMAL = "Normal"
XD_NORMAL = "A"


def out_dir() -> Path:
    d = Path(__file__).resolve().parent / "out"
    d.mkdir(parents=True, exist_ok=True)
    return d


def meta(command: str = "", vadclip_root: str = DEFAULT_VADCLIP) -> dict:
    return {
        "vadclip_root": str(vadclip_root),
        "device": "cpu",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "command": command,
    }


def resolve_paths(vadclip_root: str = DEFAULT_VADCLIP):
    from gbc import paths as P

    return P.resolve(vadclip_root)


def load_model(ds: str, device: str = "cpu", vadclip_root: str = DEFAULT_VADCLIP):
    from gbc.model import GBCVadCLIP

    return GBCVadCLIP(ds, device, vadclip_root=vadclip_root)


def collect_windows(ds: str, n_anom: int = 10, n_norm: int = 10,
                    vadclip_root: str = DEFAULT_VADCLIP):
    """First n_anom anomaly + n_norm normal videos with >= T snippets."""
    p = resolve_paths(vadclip_root)
    from gbc.model import CFG

    csv = p.list_dir / CFG[ds]["test_list"]
    df = pd.read_csv(csv)
    normal_label = UCF_NORMAL if ds == "ucf" else XD_NORMAL
    picks = {"anom": [], "norm": []}
    for _, row in df.iterrows():
        key = "norm" if str(row["label"]) == normal_label else "anom"
        want = n_norm if key == "norm" else n_anom
        if len(picks[key]) >= want:
            continue
        feat = np.load(row["path"])
        if feat.shape[0] < T:
            continue
        picks[key].append({
            "feat": np.asarray(feat[:T], dtype=np.float32),
            "label": str(row["label"]),
            "path": str(row["path"]),
        })
        if len(picks["anom"]) >= n_anom and len(picks["norm"]) >= n_norm:
            break
    return picks["anom"] + picks["norm"]


def transform(model, feat: np.ndarray) -> "torch.Tensor":
    """Temporal-Transformer stage of CLIPVAD.encode_video (see reference fig)."""
    import torch

    x = torch.tensor(np.asarray(feat, dtype=np.float32)).unsqueeze(0)  # 1 x T x 512
    pos = torch.arange(T).unsqueeze(0).expand(x.shape[0], -1)
    fpe = model.frame_position_embeddings(pos).permute(1, 0, 2)
    img = x.permute(1, 0, 2) + fpe
    with torch.no_grad():
        z, _ = model.temporal((img, None))
    return z.permute(1, 0, 2)[0]


def similarity_adjacency(z: "torch.Tensor", theta: float = 0.7):
    """Official adj4: cosine similarity, threshold >= theta, row softmax.

    Returns (adj, keep). `keep` is the boolean support, needed for density: the
    softmax gives masked entries exp(0) > 0, so `adj > 0` would always be dense.
    """
    import torch

    zz = z.double()
    sim = zz @ zz.t()
    norm = torch.norm(zz, p=2, dim=1, keepdim=True)
    sim = sim / (norm @ norm.t() + 1e-20)
    keep = sim >= theta
    sim = torch.where(keep, sim, torch.zeros_like(sim))
    return torch.softmax(sim, dim=1).numpy(), keep.numpy()


def distance_adjacency(tau1: float = float(np.e), tau2: float = float(np.e),
                       alpha: float = 1.0) -> np.ndarray:
    idx = np.arange(T)
    lag = np.abs(idx[:, None] - idx[None, :]).astype(np.float64)
    return alpha * np.exp(-lag / tau1) + (1.0 - alpha) * np.exp(-lag / tau2)


def row_normalize(A: np.ndarray) -> np.ndarray:
    s = A.sum(axis=1, keepdims=True)
    return A / np.clip(s, 1e-12, None)


def lag_profile(adj: np.ndarray) -> np.ndarray:
    rows = adj / np.clip(adj.sum(axis=1, keepdims=True), 1e-12, None)
    out = np.zeros(adj.shape[0])
    for lag in range(adj.shape[0]):
        out[lag] = np.mean([rows[i, i + lag] for i in range(adj.shape[0] - lag)])
    return out / out.sum()


def graph_stats(A: np.ndarray, z: "torch.Tensor", far: int = FAR,
                support: np.ndarray = None) -> dict:
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    if support is None:
        off = A.copy()
        np.fill_diagonal(off, 0.0)
        density = float((off > 0).sum() / (n * (n - 1)))
    else:
        sup = np.asarray(support, dtype=bool).copy()
        np.fill_diagonal(sup, False)
        density = float(sup.sum() / (n * (n - 1)))

    rows = A / np.clip(A.sum(axis=1, keepdims=True), 1e-12, None)
    rows = np.clip(rows, 1e-300, None)
    ent = -(rows * np.log(rows)).sum(axis=1)
    row_entropy_norm = float(ent.mean() / np.log(n))

    lp = lag_profile(A)
    lag_mass_far = float(lp[far:].sum())

    W = 0.5 * (A + A.T)
    deg = W.sum(axis=1)
    dinv = 1.0 / np.sqrt(np.clip(deg, 1e-12, None))
    Wn = (W * dinv[:, None]) * dinv[None, :]
    absev = np.abs(np.linalg.eigvalsh(Wn))
    total = absev.sum()
    p = absev / total
    p = np.clip(p, 1e-300, None)
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    top1_share = float(absev[-1] / total)

    Z = z.detach().cpu().numpy().astype(np.float64)
    L = np.eye(n) - Wn
    num = float(np.einsum("ij,ia,ja->", L, Z, Z))
    den = float(np.einsum("ia,ia->", Z, Z))
    dirichlet = num / den if den > 0 else float("nan")

    return {
        "density": density,
        "row_entropy_norm": row_entropy_norm,
        "lag_mass_far": lag_mass_far,
        "eff_rank": eff_rank,
        "dirichlet": float(dirichlet),
        "top1_share": top1_share,
    }
