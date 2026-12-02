"""Path resolution for the GBC-VAD release.

This repository deliberately does not include VadCLIP checkpoints, CLIP features,
or dataset lists. Point the package to a local VadCLIP checkout with either:

    export VADCLIP_ROOT=/path/to/VadCLIP

or:

    python -m gbc.evaluate --vadclip-root /path/to/VadCLIP
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ReleasePaths:
    vadclip_root: Path
    vadclip_src: Path
    list_dir: Path
    data_dir: Path
    results_dir: Path

    def as_namespace(self) -> SimpleNamespace:
        return SimpleNamespace(
            root=self.vadclip_root,
            src=self.vadclip_src,
            list=self.list_dir,
            data=self.data_dir,
            out=self.results_dir,
        )


def _looks_like_vadclip(path: Path) -> bool:
    return (path / "src" / "model.py").is_file() and (path / "list").is_dir()


def resolve(vadclip_root: str | os.PathLike | None = None,
            results_dir: str | os.PathLike | None = None) -> ReleasePaths:
    """Resolve external VadCLIP paths and make its ``src`` importable."""
    candidates = []
    if vadclip_root is not None:
        candidates.append(Path(vadclip_root).expanduser())
    for env_key in ("VADCLIP_ROOT", "VADCLIP_SRC"):
        if os.environ.get(env_key):
            candidates.append(Path(os.environ[env_key]).expanduser())
    candidates.extend([
        REPO_ROOT.parent / "VadCLIP-main",
        REPO_ROOT.parent / "VadCLIP",
        REPO_ROOT / "VadCLIP-main",
        REPO_ROOT / "VadCLIP",
    ])

    root = None
    for cand in candidates:
        cand = cand.resolve()
        if _looks_like_vadclip(cand):
            root = cand
            break
        # Allow users to pass the `src` directory directly.
        if cand.name == "src" and _looks_like_vadclip(cand.parent):
            root = cand.parent.resolve()
            break
    if root is None:
        searched = "\n  ".join(str(c.resolve()) for c in candidates)
        raise FileNotFoundError(
            "Could not locate the official VadCLIP checkout. Searched:\n  "
            + searched
            + "\nSet VADCLIP_ROOT or pass --vadclip-root."
        )

    src = (root / "src").resolve()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))

    out = Path(results_dir).expanduser().resolve() if results_dir else (REPO_ROOT / "results").resolve()
    out.mkdir(parents=True, exist_ok=True)

    return ReleasePaths(
        vadclip_root=root,
        vadclip_src=src,
        list_dir=(root / "list").resolve(),
        data_dir=(root / "data").resolve(),
        results_dir=out,
    )
