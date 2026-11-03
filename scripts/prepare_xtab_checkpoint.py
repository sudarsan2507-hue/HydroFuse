r"""Safely turn XTab's published checkpoint into a weights-only file for AutoGluon.

XTab's pre-trained FT-Transformer backbones are published in the official repo
(github.com/BingzhaoZhu/XTab, folder "pretrained checkpoints"); the S3 copy
AutoGluon used to point at now returns 403. A .ckpt is a Python pickle, and
AutoGluon loads it with plain ``torch.load`` - which can execute code embedded
in the file. This script instead loads it with ``weights_only=True`` (tensors
and plain containers only; anything else is refused) and re-saves just the
state dict, so AutoGluon only ever opens a file we produced ourselves.

    # 1. download (3.1 MB) into outputs/benchmark/xtab/iter_2k.ckpt yourself
    # 2. then:
    .venv-tabular\Scripts\python scripts\prepare_xtab_checkpoint.py outputs\benchmark\xtab\iter_2k.ckpt

Writes outputs/benchmark/xtab/xtab_iter_2k.weights.ckpt, which
scripts/benchmark_tabular.py picks up automatically.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "benchmark" / "xtab" / "xtab_iter_2k.weights.ckpt"


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    src = Path(sys.argv[1])
    ckpt = torch.load(src, map_location="cpu", weights_only=True)  # refuses non-tensor pickle payloads
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else None
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        print("Checkpoint does not contain a plain tensor state_dict - refusing to use it.")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state}, OUT)
    n_params = sum(v.numel() for v in state.values())
    print(f"{len(state)} tensors, {n_params:,} parameters -> {OUT}")
    for name in list(state)[:5]:
        print(f"  {name}: {tuple(state[name].shape)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
