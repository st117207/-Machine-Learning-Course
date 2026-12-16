"""Create a labelled test/validation dataset .npz with an explicit labelling mode.

Thin CLI over :func:`dataset.generate_dataset_parallel`.  It does not touch
``data/`` by default: write to ``work/out/`` or any explicit ``--out`` path.

The default arguments reproduce the canonical ``data/test_2048.npz`` exactly
(seed 271828, n 2048, fast flash, two-phase fraction 0.5, 8 workers) in
``legacy`` mode; pass ``--labeling flash_consistent`` to obtain the
stability-checked variant.

Examples::

    python scripts/make_test_fc.py --out work/out/test_2048_fc.npz \\
        --labeling flash_consistent
    python scripts/make_test_fc.py --out work/out/test_2048_legacy_check.npz \\
        --labeling legacy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from dataset import (  # noqa: E402
    DatasetConfig,
    DOMAIN_TWO_PHASE,
    generate_dataset_parallel,
)

CORE = ["rho", "e", "z1", "P", "T", "beta", "domain", "x1", "y1"]


def digest(arrs: dict, keys) -> str:
    h = hashlib.sha256()
    for k in sorted(keys):
        a = np.ascontiguousarray(arrs[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--seed", type=int, default=271_828)
    p.add_argument("--two-phase", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--exact", action="store_true", help="use full flash (fast=False)")
    p.add_argument(
        "--labeling",
        type=str,
        default="legacy",
        choices=("legacy", "flash_consistent"),
    )
    args = p.parse_args(argv)

    config = DatasetConfig(
        two_phase_fraction=args.two_phase,
        seed=args.seed,
        fast=not args.exact,
        labeling=args.labeling,
    )
    data = generate_dataset_parallel(
        args.n, config=config, workers=args.workers, verbose=True
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    data.save(args.out)

    arrs = {k: getattr(data, k) for k in CORE}
    core_digest = digest(arrs, CORE)
    dom = data.domain.astype(int)
    counts = {name: int((dom == i).sum()) for i, name in enumerate(("L", "V", "2p"))}
    info = {
        "out": args.out,
        "n": int(len(data)),
        "seed": args.seed,
        "two_phase_fraction": args.two_phase,
        "workers": args.workers,
        "fast": not args.exact,
        "labeling": args.labeling,
        "digest_core_9": core_digest,
        "domain_counts": counts,
        "two_phase_actual": float(np.mean(dom == DOMAIN_TWO_PHASE)),
        "generation_stats": data.generation_stats,
    }
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
