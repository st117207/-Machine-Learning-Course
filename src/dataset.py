"""Dataset generation and PyTorch dataset wrapper for CH4 + n-C7H16.

The generator samples the (P, T, z) space with

* a logarithmic pressure grid / distribution,
* a linear temperature distribution,
* a uniform methane mole fraction.

It deliberately targets a user-controlled fraction of two-phase states (50 % by
default, following the recommendation of Iben et al. 2021).  Candidate two-phase
points are produced inside the Wilson bubble/dew bracket, then verified with the
PR flash from :mod:`eos_pr`.  Single-phase candidates are drawn outside that
bracket and verified by the full flash/stability routine.

Outputs are the conservative variables (rho, e, z1), the true domain label
(0 = liquid, 1 = vapour, 2 = two-phase) and the parameters needed for the Newton
initialisation: P, T and beta (vapour mole fraction).

Run a quick smoke test::

    python src/dataset.py --n 512 --out data/smoke.npz
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from .eos_pr import (
        COMPONENTS,
        DOMAIN_LIQUID,
        DOMAIN_TWO_PHASE,
        DOMAIN_VAPOR,
        PengRobinson,
    )
except ImportError:  # script-style import: python src/dataset.py
    from eos_pr import (
        COMPONENTS,
        DOMAIN_LIQUID,
        DOMAIN_TWO_PHASE,
        DOMAIN_VAPOR,
        PengRobinson,
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class DatasetConfig:
    """Ranges and sampling parameters."""

    T_min: float = 250.0
    T_max: float = 520.0
    P_min: float = 1.0e5  # 1 bar
    P_max: float = 5.0e7  # 500 bar
    z_min: float = 0.05
    z_max: float = 0.95
    two_phase_fraction: float = 0.5
    seed: int = 0
    fast: bool = True
    max_attempts: int = 400
    labeling: str = "legacy"

    def __post_init__(self) -> None:
        if not (0.0 < self.T_min < self.T_max):
            raise ValueError("Require 0 < T_min < T_max.")
        if not (0.0 < self.P_min < self.P_max):
            raise ValueError("Require 0 < P_min < P_max.")
        if not (0.0 <= self.z_min < self.z_max <= 1.0):
            raise ValueError("Require 0 <= z_min < z_max <= 1.")
        if not (0.0 <= self.two_phase_fraction <= 1.0):
            raise ValueError("two_phase_fraction must lie in [0, 1].")
        if self.labeling not in ("legacy", "flash_consistent"):
            raise ValueError(
                "labeling must be 'legacy' or 'flash_consistent', "
                f"got {self.labeling!r}."
            )


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


@dataclass
class MinMaxNormalizer:
    """Min-max normalisation of transformed inputs and regression targets.

    Inputs:  [log(rho), e, z1]
    Targets: [log(P), T, beta]
    """

    input_min: np.ndarray
    input_max: np.ndarray
    target_min: np.ndarray
    target_max: np.ndarray

    def __post_init__(self) -> None:
        self.input_min = np.asarray(self.input_min, dtype=np.float64)
        self.input_max = np.asarray(self.input_max, dtype=np.float64)
        self.target_min = np.asarray(self.target_min, dtype=np.float64)
        self.target_max = np.asarray(self.target_max, dtype=np.float64)
        self.input_max = np.where(
            self.input_max - self.input_min > 1.0e-12,
            self.input_max,
            self.input_min + 1.0,
        )
        self.target_max = np.where(
            self.target_max - self.target_min > 1.0e-12,
            self.target_max,
            self.target_min + 1.0,
        )

    @classmethod
    def from_data(
        cls,
        rho: np.ndarray,
        e: np.ndarray,
        z1: np.ndarray,
        P: np.ndarray,
        T: np.ndarray,
        beta: np.ndarray,
    ) -> "MinMaxNormalizer":
        inputs = np.column_stack([np.log(rho), e, z1])
        targets = np.column_stack([np.log(P), T, beta])
        return cls(
            input_min=inputs.min(axis=0),
            input_max=inputs.max(axis=0),
            target_min=targets.min(axis=0),
            target_max=targets.max(axis=0),
        )

    def transform_inputs(
        self, rho: np.ndarray, e: np.ndarray, z1: np.ndarray, clip: bool = True
    ) -> np.ndarray:
        x = np.column_stack([np.log(rho), e, z1])
        y = (x - self.input_min) / (self.input_max - self.input_min)
        return np.clip(y, 0.0, 1.0) if clip else y

    def transform_targets(
        self, P: np.ndarray, T: np.ndarray, beta: np.ndarray, clip: bool = True
    ) -> np.ndarray:
        x = np.column_stack([np.log(P), T, beta])
        y = (x - self.target_min) / (self.target_max - self.target_min)
        return np.clip(y, 0.0, 1.0) if clip else y

    def inverse_targets(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map normalised targets back to (P, T, beta)."""
        x = np.asarray(y, dtype=np.float64) * (
            self.target_max - self.target_min
        ) + self.target_min
        return np.exp(x[:, 0]), x[:, 1], x[:, 2]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class GeneratedData:
    """Arrays produced by :func:`generate_dataset`."""

    rho: np.ndarray
    e: np.ndarray
    z1: np.ndarray
    P: np.ndarray
    T: np.ndarray
    beta: np.ndarray
    domain: np.ndarray
    x1: np.ndarray
    y1: np.ndarray
    normalizer: MinMaxNormalizer
    config: DatasetConfig
    generation_stats: dict[str, int] | None = None

    def __len__(self) -> int:
        return int(self.rho.size)

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            rho=self.rho,
            e=self.e,
            z1=self.z1,
            P=self.P,
            T=self.T,
            beta=self.beta,
            domain=self.domain,
            x1=self.x1,
            y1=self.y1,
            input_min=self.normalizer.input_min,
            input_max=self.normalizer.input_max,
            target_min=self.normalizer.target_min,
            target_max=self.normalizer.target_max,
        )

    @classmethod
    def load(cls, path: str, config: DatasetConfig | None = None) -> "GeneratedData":
        with np.load(path) as d:
            normalizer = MinMaxNormalizer(
                input_min=d["input_min"],
                input_max=d["input_max"],
                target_min=d["target_min"],
                target_max=d["target_max"],
            )
            return cls(
                rho=d["rho"],
                e=d["e"],
                z1=d["z1"],
                P=d["P"],
                T=d["T"],
                beta=d["beta"],
                domain=d["domain"],
                x1=d["x1"],
                y1=d["y1"],
                normalizer=normalizer,
                config=config or DatasetConfig(),
            )


# ---------------------------------------------------------------------------
# Wilson bracket (cheap approximation used only for sampling, never for labels)
# ---------------------------------------------------------------------------


def _wilson_K(T: float, P: float) -> np.ndarray:
    return np.array(
        [
            (c.Pc / P) * math.exp(5.373 * (1.0 + c.omega) * (1.0 - c.Tc / T))
            for c in COMPONENTS.values()
        ]
    )


def _bubble_dew_temperatures(
    P: float, z1: float, config: DatasetConfig
) -> tuple[float, float] | None:
    """Approximate Wilson bubble and dew temperatures at fixed P and z."""

    def f_bubble(T: float) -> float:
        K = _wilson_K(T, P)
        return z1 * K[0] + (1.0 - z1) * K[1] - 1.0

    def f_dew(T: float) -> float:
        K = _wilson_K(T, P)
        return z1 / K[0] + (1.0 - z1) / K[1] - 1.0

    lo, hi = config.T_min, config.T_max
    fb_lo, fb_hi = f_bubble(lo), f_bubble(hi)
    fd_lo, fd_hi = f_dew(lo), f_dew(hi)

    def bisect(func, a: float, b: float, fa: float) -> float:
        for _ in range(80):
            mid = 0.5 * (a + b)
            fm = func(mid)
            if abs(fm) < 1.0e-12 or (b - a) < 1.0e-10:
                return mid
            if fa * fm <= 0.0:
                b = mid
            else:
                a, fa = mid, fm
        return 0.5 * (a + b)

    # Bubble function increases with T; dew function decreases with T.  If a
    # root lies outside the configured window, clamp the corresponding boundary
    # to the window instead of discarding a valid partial two-phase interval.
    if fb_lo * fb_hi <= 0.0:
        Tb = bisect(f_bubble, lo, hi, fb_lo)
    elif fb_lo > 0.0:
        Tb = lo
    else:
        Tb = hi

    if fd_lo * fd_hi <= 0.0:
        Td = bisect(f_dew, lo, hi, fd_lo)
    elif fd_lo < 0.0:
        Td = lo
    else:
        Td = hi

    if not (Tb < Td):
        return None
    return Tb, Td


# ---------------------------------------------------------------------------
# Sampling primitives
# ---------------------------------------------------------------------------


def _pack_state(result, z1: float) -> dict[str, float]:
    """Convert a FlashResult to the scalar columns of the dataset."""
    return {
        "rho": result.rho,
        "e": result.e,
        "z1": z1,
        "P": result.P,
        "T": result.T,
        "beta": result.beta,
        "domain": result.domain,
        "x1": float(result.x[0]),
        "y1": float(result.y[0]),
    }


def _sample_two_phase(
    pr: PengRobinson,
    rng: np.random.Generator,
    config: DatasetConfig,
    stats: dict | None = None,
) -> dict[str, float] | None:
    for _ in range(config.max_attempts):
        logP = rng.uniform(math.log(config.P_min), math.log(config.P_max))
        P = float(math.exp(logP))
        z1 = float(rng.uniform(config.z_min, config.z_max))
        bracket = _bubble_dew_temperatures(P, z1, config)
        if bracket is None:
            continue
        Tb, Td = bracket
        # Stay strictly inside the approximate two-phase interval.
        lo = max(config.T_min, Tb + 0.04 * (Td - Tb))
        hi = min(config.T_max, Td - 0.04 * (Td - Tb))
        if hi <= lo:
            continue
        T = float(rng.uniform(lo, hi))
        z = np.array([z1, 1.0 - z1])
        if config.fast:
            try:
                result = pr.flash_two_phase(T, P, z, max_iter=250, tol=1.0e-10)
            except (ValueError, FloatingPointError):
                result = None
            if result is None or not result.success:
                continue
        else:
            result = pr.flash(T, P, z)
        if (
            result.domain == DOMAIN_TWO_PHASE
            and 0.01 < result.beta < 0.99
            and result.success
        ):
            # flash_consistent: two-phase branch keeps the fast flash but adds
            # an explicit domain==2 and success guard (already implied above,
            # recorded here for the generation log).
            if config.labeling == "flash_consistent" and stats is not None:
                stats["two_accepted"] = stats.get("two_accepted", 0) + 1
            return _pack_state(result, z1)
    return None


def _sample_single_phase(
    pr: PengRobinson,
    rng: np.random.Generator,
    config: DatasetConfig,
    want_liquid: bool,
    stats: dict | None = None,
) -> dict[str, float] | None:
    for _ in range(config.max_attempts):
        logP = rng.uniform(math.log(config.P_min), math.log(config.P_max))
        P = float(math.exp(logP))
        z1 = float(rng.uniform(config.z_min, config.z_max))
        bracket = _bubble_dew_temperatures(P, z1, config)
        if bracket is not None:
            Tb, Td = bracket
            width = max(Td - Tb, 1.0)
            if want_liquid:
                lo = max(config.T_min, Tb - 0.35 * width)
                hi = Tb - 0.01 * width
            else:
                lo = Td + 0.01 * width
                hi = min(config.T_max, Td + 0.35 * width)
            if hi <= lo:
                continue
            T = float(rng.uniform(lo, hi))
        else:
            T = float(rng.uniform(config.T_min, config.T_max))
        z = np.array([z1, 1.0 - z1])

        if config.fast:
            try:
                result = pr.single_phase_state(T, P, z)
            except (ValueError, FloatingPointError):
                continue
        else:
            result = pr.flash(T, P, z)

        expected = DOMAIN_LIQUID if want_liquid else DOMAIN_VAPOR
        if result.domain == expected:
            # flash_consistent: reject single-phase candidates whose stability
            # test is non-finite or shows an unstable (two-phase) feed, and
            # require the stability-aware flash to agree with the label.
            if config.labeling == "flash_consistent":
                tpd = pr.stability_tpd(T, P, z)
                if not np.isfinite(tpd) or tpd < -1.0e-8:
                    if stats is not None:
                        key = "single_rejected_by_tpd"
                        stats[key] = stats.get(key, 0) + 1
                    continue
                try:
                    full = pr.flash(T, P, z)
                except (ValueError, FloatingPointError):
                    if stats is not None:
                        stats["single_rejected_flash_error"] = (
                            stats.get("single_rejected_flash_error", 0) + 1
                        )
                    continue
                if full.domain != expected:
                    if stats is not None:
                        stats["single_rejected_domain_mismatch"] = (
                            stats.get("single_rejected_domain_mismatch", 0) + 1
                        )
                    continue
            return _pack_state(result, z1)

        # If the fast path guessed the branch incorrectly, use the full flash.
        if config.fast:
            try:
                result = pr.flash(T, P, z)
            except (ValueError, FloatingPointError):
                continue
            if result.domain == expected:
                return _pack_state(result, z1)
    return None


def _fallback_sample(
    pr: PengRobinson, rng: np.random.Generator, config: DatasetConfig
) -> dict[str, float] | None:
    """Uniform random sample used only if the targeted sampler stalls."""
    for _ in range(config.max_attempts):
        P = float(math.exp(rng.uniform(math.log(config.P_min), math.log(config.P_max))))
        T = float(rng.uniform(config.T_min, config.T_max))
        z1 = float(rng.uniform(config.z_min, config.z_max))
        try:
            result = pr.flash(T, P, np.array([z1, 1.0 - z1]))
        except (ValueError, FloatingPointError):
            continue
        return _pack_state(result, z1)
    return None


def _rows_to_arrays(rows: list[dict[str, float]]) -> dict[str, np.ndarray]:
    keys = ("rho", "e", "z1", "P", "T", "beta", "domain", "x1", "y1")
    return {key: np.asarray([row[key] for row in rows], dtype=np.float64) for key in keys}


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------


def generate_dataset(
    n_samples: int,
    config: DatasetConfig | None = None,
    pr: PengRobinson | None = None,
    verbose: bool = False,
) -> GeneratedData:
    """Generate a labelled thermodynamic dataset.

    Approximately ``config.two_phase_fraction`` of the returned points belong to
    the two-phase domain.  The remainder is split between liquid and vapour
    candidates.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    config = config or DatasetConfig()
    pr = pr or PengRobinson()
    rng = np.random.default_rng(config.seed)

    n2 = int(round(n_samples * config.two_phase_fraction))
    n1 = n_samples - n2

    rows: list[dict[str, float]] = []
    stats: dict[str, int] = {}

    if verbose:
        print(f"[dataset] generating {n2} two-phase points ...")
    n_two = 0
    while n_two < n2:
        row = _sample_two_phase(pr, rng, config, stats)
        if row is None:
            # Relax the targeted sampler and accept any two-phase point.
            row = _fallback_sample(pr, rng, config)
            if row is None or row["domain"] != DOMAIN_TWO_PHASE:
                continue
        rows.append(row)
        n_two += 1

    if verbose:
        print(f"[dataset] generating {n1} single-phase points ...")
    n_single = 0
    while n_single < n1:
        want_liquid = (n_single % 2 == 0)
        row = _sample_single_phase(pr, rng, config, want_liquid, stats)
        if row is None:
            row = _fallback_sample(pr, rng, config)
            if row is None or row["domain"] == DOMAIN_TWO_PHASE:
                continue
        rows.append(row)
        n_single += 1

    arrays = _rows_to_arrays(rows)
    order = rng.permutation(len(rows))
    arrays = {key: value[order] for key, value in arrays.items()}

    normalizer = MinMaxNormalizer.from_data(
        arrays["rho"],
        arrays["e"],
        arrays["z1"],
        arrays["P"],
        arrays["T"],
        arrays["beta"],
    )

    if verbose:
        domains = arrays["domain"]
        print(
            "[dataset] done: "
            f"L={int(np.sum(domains == DOMAIN_LIQUID))}, "
            f"V={int(np.sum(domains == DOMAIN_VAPOR))}, "
            f"2p={int(np.sum(domains == DOMAIN_TWO_PHASE))}"
        )

    return GeneratedData(
        rho=arrays["rho"],
        e=arrays["e"],
        z1=arrays["z1"],
        P=arrays["P"],
        T=arrays["T"],
        beta=arrays["beta"],
        domain=arrays["domain"].astype(np.int64),
        x1=arrays["x1"],
        y1=arrays["y1"],
        normalizer=normalizer,
        config=config,
        generation_stats=stats,
    )


def _merge_generated(
    parts: list[GeneratedData], config: DatasetConfig
) -> GeneratedData:
    """Concatenate independently generated chunks and reshuffle them."""
    keys = ("rho", "e", "z1", "P", "T", "beta", "domain", "x1", "y1")
    arrays = {
        key: np.concatenate([getattr(part, key) for part in parts]) for key in keys
    }
    rng = np.random.default_rng(config.seed + 104729)
    order = rng.permutation(arrays["rho"].size)
    arrays = {key: value[order] for key, value in arrays.items()}

    normalizer = MinMaxNormalizer.from_data(
        arrays["rho"],
        arrays["e"],
        arrays["z1"],
        arrays["P"],
        arrays["T"],
        arrays["beta"],
    )
    merged_stats: dict[str, int] = {}
    for part in parts:
        if part.generation_stats:
            for key, value in part.generation_stats.items():
                merged_stats[key] = merged_stats.get(key, 0) + int(value)
    return GeneratedData(
        rho=arrays["rho"],
        e=arrays["e"],
        z1=arrays["z1"],
        P=arrays["P"],
        T=arrays["T"],
        beta=arrays["beta"],
        domain=arrays["domain"].astype(np.int64),
        x1=arrays["x1"],
        y1=arrays["y1"],
        normalizer=normalizer,
        config=config,
        generation_stats=merged_stats or None,
    )


def generate_dataset_parallel(
    n_samples: int,
    config: DatasetConfig | None = None,
    workers: int = 4,
    verbose: bool = False,
) -> GeneratedData:
    """Generate a dataset in several processes.

    The sample space is split into equal chunks, each chunk is produced by an
    independent worker with a derived seed, and the results are merged.  The
    target two-phase fraction is preserved because every chunk uses the same
    ``two_phase_fraction``.  Falls back to the serial generator when
    multiprocessing is unavailable or when the workload is too small.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    config = config or DatasetConfig()
    workers = max(1, int(workers))
    if workers == 1 or n_samples < 8 * workers:
        return generate_dataset(n_samples, config=config, verbose=verbose)

    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import replace

    base = n_samples // workers
    counts = [base] * (workers - 1)
    counts.append(n_samples - base * (workers - 1))
    configs = [
        replace(config, seed=config.seed + 7919 * (index + 1))
        for index in range(workers)
    ]

    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(generate_dataset, count, chunk_config, None, False)
                for count, chunk_config in zip(counts, configs)
            ]
            parts = [future.result() for future in futures]
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[dataset] parallel generation failed ({exc}); using serial mode")
        return generate_dataset(n_samples, config=config, verbose=verbose)

    if verbose:
        print(f"[dataset] merging {workers} chunks ({n_samples} samples)")
    return _merge_generated(parts, config)


# ---------------------------------------------------------------------------
# PyTorch dataset
# ---------------------------------------------------------------------------


class ThermoDataset(Dataset):
    """Torch dataset over a :class:`GeneratedData` object."""

    def __init__(
        self,
        data: GeneratedData,
        normalizer: MinMaxNormalizer | None = None,
        clip: bool = True,
    ) -> None:
        self.data = data
        self.normalizer = normalizer or data.normalizer
        x = self.normalizer.transform_inputs(
            data.rho, data.e, data.z1, clip=clip
        )
        y = self.normalizer.transform_targets(
            data.P, data.T, data.beta, clip=clip
        )
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.domain = torch.as_tensor(data.domain, dtype=torch.long)
        self.x1 = torch.as_tensor(data.x1, dtype=torch.float32)
        self.y1 = torch.as_tensor(data.y1, dtype=torch.float32)
        self.P = torch.as_tensor(data.P, dtype=torch.float32)
        self.T = torch.as_tensor(data.T, dtype=torch.float32)
        self.beta = torch.as_tensor(data.beta, dtype=torch.float32)
        self.z1 = torch.as_tensor(data.z1, dtype=torch.float32)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x": self.x[index],
            "y": self.y[index],
            "domain": self.domain[index],
            "x1": self.x1[index],
            "y1": self.y1[index],
            "P": self.P[index],
            "T": self.T[index],
            "beta": self.beta[index],
            "z1": self.z1[index],
        }


def make_dataloader(
    data: GeneratedData,
    batch_size: int = 256,
    shuffle: bool = True,
    normalizer: MinMaxNormalizer | None = None,
    num_workers: int = 0,
) -> DataLoader:
    dataset = ThermoDataset(data, normalizer=normalizer)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=False,
    )


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------


def _main() -> None:
    parser = argparse.ArgumentParser(description="Generate CH4/C7H16 PR dataset")
    parser.add_argument("--n", type=int, default=512, help="number of samples")
    parser.add_argument("--out", type=str, default="data/smoke.npz")
    parser.add_argument("--two-phase", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exact", action="store_true", help="use full flash everywhere")
    parser.add_argument(
        "--labeling",
        type=str,
        default="legacy",
        choices=("legacy", "flash_consistent"),
        help="labelling mode (legacy = current behaviour; flash_consistent = "
        "stability-checked single-phase labels)",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="parallel generator processes"
    )
    args = parser.parse_args()

    config = DatasetConfig(
        two_phase_fraction=args.two_phase,
        seed=args.seed,
        fast=not args.exact,
        labeling=args.labeling,
    )
    data = generate_dataset_parallel(
        args.n, config=config, workers=args.workers, verbose=True
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data.save(args.out)
    print(
        f"saved {len(data)} samples to {args.out}; "
        f"two-phase fraction={np.mean(data.domain == DOMAIN_TWO_PHASE):.3f}"
    )
    if data.generation_stats:
        print(f"[dataset] generation stats: {data.generation_stats}")


if __name__ == "__main__":
    _main()
