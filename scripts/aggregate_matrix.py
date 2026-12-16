"""T11c (BLOCK 11): aggregate the {lambda} x {seed} matrix into CSV / Markdown.

Reads, for every EXPECTED cell (from runs_v2/matrix_config.ps1 lambdas x seeds),
the following artefacts under a root directory (default runs_v2, overridable so
the format can be smoke-tested on a temporary folder):

  <root>/<tag>/history.json            (train.py history)
  <root>/<tag>/benchmark_results.json  (src/benchmark.py)
  <root>/<tag>/per_point.csv           (scripts/per_point_log.py, NN rows)
  <root>/sn/per_point_sn.csv           (optional SN block)
  <root>/<tag>/DONE                    (finished marker)

Fields with no data are reported as NOT_FOUND (never invented).  Produces:

  <out>/matrix_summary.csv
  <out>/matrix_summary.md

Changes in BLOCK 11 (T11c) vs the BLOCK 10 version:
  * the convergence denominator is computed from the ACTUAL benchmark test set
    (``test_set.n`` and ``two_phase_fraction`` in benchmark_results.json), not a
    hard-coded 2048/1978 pair.  For the flash-consistent test set used here the
    true split is 512 liquid / 512 vapour / 1024 two-phase, so the two-phase
    denominator is 1024 (the old "1978 = 2048 - 70" belonged to the OLD legacy
    test set and is now marked explicitly as the old value, not applied).
  * the paired McNemar / Wilcoxon tests compare the SAME SEED's lambda=1e-3 cell
    against its lambda=0 cell, paired by test point ``i`` (the previous version
    compared PINN vs baseline inside one cell, which is a different question).
    Both are reported: the lambda comparison (primary) and the within-cell
    PINN-vs-baseline comparison (secondary, kept for continuity).

Usage::

    python work/scripts/aggregate_matrix.py --root runs_v2 --out work/out/matrix_agg
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = os.path.join(PROJECT_ROOT, "runs_v2", "matrix_config.ps1")
NOT_FOUND = "NOT_FOUND"
# Historical constants of the OLD (legacy) test set.  Kept only for the note.
OLD_TEST_FULL = 2048
OLD_TEST_NON_2P = 70
OLD_TEST_2P = 1978


def read_cfg():
    with open(CFG, "r", encoding="utf-8-sig") as fh:
        text = fh.read()
    lambdas = re.search(r"\$Lambdas\s*=\s*@\(([^)]*)\)", text)
    seeds = re.search(r"\$Seeds\s*=\s*@\(([^)]*)\)", text)
    lam_list = [s.strip().strip('"') for s in lambdas.group(1).split(",") if s.strip()]
    seed_list = [int(s.strip()) for s in seeds.group(1).split(",") if s.strip()]
    return lam_list, seed_list


def cell_tag(lam, seed):
    return f"lam{lam}-seed{seed}"


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return None


def load_csv(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def last(values):
    return values[-1] if values else None


def get(d, *keys, default=NOT_FOUND):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def cell_row(root, lam, seed):
    tag = cell_tag(lam, seed)
    cdir = os.path.join(root, tag)
    row = {"tag": tag, "lambda": lam, "seed": seed}
    row["done"] = os.path.exists(os.path.join(cdir, "DONE"))

    hist = load_json(os.path.join(cdir, "history.json"))
    if hist:
        vp = hist.get("val_physics") or []
        row["best_epoch"] = NOT_FOUND  # set from benchmark checkpoint below
        row["val_mse_last"] = last(hist.get("val_mse"))
        row["val_ce_last"] = last(hist.get("val_ce"))
        row["val_physics_last"] = last(vp)
        et = hist.get("epoch_time") or []
        row["train_time_s"] = float(np.sum(et)) if et else NOT_FOUND
        row["n_epochs_hist"] = len(hist.get("val_loss") or [])
    else:
        for k in ("best_epoch", "val_mse_last", "val_ce_last", "val_physics_last",
                  "train_time_s", "n_epochs_hist"):
            row[k] = NOT_FOUND

    bench = load_json(os.path.join(cdir, "benchmark_results.json"))
    if bench:
        ckpt = get(bench, "checkpoints", "pinn", default={})
        row["best_epoch"] = ckpt.get("epoch", NOT_FOUND)
        row["best_val_score"] = ckpt.get("val_score", NOT_FOUND)
        reg = get(bench, "ablation", "pinn", "regression", default={})
        nb = reg.get("near_boundary", {}) if isinstance(reg, dict) else {}
        row["boundary_n"] = nb.get("n", NOT_FOUND)
        row["boundary_P_mae_bar"] = nb.get("mae_P_bar", NOT_FOUND)
        row["boundary_T_mae_K"] = nb.get("mae_T_K", NOT_FOUND)
        row["boundary_beta_mae"] = nb.get("mae_beta", NOT_FOUND)
        row["boundary_domain_acc"] = nb.get("domain_accuracy_percent", NOT_FOUND)
        row["overall_domain_acc"] = get(bench, "ablation", "pinn", "regression",
                                        "domain_accuracy_percent", default=NOT_FOUND)
        row["test_n"] = get(bench, "test_set", "n", default=NOT_FOUND)
        row["two_phase_fraction"] = get(bench, "test_set", "two_phase_fraction", default=NOT_FOUND)
        row["sn_skipped"] = get(bench, "newton", "sn_skipped", default=NOT_FOUND)
        nn = get(bench, "newton", "neural_newton", default={})
        row["iterations_nn_mean"] = nn.get("mean_iterations_converged", NOT_FOUND)
        row["rtf_nn"] = get(bench, "timing", "nn_single_rtf", default=NOT_FOUND)
    else:
        for k in ("best_epoch", "best_val_score", "boundary_n", "boundary_P_mae_bar",
                  "boundary_T_mae_K", "boundary_beta_mae", "boundary_domain_acc",
                  "overall_domain_acc", "test_n", "two_phase_fraction", "sn_skipped",
                  "iterations_nn_mean", "rtf_nn"):
            row[k] = NOT_FOUND

    pp = load_csv(os.path.join(cdir, "per_point.csv"))
    if pp is not None:
        nn_rows = [r for r in pp if r.get("solver") == "pinn_nn"]
        row["per_point_n"] = len(nn_rows)
        if nn_rows:
            conv = [r["converged_final"] == "True" for r in nn_rows]
            row["per_point_converged_nn"] = int(sum(conv))
            # Count non-finite P_err/T_err explicitly (never silently averaged).
            def _is_nf(s):
                try:
                    return not np.isfinite(float(s))
                except (TypeError, ValueError):
                    return True
            row["per_point_n_nonfinite"] = int(
                sum(1 for r in nn_rows if _is_nf(r.get("P_err")) or _is_nf(r.get("T_err")))
            )
            perr = [float(r["P_err"]) for r in nn_rows if r["P_err"] not in ("", "nan")]
            terr = [float(r["T_err"]) for r in nn_rows if r["T_err"] not in ("", "nan")]
            row["per_point_median_P_err"] = float(np.median(perr)) if perr else NOT_FOUND
            row["per_point_median_T_err"] = float(np.median(terr)) if terr else NOT_FOUND
        else:
            for k in ("per_point_converged_nn", "per_point_median_P_err",
                      "per_point_median_T_err", "per_point_n_nonfinite"):
                row[k] = NOT_FOUND
    else:
        for k in ("per_point_n", "per_point_converged_nn", "per_point_median_P_err",
                  "per_point_median_T_err", "per_point_n_nonfinite"):
            row[k] = NOT_FOUND
    return row


def _mcnemar(b, c):
    """Exact two-sided McNemar p-value (binomial, n = b + c)."""
    n = b + c
    if n == 0:
        return 1.0
    from math import comb
    k = min(b, c)
    tail = sum(comb(n, j) for j in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def _wilcoxon(x, y):
    """Wilcoxon signed-rank on paired arrays; returns (stat, p) or (NOT_FOUND, ...)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size == 0:
        return NOT_FOUND, NOT_FOUND
    if np.allclose(x, y):
        return 0.0, 1.0
    try:
        from scipy.stats import wilcoxon
        res = wilcoxon(x, y)
        return float(res.statistic), float(res.pvalue)
    except Exception:  # noqa: BLE001
        return NOT_FOUND, NOT_FOUND


def _paired_rows(root, lam_a, seed_a, lam_b, seed_b):
    """Rows of two cells paired by the test point ``i`` for the PINN network."""
    a = load_csv(os.path.join(root, cell_tag(lam_a, seed_a), "per_point.csv"))
    b = load_csv(os.path.join(root, cell_tag(lam_b, seed_b), "per_point.csv"))
    if a is None or b is None:
        return None
    a_p = {r["i"]: r for r in a if r.get("solver") == "pinn_nn"}
    b_p = {r["i"]: r for r in b if r.get("solver") == "pinn_nn"}
    common = sorted(set(a_p) & set(b_p), key=int)
    return a_p, b_p, common


def lambda_vs_zero_tests(root, lam_list, seed_list):
    """Primary paired tests: lambda=1e-3 cell vs lambda=0 cell of the same seed.

    McNemar on converged_final (PINN-NN), Wilcoxon signed-rank on |P_err|.
    Pairing key: the test point index ``i`` present in both per_point CSVs.
    """
    non_zero = [lam for lam in lam_list if lam != "0"]
    out = []
    for seed in seed_list:
        for lam in non_zero:
            res = _paired_rows(root, lam, seed, "0", seed)
            tag = f"lam{lam}-seed{seed} vs lam0-seed{seed}"
            if res is None:
                out.append({"tag": tag, "status": "NOT_FOUND"})
                continue
            a_p, b_p, common = res
            if not common:
                out.append({"tag": tag, "status": "NO_COMMON_ROWS"})
                continue
            b = c = 0
            for i in common:
                ac = a_p[i]["converged_final"] == "True"
                bc = b_p[i]["converged_final"] == "True"
                if ac and not bc:
                    b += 1
                elif bc and not ac:
                    c += 1
            mcn_p = _mcnemar(b, c)
            x = [float(a_p[i]["P_err"]) for i in common]
            y = [float(b_p[i]["P_err"]) for i in common]
            w_stat, w_p = _wilcoxon(x, y)
            out.append({
                "tag": tag, "n_common": len(common),
                "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": mcn_p,
                "wilcoxon_stat": w_stat, "wilcoxon_p": w_p,
            })
    return out


def within_cell_tests(root, lam_list, seed_list):
    """Secondary tests (kept for continuity): PINN vs baseline within one cell."""
    out = []
    for lam in lam_list:
        for seed in seed_list:
            tag = cell_tag(lam, seed)
            pp = load_csv(os.path.join(root, tag, "per_point.csv"))
            if pp is None:
                out.append({"tag": tag, "status": "NOT_FOUND"})
                continue
            pinn = {r["i"]: r for r in pp if r.get("solver") == "pinn_nn"}
            base = {r["i"]: r for r in pp if r.get("solver") == "baseline_nn"}
            common = sorted(set(pinn) & set(base), key=int)
            if not common:
                out.append({"tag": tag, "status": "NO_COMMON_ROWS"})
                continue
            b = c = 0
            for i in common:
                pc = pinn[i]["converged_final"] == "True"
                bc = base[i]["converged_final"] == "True"
                if pc and not bc:
                    b += 1
                elif bc and not pc:
                    c += 1
            mcn_p = _mcnemar(b, c)
            x = [float(pinn[i]["P_err"]) for i in common]
            y = [float(base[i]["P_err"]) for i in common]
            w_stat, w_p = _wilcoxon(x, y)
            out.append({
                "tag": tag, "n_common": len(common),
                "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": mcn_p,
                "wilcoxon_stat": w_stat, "wilcoxon_p": w_p,
            })
    return out


def convergence_denominators(rows):
    """Derive the denominators from the benchmark test set actually used.

    For the flash-consistent test set (T11c): n=2048, two_phase_fraction=0.5
    -> 1024 two-phase, 512 liquid + 512 vapour.  The old legacy-test split
    (2048 full, 1978 two-phase) is reported separately and NOT applied.
    """
    n_vals = {r["test_n"] for r in rows if isinstance(r.get("test_n"), int)}
    tf_vals = {round(float(r["two_phase_fraction"]), 6) for r in rows
               if isinstance(r.get("two_phase_fraction"), float)}
    if len(n_vals) == 1 and len(tf_vals) == 1:
        n = int(next(iter(n_vals)))
        tf = float(next(iter(tf_vals)))
        two_p = int(round(n * tf))
        return {
            "full_test": n,
            "two_phase": two_p,
            "single_phase": n - two_p,
            "two_phase_fraction": tf,
            "source": "benchmark_results.json test_set (actual run)",
            "old_legacy": {
                "full_test": OLD_TEST_FULL,
                "two_phase": OLD_TEST_2P,
                "non_two_phase": OLD_TEST_NON_2P,
                "applied": False,
                "note": "OLD legacy test set; NOT the flash-consistent test set used here",
            },
        }
    return {
        "full_test": NOT_FOUND,
        "two_phase": NOT_FOUND,
        "source": "benchmark_results.json missing or inconsistent across cells",
        "old_legacy": {"full_test": OLD_TEST_FULL, "two_phase": OLD_TEST_2P,
                       "non_two_phase": OLD_TEST_NON_2P, "applied": False},
    }


def fmt(v, nd=4):
    if v == NOT_FOUND or v is None:
        return NOT_FOUND
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int,)):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return NOT_FOUND
        return f"{v:.{nd}g}"
    return str(v)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join(PROJECT_ROOT, "runs_v2"))
    p.add_argument("--runs-root", default=None,
                   help="alias for --root (T12d run_matrix uses this name)")
    p.add_argument("--out", default=os.path.join(PROJECT_ROOT, "work", "out", "matrix_agg"))
    args = p.parse_args(argv)
    if args.runs_root:
        args.root = args.runs_root

    lam_list, seed_list = read_cfg()
    rows = [cell_row(args.root, lam, seed) for lam in lam_list for seed in seed_list]

    os.makedirs(args.out, exist_ok=True)
    cols = list(rows[0].keys())
    csv_path = os.path.join(args.out, "matrix_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (r[k] if r[k] != NOT_FOUND else NOT_FOUND) for k in cols})

    lam_tests = lambda_vs_zero_tests(args.root, lam_list, seed_list)
    cell_tests = within_cell_tests(args.root, lam_list, seed_list)

    def agg_metric(key):
        block = {}
        for lam in lam_list:
            vals = [
                r[key] for r in rows
                if r["lambda"] == lam and isinstance(r[key], (int, float))
                and not isinstance(r[key], bool)
            ]
            if vals:
                block[lam] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            else:
                block[lam] = None
        return block

    agg = {k: agg_metric(k) for k in
           ("val_physics_last", "val_mse_last", "overall_domain_acc", "train_time_s")}

    conv_den = convergence_denominators(rows)

    md = []
    md.append("# Matrix aggregation (T11c)\n")
    md.append(f"Root: `{os.path.relpath(args.root, PROJECT_ROOT)}`  ")
    md.append(f"Cells expected: {len(lam_list)} lambdas x {len(seed_list)} seeds = {len(rows)}\n")
    md.append("Fields with no artefact are reported as `NOT_FOUND` (never invented).\n")

    md.append("## Per-cell summary\n")
    header = ["tag", "done", "best_epoch", "val_physics_last", "boundary_P_mae_bar",
              "boundary_T_mae_K", "iterations_nn_mean", "per_point_converged_nn",
              "per_point_median_P_err", "train_time_s"]
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        md.append("| " + " | ".join(fmt(r[h]) for h in header) + " |")

    md.append("\n## Per-lambda mean +- sd (across seeds)\n")
    md.append("| lambda | val_physics_last | val_mse_last | overall_domain_acc | train_time_s |")
    md.append("|---|---|---|---|---|")
    for lam in lam_list:
        cells = []
        for k in ("val_physics_last", "val_mse_last", "overall_domain_acc", "train_time_s"):
            v = agg[k][lam]
            cells.append(NOT_FOUND if v is None else f"{v[0]:.4g} +- {v[1]:.2g}")
        md.append(f"| {lam} | " + " | ".join(cells) + " |")

    md.append("\n## Paired tests — lambda=1e-3 vs lambda=0, same seed (PRIMARY)\n")
    md.append("McNemar on `converged_final` and Wilcoxon signed-rank on `P_err`, "
              "paired by test point `i` (PINN-NN).\n")
    md.append("| comparison | n_common | McNemar b | McNemar c | McNemar p | Wilcoxon stat | Wilcoxon p |")
    md.append("|---|---|---|---|---|---|---|")
    for t in lam_tests:
        if t.get("status"):
            md.append(f"| {t['tag']} | {t['status']} | - | - | - | - | - |")
        else:
            md.append(
                f"| {t['tag']} | {t['n_common']} | {t['mcnemar_b']} | {t['mcnemar_c']} | "
                f"{fmt(t['mcnemar_p'])} | {fmt(t['wilcoxon_stat'])} | {fmt(t['wilcoxon_p'])} |"
            )

    md.append("\n## Paired tests — PINN vs baseline within one cell (SECONDARY)\n")
    md.append("| tag | n_common | McNemar b | McNemar c | McNemar p | Wilcoxon stat | Wilcoxon p |")
    md.append("|---|---|---|---|---|---|---|")
    for t in cell_tests:
        if t.get("status"):
            md.append(f"| {t['tag']} | {t['status']} | - | - | - | - | - |")
        else:
            md.append(
                f"| {t['tag']} | {t['n_common']} | {t['mcnemar_b']} | {t['mcnemar_c']} | "
                f"{fmt(t['mcnemar_p'])} | {fmt(t['wilcoxon_stat'])} | {fmt(t['wilcoxon_p'])} |"
            )

    md.append("\n## Convergence denominators\n")
    if conv_den["full_test"] != NOT_FOUND:
        md.append(f"- full test: {conv_den['full_test']}  (source: {conv_den['source']})")
        md.append(f"- two-phase: {conv_den['two_phase']}")
        md.append(f"- single-phase (liquid + vapour): {conv_den['single_phase']}")
    else:
        md.append(f"- {NOT_FOUND} (source: {conv_den['source']})")
    ol = conv_den["old_legacy"]
    md.append(f"- OLD legacy test (NOT applied): full {ol['full_test']}, "
              f"two-phase {ol['two_phase']} = {ol['full_test']} - {ol['non_two_phase']}; "
              f"applied = {ol['applied']}")

    md.append("\n## SN block (optional)\n")
    sn_pp = load_csv(os.path.join(args.root, "sn", "per_point_sn.csv"))
    if sn_pp is None:
        md.append("- `sn/per_point_sn.csv`: NOT_FOUND")
    else:
        n_sn = len([r for r in sn_pp if r.get("solver") == "sn"])
        conv = sum(1 for r in sn_pp if r.get("solver") == "sn" and r.get("converged_final") == "True")
        md.append(f"- `sn/per_point_sn.csv`: {n_sn} SN rows, converged_final=True: {conv}")

    md_path = os.path.join(args.out, "matrix_summary.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    print(f"[aggregate] cells: {len(rows)}; wrote {csv_path} and {md_path}")
    for r in rows:
        print(f"[aggregate] {r['tag']}: done={r['done']} best_epoch={fmt(r['best_epoch'])} "
              f"val_physics={fmt(r['val_physics_last'])} "
              f"pp_n={fmt(r.get('per_point_n', NOT_FOUND))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
