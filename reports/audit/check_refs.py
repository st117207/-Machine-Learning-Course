#!/usr/bin/env python3
"""Static audit of the thesis LaTeX sources: \\ref/\\label, \\input, \\includegraphics.

No compilation, no numeric recomputation. Reads only files under thesis/.
Reports duplicate labels, undefined references, missing \\input / graphics files.
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THESIS = os.path.join(ROOT, "thesis")

label_re = re.compile(r"\\label\{([^}]+)\}")
ref_re = re.compile(r"\\(?:ref|eqref|autoref|pageref)\{([^}]+)\}")
input_re = re.compile(r"\\(?:input|include)\{([^}]+)\}")
graphics_re = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
cite_re = re.compile(r"\\cite\{([^}]+)\}")
bib_re = re.compile(r"\\bibitem\{([^}]+)\}")


def tex_files() -> list[str]:
    """Collect thesis .tex files plus any \\input targets resolved from main.tex."""
    out = []
    for dirpath, _dirs, files in os.walk(THESIS):
        for f in files:
            if f.endswith(".tex"):
                out.append(os.path.join(dirpath, f))
    # Resolve \input targets recursively (relative to THESIS = main.tex dir).
    seen = set(out)
    queue = list(out)
    input_re = re.compile(r"\\(?:input|include)\{([^}]+)\}")
    while queue:
        path = queue.pop()
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            continue
        for m in input_re.finditer(text):
            target = m.group(1)
            cand = os.path.normpath(os.path.join(THESIS, target))
            if not os.path.exists(cand) and os.path.exists(cand + ".tex"):
                cand += ".tex"
            if os.path.exists(cand) and cand not in seen:
                seen.add(cand)
                queue.append(cand)
                out.append(cand)
    return sorted(out)


def main() -> int:
    files = tex_files()
    labels: dict[str, list[tuple[str, int]]] = {}
    refs: list[tuple[str, str, int]] = []
    inputs: list[tuple[str, str, int]] = []
    graphics: list[tuple[str, str, int]] = []
    bibitems: set[str] = set()
    cites: list[tuple[str, str, int]] = []

    for path in files:
        rel = os.path.relpath(path, ROOT)
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        for i, line in enumerate(text.splitlines(), 1):
            for m in label_re.finditer(line):
                labels.setdefault(m.group(1), []).append((rel, i))
            for m in ref_re.finditer(line):
                refs.append((m.group(1), rel, i))
            for m in input_re.finditer(line):
                inputs.append((m.group(1), rel, i))
            for m in graphics_re.finditer(line):
                graphics.append((m.group(1), rel, i))
            for m in bib_re.finditer(line):
                bibitems.add(m.group(1))
            for m in cite_re.finditer(line):
                for key in m.group(1).split(","):
                    cites.append((key.strip(), rel, i))

    problems = 0

    print("=" * 70)
    print("DUPLICATE LABELS")
    dup = {k: v for k, v in labels.items() if len(v) > 1}
    if dup:
        for k, v in dup.items():
            print(f"  [DUP] {k}: {v}")
            problems += 1
    else:
        print("  none")

    print("=" * 70)
    print("UNDEFINED REFERENCES")
    undef = [(r, f, i) for (r, f, i) in refs if r not in labels]
    if undef:
        for r, f, i in undef:
            print(f"  [MISSING] \\ref{{{r}}} at {f}:{i}")
            problems += 1
    else:
        print("  none")

    print("=" * 70)
    print("MISSING \\input FILES")
    missing_inputs = 0
    for target, f, i in inputs:
        cand = os.path.normpath(os.path.join(THESIS, target))
        if not os.path.exists(cand) and not os.path.exists(cand + ".tex"):
            print(f"  [MISSING] \\input{{{target}}} at {f}:{i}")
            missing_inputs += 1
    if missing_inputs == 0:
        print("  none")
    problems += missing_inputs

    print("=" * 70)
    print("MISSING \\includegraphics FILES")
    gpath = os.path.join(THESIS, "images")
    missing_gfx = 0
    for target, f, i in graphics:
        base = os.path.basename(target)
        cand1 = os.path.normpath(os.path.join(THESIS, target))
        cand2 = os.path.join(gpath, base)
        if not (os.path.exists(cand1) or os.path.exists(cand2)):
            print(f"  [MISSING] \\includegraphics{{{target}}} at {f}:{i}")
            missing_gfx += 1
    if missing_gfx == 0:
        print("  none")
    problems += missing_gfx

    print("=" * 70)
    print("UNDEFINED CITATIONS")
    undef_cite = [(c, f, i) for (c, f, i) in cites if c not in bibitems]
    if undef_cite:
        for c, f, i in undef_cite:
            print(f"  [MISSING] \\cite{{{c}}} at {f}:{i}")
            problems += 1
    else:
        print("  none")

    print("=" * 70)
    print(f"SUMMARY: labels={len(labels)} refs={len(refs)} inputs={len(inputs)} "
          f"graphics={len(graphics)} cites={len(cites)} problems={problems}")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
