#!/usr/bin/env python3
"""Print table labels in compile order (following \\input) and figure labels."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
THESIS = os.path.join(ROOT, "thesis")

tok = re.compile(r"\\(input|include)\{([^}]+)\}|\\(label)\{((?:tab|fig):[^}]+)\}")


def resolve(target: str) -> str:
    cand = os.path.normpath(os.path.join(THESIS, target))
    if not os.path.exists(cand) and os.path.exists(cand + ".tex"):
        cand += ".tex"
    return cand


def walk(path: str, out: list, guard: set) -> None:
    if path in guard:
        return
    guard.add(path)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    for m in tok.finditer(text):
        if m.group(3):  # label
            out.append((m.group(4), os.path.relpath(path, ROOT)))
        elif m.group(1):
            tgt = resolve(m.group(2))
            if os.path.exists(tgt):
                walk(tgt, out, guard)


def main() -> None:
    out: list = []
    walk(os.path.join(THESIS, "main.tex"), out, set())
    tabs = [o for o in out if o[0].startswith("tab:")]
    figs = [o for o in out if o[0].startswith("fig:")]
    print("=== TABLES (compile order) ===")
    for i, (lbl, f) in enumerate(tabs, 1):
        print(f"{i:2d}  {lbl:30s} {f}")
    print("=== FIGURES (compile order) ===")
    for i, (lbl, f) in enumerate(figs, 1):
        print(f"{i:2d}  {lbl:30s} {f}")
    print(f"TOTAL tables={len(tabs)} figures={len(figs)}")


if __name__ == "__main__":
    main()
