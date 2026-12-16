"""Stage-1A, Task 2 (supplement): is the CPU-time fuse `_check_deadline` alive?

Report 01 (TN-13) claimed the fuse is dead code (defined, never called).
`reports/fix_consistency_final.md` claimed a `process_time` 300 s fuse is
active.  This probe settles the question by call-graph search, not by
assumption.

Output: reports/audit/stage1a/deadline_check.json
"""
from __future__ import annotations

import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tpd_common import ROOT, write_json  # noqa: E402

OUT = os.path.join(ROOT, "reports", "audit", "stage1a")


def main():
    path = os.path.join(ROOT, "src", "eos_pr.py")
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = None
            if isinstance(fn, ast.Attribute):
                name = fn.attr
            elif isinstance(fn, ast.Name):
                name = fn.id
            if name == "_check_deadline":
                calls.append({"line": node.lineno, "name": name})
    # every place a `deadline` argument is *passed further* (not received)
    passes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "deadline":
                    passes.append(node.lineno)
    defs = [n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and "deadline" in n.name]
    # functions that accept `deadline` but never reference it in their body
    accept_no_use = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        args = [a.arg for a in fn.args.args]
        if "deadline" in args:
            used = any(isinstance(x, ast.Name) and x.id == "deadline" and isinstance(x.ctx, ast.Load)
                       for x in ast.walk(fn))
            passed = any(isinstance(x, ast.keyword) and x.arg == "deadline"
                         for x in ast.walk(fn))
            if not used and not passed:
                accept_no_use.append({"func": fn.name, "line": fn.lineno})
    out = {
        "def_lines": defs,
        "call_sites_of_check_deadline": calls,
        "keyword_passes_of_deadline": sorted(set(passes)),
        "functions_accepting_deadline_but_not_using": accept_no_use,
        "grep_count": sum("_check_deadline" in ln for ln in src.splitlines()),
        "verdict": "DEAD (defined only, never called)" if not calls else "ALIVE",
    }
    write_json(os.path.join(OUT, "deadline_check.json"), out)
    import json
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
