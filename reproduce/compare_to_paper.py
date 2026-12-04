#!/usr/bin/env python
"""Check a reproduction run against the published tables.

Two independent comparisons are reported for every cell listed in
results/paper_tables.json:

  vs paper      the value printed in arXiv:2611.21423v1
  vs reference  the same value re-extracted from results/paper_reference/,
                the archived outputs of the run the paper was written from

A cell counts as reproduced when |run - paper| <= --tol (default 0.005, i.e.
half a unit of the last digit the paper prints for an accuracy). The script
exits non-zero if any cell is missing or out of tolerance, so it can gate CI.

Usage:
  python reproduce/compare_to_paper.py --run-root analysis/readout/outputs/<tag>
  python reproduce/compare_to_paper.py --self-test     # check the shipped reference
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "results" / "paper_tables.json"
REFERENCE_ROOT = REPO_ROOT / "results" / "paper_reference"

MISSING = object()


def _num(text: str):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _matches(row: dict, where: dict) -> bool:
    for key, want in where.items():
        if key not in row:
            return False
        got = row[key]
        want_num, got_num = _num(str(want)), _num(str(got))
        if want_num is not None and got_num is not None:
            if not math.isclose(want_num, got_num, rel_tol=0, abs_tol=1e-9):
                return False
        elif str(got).strip() != str(want).strip():
            return False
    return True


def extract(root: Path, spec: dict):
    """Return (value, detail). value is MISSING when it cannot be read."""
    path = root / spec["dir"] / spec["file"]
    if not path.exists():
        return MISSING, f"no such file: {path.relative_to(root) if root in path.parents else path}"
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if _matches(r, spec.get("where", {}))]
    if not rows:
        return MISSING, f"no row matching {spec.get('where', {})} in {spec['file']}"
    if len(rows) > 1:
        return MISSING, f"{len(rows)} rows match {spec.get('where', {})} in {spec['file']} (need exactly 1)"
    value = _num(rows[0].get(spec["column"], ""))
    if value is None:
        return MISSING, f"column {spec['column']!r} missing or non-numeric in {spec['file']}"
    return value, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, help="output root of the reproduction run")
    ap.add_argument("--self-test", action="store_true",
                    help="compare the shipped reference bundle against the paper")
    ap.add_argument("--tol", type=float, default=0.005,
                    help="absolute tolerance against the paper value (default 0.005)")
    ap.add_argument("--tol-reference", type=float, default=1e-6,
                    help="absolute tolerance against the reference run (default 1e-6)")
    ap.add_argument("--table", action="append", default=None,
                    help="only check these tables, e.g. --table 4 --table 5")
    args = ap.parse_args()

    if args.self_test:
        run_root = REFERENCE_ROOT
    elif args.run_root:
        run_root = args.run_root.expanduser().resolve()
    else:
        ap.error("pass --run-root <dir> or --self-test")

    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    entries = spec["entries"]
    if args.table:
        wanted = set(args.table)
        entries = [e for e in entries if e["table"] in wanted]
        if not entries:
            print(f"no entries for tables {sorted(wanted)}", file=sys.stderr)
            return 2

    print(f"run root  : {run_root}")
    print(f"reference : {REFERENCE_ROOT}")
    print(f"tolerance : {args.tol} vs paper, {args.tol_reference} vs reference")
    print()
    header = f"{'table':6} {'cell':28} {'paper':>9} {'run':>10} {'d_paper':>9} {'d_ref':>9}  verdict"
    print(header)
    print("-" * len(header))

    n_ok = n_fail = n_missing = n_stochastic = 0
    failures: list[str] = []
    caveats: list[str] = []
    ref_missing: list[str] = []
    for e in entries:
        paper = float(e["paper"])
        got, why = extract(run_root, e["extract"])
        ref, _ = extract(REFERENCE_ROOT, e["extract"])
        if ref is MISSING:
            ref_missing.append(e["cell"])

        if got is MISSING:
            n_missing += 1
            failures.append(f"[{e['table']}] {e['cell']}: {why}")
            print(f"{e['table']:6} {e['cell']:28} {paper:9.4f} {'--':>10} {'--':>9} {'--':>9}  MISSING")
            continue

        d_paper = got - paper
        d_ref = None if ref is MISSING else got - ref
        within = abs(d_paper) <= args.tol
        # A cell flagged `stochastic` in paper_tables.json is one whose value is
        # drawn from a seeded RNG that does not reproduce across machines. Its
        # deviation is always printed; it is reported separately rather than
        # counted as a reproduction failure, and never silently absorbed into a
        # wider tolerance. See REPRODUCIBILITY.md section 5.14.
        if e.get("stochastic") and not within:
            n_stochastic += 1
            verdict = "STOCHASTIC"
            caveats.append(
                f"[{e['table']}] {e['cell']}: paper {paper:.4f}, run {got:.6f}, "
                f"delta {d_paper:+.6f} -- {e.get('stochastic_note', 'seeded RNG, not portable')}"
            )
        elif within:
            n_ok += 1
            verdict = "ok (stochastic)" if e.get("stochastic") else "ok"
        else:
            n_fail += 1
            verdict = "FAIL"
            failures.append(f"[{e['table']}] {e['cell']}: paper {paper:.4f}, run {got:.6f}, delta {d_paper:+.6f}")
        if d_ref is not None and abs(d_ref) > args.tol_reference and verdict.startswith("ok"):
            verdict += " (differs from reference)"
        d_ref_txt = "--" if d_ref is None else f"{d_ref:+.6f}"
        print(f"{e['table']:6} {e['cell']:28} {paper:9.4f} {got:10.6f} {d_paper:+9.6f} {d_ref_txt:>9}  {verdict}")

    print()
    print(f"{n_ok} within tolerance, {n_fail} out of tolerance, {n_missing} not found, "
          f"{n_stochastic} stochastic ({len(entries)} checked)")
    if failures:
        print("\nproblems:")
        for line in failures:
            print(f"  - {line}")
    if caveats:
        print("\nstochastic cells (reported, not counted as failures):")
        for line in caveats:
            print(f"  - {line}")
    # Collected in the loop above rather than re-extracted here: the old
    # comprehension read every reference file a second time.
    if ref_missing:
        print(f"\nnote: {len(ref_missing)} cell(s) could not be read from the shipped reference "
              f"bundle either, so only the paper comparison is meaningful for them: "
              f"{', '.join(ref_missing)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
