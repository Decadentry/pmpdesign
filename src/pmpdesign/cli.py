"""Command-line interface: ``pmpdesign {protocols,evaluate,rank,demo}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import __version__
from .evaluate import evaluate
from .exam import Exam
from .teeth import REFERENCE_PROTOCOLS, Protocol, parse_teeth

DISCLAIMER = "Research and education use only; not a medical device."


def _load(args: argparse.Namespace) -> Exam:
    if args.nhanes:
        from . import nhanes

        try:
            exam = nhanes.load(Path(args.nhanes), args.cycles, args.min_age)
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(f"error: {e} (download with scripts/download_nhanes.py)") from None
        if exam.n == 0:
            raise SystemExit("error: no participants left after the age filter")
        return exam
    if args.csv:
        path = Path(args.csv)
        if not path.exists():
            raise SystemExit(f"error: file not found: {path}")
        try:
            return Exam.from_long(pd.read_csv(path))
        except (ValueError, KeyError, pd.errors.EmptyDataError) as e:
            raise SystemExit(f"error: {e}") from None
    from .synthetic import make_exams

    return make_exams(args.n, seed=args.seed)


def _protocol(spec: str) -> Protocol:
    if spec.lower() in REFERENCE_PROTOCOLS:
        return REFERENCE_PROTOCOLS[spec.lower()]
    try:
        teeth = parse_teeth(spec)
        return Protocol(f"custom {','.join(map(str, teeth))}", teeth)
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None


def _data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group()
    g.add_argument("--nhanes", metavar="DIR", help="folder with NHANES OHXPER_*.xpt and DEMO_*.xpt files")
    g.add_argument("--csv", help="long CSV with columns id,tooth,site,pd,cal (FDI teeth, NHANES site letters)")
    p.add_argument("--cycles", default="FGH", help="NHANES cycle letters (default FGH = 2009-2014)")
    p.add_argument("--min-age", type=int, default=35, help="minimum age for NHANES (default 35)")
    p.add_argument("--n", type=int, default=500, help="synthetic sample size when no data is given")
    p.add_argument("--seed", type=int, default=0, help="seed for synthetic data and model-based rankings")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pmpdesign", description=f"Partial-mouth periodontal protocol designer. "
                                 f"{DISCLAIMER}")
    ap.add_argument("--version", action="version", version=f"pmpdesign {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("protocols", help="list the built-in reference protocols")

    pe = sub.add_parser("evaluate", help="compare protocols with the full-mouth CDC/AAP reference")
    pe.add_argument("protocols", nargs="+", help="cpi | ramfjord | lin2026 | full | FDI list like 16,26,36,46")
    pe.add_argument("--no-se", action="store_true", help="skip jackknife standard errors")
    pe.add_argument("--json", metavar="FILE", help="also write full results (estimates and SEs) to FILE")
    _data_args(pe)

    pr = sub.add_parser("rank", help="rank teeth on the given data and print the top-k protocol")
    pr.add_argument("--method", default="severity", choices=["severity", "xgb", "lgb", "greedy"])
    pr.add_argument("--k", type=int, default=10)
    _data_args(pr)

    pd_ = sub.add_parser("demo", help="offline demo on synthetic exams")
    pd_.add_argument("--n", type=int, default=400)
    pd_.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    if args.cmd == "protocols":
        for key, p in REFERENCE_PROTOCOLS.items():
            sub_txt = f"  substitutes {p.substitutes}" if p.substitutes else ""
            print(f"{key:11s} {p.name}: {list(p.teeth)}{sub_txt}")
        return 0
    if args.cmd == "demo":
        from .rank import rank_teeth, top_k
        from .synthetic import make_exams

        ex = make_exams(args.n, seed=args.seed)
        order = rank_teeth(ex, "severity")
        rows = [evaluate(ex, p, design_se=False) for p in
                (REFERENCE_PROTOCOLS["cpi"], REFERENCE_PROTOCOLS["ramfjord"], top_k(order, 10, "severity top-10"))]
        _print_table(rows)
        print(DISCLAIMER)
        return 0

    exam = _load(args)
    if args.cmd == "evaluate":
        rows = [evaluate(exam, _protocol(s), design_se=not args.no_se) for s in args.protocols]
        _print_table(rows)
        if args.json:
            Path(args.json).write_text(json.dumps(_clean(rows), indent=1, allow_nan=False))
        print(DISCLAIMER)
        return 0
    if args.cmd == "rank":
        from .rank import rank_teeth

        if not 1 <= args.k <= 28:
            raise SystemExit("error: --k must be between 1 and 28")
        try:
            order = rank_teeth(exam, args.method, seed=args.seed)
        except ImportError as e:
            raise SystemExit(f"error: {e}. Install the ML extra: pip install 'pmpdesign[ml]'") from None
        except ValueError as e:
            raise SystemExit(f"error: {e}") from None
        print(f"{args.method} ranking (n={exam.n}): {order}")
        print(f"top-{args.k}: {','.join(map(str, order[:args.k]))}")
        print(DISCLAIMER)
        return 0
    return 1  # pragma: no cover


def _clean(obj):
    """Replace NaN/inf by None so --json output is strict JSON."""
    import math

    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _print_table(rows: list[dict]) -> None:
    hdr = (f"{'protocol':34s} {'k':>3s} {'QWK':>6s} {'(SE)':>7s} {'sens':>6s} {'sensSev':>7s} "
           f"{'prevFM':>7s} {'prevPM':>7s} {'IF%':>7s} {'(SE)':>7s}")
    print(hdr)
    for r in rows:
        e = r["estimates"]
        se = r.get("jackknife_se", {})
        qse = f"({se['qwk']:.3f})" if "qwk" in se else ""
        ise = f"({se['inflation_factor_total']:.1f})" if "inflation_factor_total" in se else ""
        print(f"{r['protocol'][:34]:34s} {r['k']:3d} {e['qwk']:6.3f} {qse:>7s} {e['sensitivity_total']:6.3f} "
              f"{e['sensitivity_severe']:7.3f} {e['prev_full_total']:7.3f} {e['prev_partial_total']:7.3f} "
              f"{e['inflation_factor_total']:7.1f} {ise:>7s}")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
