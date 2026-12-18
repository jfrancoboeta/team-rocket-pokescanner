"""
PokéScanner — Latency report from `py main.py --log-latency` CSVs

Summarises per-stage and end-to-end timings (median, 95th percentile, share under the
budget) and writes a markdown table for docs/RESULTS.md.

  end-to-end   = frame grabbed → overlay has painted the update (frames that changed the overlay)
  pipeline     = frame grabbed → result ready to push (every processed frame)

Usage:
  py scripts/eval/latency_report.py output/latency_20261218_093000.csv
  py scripts/eval/latency_report.py before.csv --compare after.csv --budget 100
  py scripts/eval/latency_report.py output/latency_*.csv --out results/latency.md
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from pokescanner.app.latency import STAGES  # noqa: E402

COLUMNS = ([("end_to_end_ms", "End-to-end (grab → overlay painted)"),
            ("pipeline_ms", "Pipeline (grab → ready to push)"),
            ("push_to_render_ms", "Push → painted")]
           + [(f"{s}_ms", s.replace("_", " ").capitalize()) for s in STAGES])


def percentile(values, q: float):
    """Linear-interpolated percentile (q in 0–100); None for an empty list."""
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def load(paths):
    rows = []
    for pattern in paths:
        for p in sorted(glob.glob(str(pattern))) or [pattern]:
            with open(p, newline="", encoding="utf-8") as f:
                rows.extend(csv.DictReader(f))
    return rows


def summarize(rows, budget: float):
    out = {}
    for col, _ in COLUMNS:
        vals = [float(r[col]) for r in rows if r.get(col)]
        if not vals:
            continue
        out[col] = {
            "n": len(vals),
            "median": percentile(vals, 50),
            "p95": percentile(vals, 95),
            "under_budget": sum(v <= budget for v in vals) / len(vals),
        }
    return out


def table(summary, budget, title):
    lines = [f"### {title}", "",
             f"| Measure | Frames | Median (ms) | p95 (ms) | ≤ {budget:g} ms |",
             "|---|---:|---:|---:|---:|"]
    for col, label in COLUMNS:
        s = summary.get(col)
        if s:
            lines.append(f"| {label} | {s['n']} | {s['median']:.1f} | {s['p95']:.1f} | {s['under_budget'] * 100:.0f}% |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Latency report from --log-latency CSVs")
    ap.add_argument("csv", nargs="+", help="CSV file(s) or glob(s)")
    ap.add_argument("--compare", nargs="+", help="Second set of CSVs (e.g. after a change)")
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--out", type=Path, help="Write the markdown here as well")
    args = ap.parse_args()

    parts = []
    rows = load(args.csv)
    parts.append(table(summarize(rows, args.budget), args.budget, f"{'Before' if args.compare else 'Latency'} ({len(rows)} frames)"))
    if args.compare:
        rows2 = load(args.compare)
        parts.append(table(summarize(rows2, args.budget), args.budget, f"After ({len(rows2)} frames)"))
    paths = {}
    for r in rows:
        paths[r.get("path", "")] = paths.get(r.get("path", ""), 0) + 1
    parts.append("Recognition path counts: " + ", ".join(f"{k or 'n/a'} {v}" for k, v in sorted(paths.items())))
    md = "\n\n".join(parts) + "\n"
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
