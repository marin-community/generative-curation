# Uncheatable-Eval-by-size figures for the #2351 rerun, rendered with the paper script's own `main` (paper code
# untouched). Points come from each run's training completion record (macro bpb of the final checkpoint, tokens
# trained) instead of W&B, whose summaries for resumed runs can stop short of the final step. Writes the record set
# to its own cache so the paper's shared W&B cache is not overwritten.
#   uv run --no-sync python .cache/gc_rerun/plot_fig11_rerun.py --arms ARM... --suffix S [--relabel M=L ...]
#        [--recolor M=C ...] [--refresh]
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import fsspec

import experiments.scaling_law_sweeps.plot_olmixexact_uncheatable_by_size as unch
from experiments.scaling_law_sweeps.launch_10k_natural import enumerate_10k_natural_plans
from experiments.scaling_law_sweeps.plot_olmixexact_bpb_by_size import METHOD_DISPLAY

DIMS = (512, 1536, 2432)
WORKERS = 4
CACHE = unch.OUT_DIR / "uncheatable_gcs_records_rerun.json"


def _record(stem: str) -> dict | None:
    fs = fsspec.filesystem("gcs")
    try:
        with fs.open(f"{unch.TOKENS_PREFIX}/{stem}.json") as fh:
            doc = json.load(fh)
    except FileNotFoundError:
        return None
    value = (doc.get("eval") or {}).get(unch.MACRO_KEY)
    tokens = (doc.get("tokens") or {}).get("tokens_trained")
    if value is None or not tokens:
        logging.warning("no uncheatable bpb or tokens for %s", stem)
        return None
    m = unch.NAME_RE.match(stem)
    return {"stem": stem, "method": m.group("method"), "dim": int(m.group("dim")), "macro_bpb": float(value),
            "tokens": float(tokens)}


def records(methods: list[str], refresh: bool) -> list[dict]:
    cached = json.loads(CACHE.read_text()) if CACHE.exists() and not refresh else []
    have = {r["method"] for r in cached}
    missing = [m for m in methods if m not in have]
    if missing:
        stems = [p.run_name_core for p in enumerate_10k_natural_plans(tuple(missing))
                 if int(re.search(r"-d(\d+)-", p.run_name_core).group(1)) in DIMS]
        with ThreadPoolExecutor(WORKERS) as ex:
            new = [r for r in ex.map(_record, stems) if r is not None]
        cached = [r for r in cached if r["method"] not in missing] + new
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cached, indent=0))
    for m in methods:
        n = {d: sum(1 for r in cached if r["method"] == m and r["dim"] == d) for d in DIMS}
        print(f"{m:<55} {n}")
    return cached


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="METHOD_DISPLAY keys, in legend order.")
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--relabel", nargs="+", default=[])
    ap.add_argument("--recolor", nargs="+", default=[])
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    recs = records(args.arms, args.refresh)
    for kv in args.recolor:
        m, c = kv.split("=", 1)
        METHOD_DISPLAY[m] = (METHOD_DISPLAY[m][0], c)
    unch.CACHE = CACHE.with_name(f"uncheatable_gcs_records_rerun{args.suffix}.json")
    unch.CACHE.write_text(json.dumps([r for r in recs if r["method"] in set(args.arms)], indent=0))
    sys.argv = ["plot", "--methods", *args.arms, "--dims", *map(str, DIMS), "--legend-size", "22",
                "--fig-height", "5.6", "--suffix", args.suffix, *(["--relabel", *args.relabel] if args.relabel else [])]
    unch.main()


if __name__ == "__main__":
    main()
