# Paper natural-mix appendix figure (no Olmix) for the #2351 rerun: the reproduced baselines plus the three c075
# corpora (Resiliparse, GC-LLM grid-at-natural-shares, GC-Cascade). Freezes OLMix-51 points (final-step evals only)
# and W&B Uncheatable macro bpb (final-step runs only) into snapshots, then renders with
# scratch/natural_mix_ablation/plot_natural.py's own `plot` (arms/labels patched here; that script is untouched).
# GCS/W&B reads capped at 4 threads (laptop fetch limit).
#   set -a; source .env; set +a; uv run --no-sync python .cache/gc_rerun/natural_mix_rerun.py [--refresh]
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import wandb
from matplotlib.figure import Figure

from experiments.scaling_law_sweeps.launch_10k_natural import enumerate_10k_natural_plans
from experiments.scaling_law_sweeps.plot_fourway_natural_olmix_bpb import (
    _CELL_RE,
    RESULTS_PREFIX,
    SUITES,
    _results,
    suite_bpb,
)
from experiments.scaling_law_sweeps.plot_olmixexact_uncheatable_by_size import (
    MACRO_KEY,
    NAME_RE,
    TOKENS_PREFIX,
    WANDB_ENTITY,
    WANDB_PROJECT,
)

# Legend fills column by column (ncol=4): DCLM+Resiliparse | Nemotron-CC full+org | FineWeb+Edu | GC-LLM+GC-Cascade.
ARMS = (
    ("dclm_repro_10k", "DCLM", "#1f77b4"),
    ("resiliparse_c075_10k", "Resiliparse", "#9467bd"),
    ("nemotron_repro_full_10k", "Nemotron-CC", "#ff7f0e"),
    ("nemotron_repro_org_10k", "Nemotron-CC (org)", "#fdae6b"),
    ("fineweb_repro_10k", "FineWeb", "#e377c2"),
    ("fineweb_edu_repro_10k", "FineWeb-Edu", "#17becf"),
    ("gc_llm_c075_10k_natural", "GC-LLM", "#74c476"),
    ("gc_cascade_c075_10k", "GC-Cascade", "#006d2c"),
)
METHODS = tuple(m for m, _, _ in ARMS)
OUT = Path("scratch/plots/natural_mix_rerun")
OLMIX_CSV = OUT / "natural_olmix51_points_rerun.csv"
UNCHEATABLE_JSON = OUT / "natural_uncheatable_rerun.json"
PLOT_SCRIPT = Path("scratch/natural_mix_ablation/plot_natural.py")
WORKERS = 4
LEGEND_NCOL = 4


def _read_json(path: str) -> dict | None:
    fs = fsspec.filesystem("gcs")
    try:
        with fs.open(path) as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def olmix_rows(methods: tuple[str, ...] = METHODS) -> list[dict]:
    """Canonical cells of ``methods`` with a complete OLMix-51 eval of the final checkpoint."""
    tokens = {p.run_name_core: p.t_exp for p in enumerate_10k_natural_plans(methods)}
    fs = fsspec.filesystem("gcs")
    stems: dict[str, str] = {}
    for p in fs.glob(f"{RESULTS_PREFIX}curation-*-expFM_natural-*.json"):
        stem = p.rsplit("/", 1)[-1].removesuffix(".json")
        if stem not in tokens:
            continue
        for m in methods:
            if stem.startswith(f"curation-{m}-expFM_natural-"):
                stems[stem] = m
    names = sorted(stems)
    with ThreadPoolExecutor(WORKERS) as ex:
        evals = list(ex.map(_results, names))
        plans = list(ex.map(_read_json, [f"{RESULTS_PREFIX}{s}.json" for s in names]))
    rows = []
    for stem, res, doc in zip(names, evals, plans, strict=True):
        if res is None:
            logging.warning("no eval: %s", stem)
            continue
        bpb = suite_bpb(res, SUITES["olmix51"])
        if bpb is None:
            logging.warning("partial eval dropped: %s", stem)
            continue
        want = int(doc["plan"]["train_steps"])
        step = re.search(r"step-(\d+)$", res["checkpoint"])
        if step is None or int(step.group(1)) not in (want, want - 1):
            logging.warning("non-final eval dropped: %s (%s, want %d)", stem, res["checkpoint"], want)
            continue
        cell = _CELL_RE.search(stem)
        rows.append({"method": stems[stem], "hidden_dim": int(cell["dim"]), "budget": f"{float(cell['budget']):.0e}",
                     "tokens": tokens[stem], "bpb": f"{bpb:.6f}", "run_name": stem})
    return rows


def uncheatable_rows(methods: tuple[str, ...] = METHODS) -> list[dict]:
    """W&B Uncheatable macro bpb, furthest-trained run per cell, kept only when it reached the final step."""
    api = wandb.Api(timeout=300)
    best: dict[str, tuple[int, dict]] = {}
    for method in methods:
        runs = api.runs(f"{WANDB_ENTITY}/{WANDB_PROJECT}",
                        filters={"display_name": {"$regex": f"^curation-{method}-expFM_natural-"}}, per_page=200)
        for r in runs:
            m = NAME_RE.match(r.name)
            v = r.summary.get(MACRO_KEY) if m and m.group("method") == method else None
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            stem, step = m.group("stem"), int(r.summary.get("_step") or 0)
            if stem not in best or step > best[stem][0]:
                best[stem] = (step, {"stem": stem, "method": method, "dim": int(m.group("dim")),
                                     "macro_bpb": float(v), "step": step, "run": r.name})
    recs = [rec for _, rec in best.values()]
    with ThreadPoolExecutor(WORKERS) as ex:
        docs = list(ex.map(_read_json, [f"{TOKENS_PREFIX}/{r['stem']}.json" for r in recs]))
    rows = []
    for rec, doc in zip(recs, docs, strict=True):
        tokens = ((doc or {}).get("tokens") or {}).get("tokens_trained")
        if not tokens:
            continue
        if rec["step"] < int(doc["plan"]["train_steps"]) - 1:
            logging.warning("non-final W&B uncheatable dropped: %s step %d", rec["run"], rec["step"])
            continue
        rows.append({**rec, "tokens": float(tokens)})
    return rows


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Re-pull GCS + W&B instead of the local snapshots.")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.refresh or not OLMIX_CSV.exists():
        rows = olmix_rows()
        with OLMIX_CSV.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["method", "hidden_dim", "budget", "tokens", "bpb", "run_name"])
            w.writeheader()
            w.writerows(rows)
    if args.refresh or not UNCHEATABLE_JSON.exists():
        UNCHEATABLE_JSON.write_text(json.dumps(uncheatable_rows(), indent=0))

    spec = importlib.util.spec_from_file_location("plot_natural", PLOT_SCRIPT)
    pn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pn)
    pn.ARMS = ARMS
    pn.LINEWIDTH = {"gc_llm_c075_10k_natural": 4.2, "gc_cascade_c075_10k": 4.2}
    olmix, unch = pn.olmix_points(OLMIX_CSV), pn.uncheatable_points(UNCHEATABLE_JSON)
    for name, pts in (("olmix51", olmix), ("uncheatable", unch)):
        for method, label, _ in ARMS:
            by_dim = {d: sum(1 for m, dd, _, _ in pts if m == method and dd == d) for d in pn.DIMS}
            print(f"{name:<12} {label:<18} {by_dim}")
    # plot_natural hardcodes ncol=3; four two-entry family columns need ncol=4.
    legend = Figure.legend
    Figure.legend = lambda self, *a, **kw: legend(self, *a, **{**kw, "ncol": LEGEND_NCOL})
    try:
        pn.plot(olmix, "olmix51", OUT)
        pn.plot(unch, "uncheatable", OUT)
    finally:
        Figure.legend = legend


if __name__ == "__main__":
    main()
