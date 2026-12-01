# Headline % claims for the #2351 rerun, from best observed bpb (min over budgets) per (arm, model size), on the
# Olmix-51 suite and Uncheatable Eval macro bpb, olmixexact mix arms only. Also recomputes the same claims on the
# old-dedup paper snapshot (scratch/natural_mix_ablation + the paper's W&B uncheatable cache) to check that the
# definitions reproduce the numbers printed in the paper.
#   set -a; source .env; set +a; uv run --no-sync python .cache/gc_rerun/paper_numbers_rerun.py [--refresh]
import argparse
import csv
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.scaling_law_sweeps.plot_olmixexact_uncheatable_by_size import MACRO_KEY

spec = importlib.util.spec_from_file_location("nmr", Path(__file__).with_name("natural_mix_rerun.py"))
nmr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nmr)

SFX = "_mix_olmixexact_lambda0p01"
DIMS = (512, 1536, 2432)
NEW = {"DCLM": "dclm_repro_10k", "Nemotron-CC": "nemotron_repro_full_10k", "Nemotron-CC (org)": "nemotron_repro_org_10k",
       "FineWeb": "fineweb_repro_10k", "Resiliparse": "resiliparse_c075_10k", "GC-LLM": "gc_llm_c075_10k",
       "GC-Cascade": "gc_cascade_c075_10k"}
OLD = {"DCLM": "dclm_10k", "Nemotron-CC": "nemotron_full_10k", "FineWeb": "fineweb_cc_10k",
       "FineWeb-Edu": "fineweb_edu_10k", "Resiliparse": "resiliparse_10k", "GC-LLM": "lpv11_10k",
       "GC-Cascade": "lpv11_fastpipe_v2_10k"}
MIX_CSV = nmr.OUT / "mix_olmix51_points_rerun.csv"
MIX_UNCH = nmr.OUT / "mix_uncheatable_rerun.json"
OLD_OLMIX = Path("scratch/natural_mix_ablation/olmo_bpb_records_2026-11-14.json")
OLD_UNCH = Path("scratch/plots/olmo_bpb_10k/paper/wandb_uncheatable_olmixexact_cache.json")


def best(points):
    """{(method, dim): min bpb} from (method, dim, bpb) triples."""
    out = {}
    for m, d, v in points:
        if d in DIMS:
            out[(m, d)] = min(v, out.get((m, d), float("inf")))
    return out


def report(tag, arms, suites):
    print(f"\n######## {tag}")
    for suite, b in suites.items():
        print(f"-- {suite}: best observed bpb")
        for lbl, m in arms.items():
            print(f"   {lbl:<18}" + "  ".join(f"d{d}={b.get((m + SFX, d), float('nan')):.4f}" for d in DIMS))

    def rel(ours, base, suite, d):
        b = suites[suite]
        o, x = b.get((arms[ours] + SFX, d)), b.get((arms[base] + SFX, d))
        return None if o is None or x is None else 100 * (x - o) / x

    for ours in ("GC-Cascade", "GC-LLM"):
        print(f"-- {ours}: % lower best-observed bpb than each other arm (negative = worse)")
        for suite in suites:
            for base in arms:
                if base == ours:
                    continue
                vals = [rel(ours, base, suite, d) for d in DIMS]
                print(f"   {suite:<11} vs {base:<18}" + "  ".join(f"d{d}={v:+6.2f}%" if v is not None else f"d{d}=   n/a "
                                                            for d, v in zip(DIMS, vals)))


ap = argparse.ArgumentParser()
ap.add_argument("--refresh", action="store_true")
refresh = ap.parse_args().refresh
# Uncheatable macro bpb from each run's training completion record (final-step eval; W&B summaries of resumed runs
# can stop short of the final step).
if refresh or not MIX_UNCH.exists():
    names = [r["run_name"] for r in csv.DictReader(MIX_CSV.open())]
    with ThreadPoolExecutor(nmr.WORKERS) as ex:
        docs = list(ex.map(nmr._read_json, [f"{nmr.RESULTS_PREFIX}{s}.json" for s in names]))
    MIX_UNCH.write_text(json.dumps([{"stem": s, "macro_bpb": d["eval"][MACRO_KEY]} for s, d in zip(names, docs, strict=True)
                                    if MACRO_KEY in (d.get("eval") or {})], indent=0))
olmix_rows = list(csv.DictReader(MIX_CSV.open()))
meta = {r["run_name"]: (r["method"], int(r["hidden_dim"])) for r in olmix_rows}
new_olmix = [(r["method"], int(r["hidden_dim"]), float(r["bpb"])) for r in olmix_rows]
new_unch = [(*meta[r["stem"]], r["macro_bpb"]) for r in json.loads(MIX_UNCH.read_text())]
for name, pts in (("olmix51", new_olmix), ("uncheatable", new_unch)):
    for lbl, m in NEW.items():
        print(f"{name:<11} {lbl:<18} cells per dim:", {d: sum(1 for mm, dd, _ in pts if mm == m + SFX and dd == d) for d in DIMS})
old_olmix = [(r["method"], r["hidden_dim"], r["bpb"]["olmix51_bpb"]) for r in json.loads(OLD_OLMIX.read_text())
             if r["method"].endswith(SFX) and r["bpb"].get("olmix51_bpb") is not None]
old_unch = [(r["method"], r["dim"], r["macro_bpb"]) for r in json.loads(OLD_UNCH.read_text())]
report("OLD (paper, old dedup) — definition check", OLD, {"olmix51": best(old_olmix), "uncheatable": best(old_unch)})
report("NEW (rerun: c075 + repro baselines)", NEW, {"olmix51": best(new_olmix), "uncheatable": best(new_unch)})
