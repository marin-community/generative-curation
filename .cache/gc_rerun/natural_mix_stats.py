# Numbers for the natural-mix appendix text (#2351 rerun): natural-vs-natural gaps and the bpb drop Olmix gives
# each corpus, over matched (model size, budget) cells. Reads natural_mix_rerun.py's OLMix-51 snapshot and
# freezes the mix-arm points next to it.
#   uv run --no-sync python .cache/gc_rerun/natural_mix_stats.py [--refresh]
import argparse
import csv
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("nmr", Path(__file__).with_name("natural_mix_rerun.py"))
nmr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nmr)

SFX = "_mix_olmixexact_lambda0p01"
MIX = {"dclm_repro_10k": "dclm_repro_10k", "resiliparse_c075_10k": "resiliparse_c075_10k",
       "nemotron_repro_full_10k": "nemotron_repro_full_10k", "nemotron_repro_org_10k": "nemotron_repro_org_10k",
       "fineweb_repro_10k": "fineweb_repro_10k", "gc_llm_c075_10k_natural": "gc_llm_c075_10k",
       "gc_cascade_c075_10k": "gc_cascade_c075_10k"}
MIX_CSV = nmr.OUT / "mix_olmix51_points_rerun.csv"
LABEL = {m: lbl for m, lbl, _ in nmr.ARMS}


def load(path):
    return {(r["method"], int(r["hidden_dim"]), r["budget"]): float(r["bpb"]) for r in csv.DictReader(path.open())}


ap = argparse.ArgumentParser()
ap.add_argument("--refresh", action="store_true")
if ap.parse_args().refresh or not MIX_CSV.exists():
    rows = nmr.olmix_rows(tuple(f"{c}{SFX}" for c in MIX.values()))
    with MIX_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
nat, mix = load(nmr.OLMIX_CSV), load(MIX_CSV)
cells = sorted({(d, b) for _, d, b in nat})
print(f"{len(cells)} natural cells")
for ref in ("gc_cascade_c075_10k", "gc_llm_c075_10k_natural"):
    print(f"\n== natural {LABEL[ref]} vs each natural baseline (Δ = other - ref; >0 means ref better)")
    for m, lbl, _ in nmr.ARMS:
        if m == ref:
            continue
        both = [(d, b) for d, b in cells if (ref, d, b) in nat and (m, d, b) in nat]
        diffs = [nat[(m, d, b)] - nat[(ref, d, b)] for d, b in both]
        rel = [100 * (nat[(m, d, b)] - nat[(ref, d, b)]) / nat[(m, d, b)] for d, b in both]
        wins = sum(x > 0 for x in diffs)
        print(f"  {lbl:<18} n={len(both)} ref wins {wins}/{len(both)}  mean Δ {sum(diffs)/len(both):+.4f}  "
              f"mean rel {sum(rel)/len(rel):+.2f}%  min Δ {min(diffs):+.4f}")
print("\n== Olmix gain per corpus: mean (natural - mix)/natural over matched cells")
for m, lbl, _ in nmr.ARMS:
    if m not in MIX:
        continue
    mm = f"{MIX[m]}{SFX}"
    both = [(d, b) for d, b in cells if (m, d, b) in nat and (mm, d, b) in mix]
    if not both:
        continue
    g = [100 * (nat[(m, d, b)] - mix[(mm, d, b)]) / nat[(m, d, b)] for d, b in both]
    print(f"  {lbl:<18} n={len(both)} mean gain {sum(g)/len(g):.2f}%  helps {sum(x > 0 for x in g)}/{len(g)}")
