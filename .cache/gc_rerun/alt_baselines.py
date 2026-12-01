# Data, figures and numbers for the "Alternative Baseline Reproduction" appendix: the paper's earlier baselines (each
# released dataset filtered to the 10,364 pool WARCs, globally deduplicated by its authors) next to our current
# corpora (c075 Resiliparse / GC-LLM / GC-Cascade) and the reproduced baselines of the main text.
# Snapshots (final-step evals only) go to scratch/plots/alt_baselines/; figures via the paper scripts' own renderers.
#   set -a; source .env; set +a; uv run --no-sync python .cache/gc_rerun/alt_baselines.py [--refresh]
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from matplotlib.figure import Figure

from experiments.scaling_law_sweeps.curation_plan import METHODS
from experiments.scaling_law_sweeps.plot_olmixexact_uncheatable_by_size import MACRO_KEY

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("nmr", HERE / "natural_mix_rerun.py")
nmr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nmr)

SFX = "_mix_olmixexact_lambda0p01"
DIMS = (512, 1536, 2432)
OUT = Path("scratch/plots/alt_baselines")
# Released-and-filtered arms: natural method, mix method (None = no mix arm), label, color.
RELEASED = {
    "DCLM-baseline": ("dclm_10k", "dclm_10k" + SFX, "#1f77b4"),
    "Nemotron-CC": ("nemotron_10k", "nemotron_full_10k" + SFX, "#ff7f0e"),
    "FineWeb": ("fineweb_cc_10k", "fineweb_cc_10k" + SFX, "#e377c2"),
    "FineWeb-Edu": ("fineweb_edu_10k", "fineweb_edu_10k" + SFX, "#17becf"),
    "Atlantic-CC": ("atlantic_cc_10k", None, "#d62728"),
}
# The main text's arms (reproduced baselines + c075 corpora), natural and mix.
CURRENT = {
    "DCLM": ("dclm_repro_10k", "dclm_repro_10k" + SFX),
    "Nemotron-CC": ("nemotron_repro_full_10k", "nemotron_repro_full_10k" + SFX),
    "FineWeb": ("fineweb_repro_10k", "fineweb_repro_10k" + SFX),
    "FineWeb-Edu": ("fineweb_edu_repro_10k", None),
    "Resiliparse": ("resiliparse_c075_10k", "resiliparse_c075_10k" + SFX),
    "GC-LLM": ("gc_llm_c075_10k_natural", "gc_llm_c075_10k" + SFX),
    "GC-Cascade": ("gc_cascade_c075_10k", "gc_cascade_c075_10k" + SFX),
}
# Released arm label -> the main text's counterpart (Atlantic-CC is GC-Cascade's own release).
COUNTERPART = {"DCLM-baseline": "DCLM", "Nemotron-CC": "Nemotron-CC", "FineWeb": "FineWeb", "FineWeb-Edu": "FineWeb-Edu",
               "Atlantic-CC": "GC-Cascade"}
FIELDS = ["method", "hidden_dim", "budget", "tokens", "bpb", "run_name"]


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def _uncheatable(rows: list[dict]) -> dict[str, float]:
    with ThreadPoolExecutor(nmr.WORKERS) as ex:
        docs = list(ex.map(nmr._read_json, [f"{nmr.RESULTS_PREFIX}{r['run_name']}.json" for r in rows]))
    return {r["run_name"]: d["eval"][MACRO_KEY] for r, d in zip(rows, docs, strict=True)
            if d and MACRO_KEY in (d.get("eval") or {})}


def snapshots(refresh: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    nat, mix = OUT / "released_natural_olmix51.csv", OUT / "released_mix_olmix51.csv"
    if refresh or not nat.exists():
        _write(nat, nmr.olmix_rows(tuple(v[0] for v in RELEASED.values())))
    if refresh or not mix.exists():
        rows = nmr.olmix_rows(tuple(v[1] for v in RELEASED.values() if v[1]))
        _write(mix, rows)
        (OUT / "released_mix_uncheatable.json").write_text(json.dumps(_uncheatable(rows), indent=0))


def load(path: Path) -> dict[tuple[str, int, str], float]:
    return {(r["method"], int(r["hidden_dim"]), r["budget"]): float(r["bpb"]) for r in csv.DictReader(path.open())}


def best(points: dict, method: str, dim: int) -> float | None:
    vals = [v for (m, d, _), v in points.items() if m == method and d == dim]
    return min(vals) if vals else None


def matched(a: dict, ma: str, b: dict, mb: str) -> list[tuple[float, float]]:
    return [(a[k], b[(mb, k[1], k[2])]) for k in a if k[0] == ma and k[1] in DIMS and (mb, k[1], k[2]) in b]


def report() -> None:
    rn, rm = load(OUT / "released_natural_olmix51.csv"), load(OUT / "released_mix_olmix51.csv")
    cn, cm = load(nmr.OLMIX_CSV), load(nmr.OUT / "mix_olmix51_points_rerun.csv")
    run_meta = {r["run_name"]: (r["method"], int(r["hidden_dim"]), r["budget"])
                for r in csv.DictReader((OUT / "released_mix_olmix51.csv").open())}
    ru = {run_meta[k]: v for k, v in json.loads((OUT / "released_mix_uncheatable.json").read_text()).items()}
    cmeta = {r["run_name"]: (r["method"], int(r["hidden_dim"]), r["budget"])
             for r in csv.DictReader((nmr.OUT / "mix_olmix51_points_rerun.csv").open())}
    cu = {cmeta[r["stem"]]: r["macro_bpb"] for r in json.loads((nmr.OUT / "mix_uncheatable_rerun.json").read_text())}

    print("== cells per dim (natural | mix)")
    for lbl, (n, m, _) in RELEASED.items():
        cn_ = {d: sum(1 for k in rn if k[0] == n and k[1] == d) for d in DIMS}
        cm_ = {d: sum(1 for k in rm if k[0] == m and k[1] == d) for d in DIMS} if m else "-"
        print(f"  {lbl:<14} natural {cn_}  mix {cm_}")
    print("\n== tokens on the pool (released-filtered -> reproduced)")
    for lbl, (n, _, _) in RELEASED.items():
        cur = CURRENT[COUNTERPART[lbl]][0]
        print(f"  {lbl:<14} {METHODS[n].d_obs_tokens / 1e9:7.2f}B -> {METHODS[cur].d_obs_tokens / 1e9:7.2f}B  "
              f"({METHODS[cur].d_obs_tokens / METHODS[n].d_obs_tokens:.1f}x)")

    for suite, rel, cur in (("olmix51", rm, cm), ("uncheatable", ru, cu)):
        print(f"\n== MIX {suite}: best observed bpb (157M / 1B / 2.9B)")
        for lbl, (_, m, _) in RELEASED.items():
            if m:
                print(f"  released {lbl:<14}" + "  ".join(f"{best(rel, m, d):.4f}" for d in DIMS))
        for lbl, (_, m) in CURRENT.items():
            if m:
                print(f"  current  {lbl:<14}" + "  ".join(f"{best(cur, m, d):.4f}" for d in DIMS))
        for ours in ("GC-Cascade", "GC-LLM"):
            om = CURRENT[ours][1]
            print(f"  -- {ours} % lower best observed bpb than released baseline (157M / 1B / 2.9B)")
            for lbl, (_, m, _) in RELEASED.items():
                if m:
                    vals = [100 * (best(rel, m, d) - best(cur, om, d)) / best(rel, m, d) for d in DIMS]
                    print(f"     vs {lbl:<14}" + "  ".join(f"{v:+6.2f}%" for v in vals))
        print(f"  -- reproduced minus released, mean over matched cells (negative = reproduction better)")
        for lbl, (_, m, _) in RELEASED.items():
            if m and CURRENT[COUNTERPART[lbl]][1]:
                pairs = matched(cur, CURRENT[COUNTERPART[lbl]][1], rel, m)
                d = [a - b for a, b in pairs]
                print(f"     {lbl:<14} n={len(d)} mean {sum(d) / len(d):+.4f}  repro better in {sum(x < 0 for x in d)}/{len(d)}")

    print("\n== NATURAL olmix51: mean over matched cells, (other - ref)/other, + = ref better")
    allnat = {**rn, **cn}
    for ref_lbl, ref in (("GC-Cascade", CURRENT["GC-Cascade"][0]), ("Atlantic-CC (released)", "atlantic_cc_10k")):
        print(f"  -- ref {ref_lbl}")
        others = [(f"released {lbl}", v[0]) for lbl, v in RELEASED.items()] + [("current GC-Cascade", CURRENT["GC-Cascade"][0])]
        for olbl, om in others:
            if om == ref:
                continue
            pairs = matched(allnat, ref, allnat, om)
            if not pairs:
                continue
            rel = [100 * (o - r) / o for r, o in pairs]
            wins = sum(o > r for r, o in pairs)
            print(f"     vs {olbl:<26} n={len(pairs)} ref wins {wins}/{len(pairs)} mean {sum(rel) / len(rel):+.2f}%")
    print("  -- reproduced minus released (natural), mean over matched cells")
    for lbl, (n, _, _) in RELEASED.items():
        if lbl != "Atlantic-CC":
            d = [a - b for a, b in matched(cn, CURRENT[COUNTERPART[lbl]][0], rn, n)]
            print(f"     {lbl:<14} n={len(d)} mean {sum(d) / len(d):+.4f}  repro better in {sum(x < 0 for x in d)}/{len(d)}")
    print("  -- Olmix gain for released baselines (mean (natural - mix)/natural over matched cells)")
    for lbl, (n, m, _) in RELEASED.items():
        if m:
            g = [100 * (a - b) / a for a, b in matched(rn, n, rm, m)]
            print(f"     {lbl:<14} n={len(g)} {sum(g) / len(g):.2f}%")


def natural_figure() -> None:
    """Natural-mix figure: released baselines + Atlantic-CC (released) + our current corpora."""
    pspec = importlib.util.spec_from_file_location("plot_natural", nmr.PLOT_SCRIPT)
    pn = importlib.util.module_from_spec(pspec)
    pspec.loader.exec_module(pn)
    pn.ARMS = (
        ("dclm_10k", "DCLM-baseline", "#1f77b4"),
        ("nemotron_10k", "Nemotron-CC", "#ff7f0e"),
        ("fineweb_cc_10k", "FineWeb", "#e377c2"),
        ("fineweb_edu_10k", "FineWeb-Edu", "#17becf"),
        ("resiliparse_c075_10k", "Resiliparse", "#9467bd"),
        ("atlantic_cc_10k", "Atlantic-CC (released)", "#d62728"),
        ("gc_llm_c075_10k_natural", "GC-LLM", "#74c476"),
        ("gc_cascade_c075_10k", "GC-Cascade", "#006d2c"),
    )
    pn.LINEWIDTH = {"gc_llm_c075_10k_natural": 4.2, "gc_cascade_c075_10k": 4.2}
    merged = OUT / "natural_olmix51_merged.csv"
    current = list(csv.DictReader(nmr.OLMIX_CSV.open()))
    cells = {(r["hidden_dim"], r["budget"]) for r in current}  # the main text's 25 (size, budget) cells
    rows = [r for r in csv.DictReader((OUT / "released_natural_olmix51.csv").open()) if (r["hidden_dim"], r["budget"]) in cells]
    rows += [r for r in current if r["method"] in {"resiliparse_c075_10k", "gc_llm_c075_10k_natural", "gc_cascade_c075_10k"}]
    _write(merged, rows)
    legend = Figure.legend
    Figure.legend = lambda self, *a, **kw: legend(self, *a, **{**kw, "ncol": 4})
    try:
        pn.plot(pn.olmix_points(merged), "olmix51", OUT)
    finally:
        Figure.legend = legend


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    snapshots(args.refresh)
    report()
    natural_figure()


if __name__ == "__main__":
    main()
