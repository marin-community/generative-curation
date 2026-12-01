# Preliminary Figure 5 (best MMLU choice log-prob per target domain) with the #2351 rerun arms: faithful baseline repros
# (DCLM, Nemotron-CC full and organic, FineWeb) and the GC/Resiliparse corpora with the shipped dedup (c075). Paper code untouched:
# the rows/colours/output dir of plot_domain_comparison_bars are swapped in here. Reads the verified-only MMLU rollup.
# Two versions per size: "best over available budgets" (paper definition, but cells are still missing) and "best over
# budgets every method has" (fair while partial). Prints a per-cell table with the arg-max budget and coverage.
#   uv run --no-sync python .cache/gc_rerun/plot_mmlu_bars_rerun.py
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt

import experiments.scaling_law_sweeps.plot_domain_comparison_bars as bars
from experiments.scaling_law_sweeps.plot_domain_v2_mmlu import load_records
from experiments.scaling_law_sweeps.plot_loss_vs_tokens_by_size import PAPER_RCPARAMS

ROWS = (
    ("Resiliparse", "resiliparse_c075_10k", False),
    ("DCLM", "dclm_repro_10k", False),
    ("Nemotron-CC", "nemotron_repro_full_10k", False),
    ("Nemotron-CC (org)", "nemotron_repro_org_10k", False),
    ("FineWeb", "fineweb_repro_10k", False),
    ("GC LLM (Ours)", "gc_llm_c075_10k", True),
    ("GC Cascade (Ours)", "gc_cascade_c075_10k", True),
)
OLD = {
    "resiliparse_c075_10k": "resiliparse_10k",
    "dclm_repro_10k": "dclm_10k",
    "nemotron_repro_full_10k": "nemotron_full_10k",
    "nemotron_repro_org_10k": "",  # no pre-repro organic arm
    "fineweb_repro_10k": "fineweb_cc_10k",
    "gc_llm_c075_10k": "lpv11_10k",
    "gc_cascade_c075_10k": "lpv11_fastpipe_v2_10k",
}
COLORS = {
    "resiliparse_c075_10k": "#9467bd",
    "dclm_repro_10k": "#1f77b4",
    "nemotron_repro_full_10k": "#ff7f0e",
    "nemotron_repro_org_10k": "#fdae6b",
    "fineweb_repro_10k": "#e377c2",
    "gc_llm_c075_10k": "#74c476",
    "gc_cascade_c075_10k": "#006d2c",
}
# The complete arm grid is what the finished DCLM repro has (all 54 MMLU cells trained + evaluated 11-14).
REFERENCE = "dclm_repro_10k"
OUT = Path("scratch/plots/mmlu_bars_rerun_initial")


def per_budget() -> dict[tuple[str, str, int], dict[float, float]]:
    """{(corpus, target, dim): {budget: best target-category clp over generations}}."""
    out: dict[tuple[str, str, int], dict[float, float]] = {}
    natural = {c for _, c in bars.NATURAL_ROWS}
    for r in load_records():
        if r.hidden_dim not in bars.DIMS:
            continue
        # Natural (unmixed) reference runs have no target; they score on every target category.
        targets = bars.TARGETS if (r.target == "all" and r.corpus in natural) else (r.target,)
        for target in targets:
            cat = bars.TARGET_CATEGORY.get(target)
            val = dict(r.clp_by_cat).get(cat) if cat else None
            if val is None:
                continue
            d = out.setdefault((r.corpus, target, r.hidden_dim), {})
            d[r.budget] = max(val, d.get(r.budget, float("-inf")))
    return out


def best(pb, budgets_for) -> dict[tuple[str, str, int], float]:
    cells = {}
    for (corpus, target, dim), d in pb.items():
        vals = [v for b, v in d.items() if b in budgets_for(target, dim)]
        if vals:
            cells[(corpus, target, dim)] = max(vals)
    return cells


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    pb = per_budget()
    full ={(t, d): set(pb.get((REFERENCE, t, d), {})) for t in bars.TARGETS for d in bars.DIMS}
    common = {
        (t, d): set.intersection(*[set(pb.get((c, t, d), {})) for _, c, _ in ROWS]) for t in bars.TARGETS for d in bars.DIMS
    }

    print(f"{'dim':>5} {'target':<22} {'dataset':<22} {'best(avail)':>11} {'@budget':>8} {'cov':>5} {'best(common)':>12} {'old best':>9}")
    for d in bars.DIMS:
        for t in bars.TARGETS:
            print(f"{d:>5} {t:<22} common budgets: {sorted(common[(t, d)])}")
            for label, c, _ in ROWS:
                cell = pb.get((c, t, d), {})
                if not cell:
                    print(f"{d:>5} {t:<22} {label:<22} {'-':>11}")
                    continue
                b, v = max(cell.items(), key=lambda kv: kv[1])
                vc = [v2 for b2, v2 in cell.items() if b2 in common[(t, d)]]
                old = pb.get((OLD[c], t, d), {})
                print(
                    f"{d:>5} {t:<22} {label:<22} {v:>11.3f} {b:>8.0e} {len(cell):>2}/{len(full[(t, d)]):<2} "
                    f"{max(vc) if vc else float('nan'):>12.3f} {max(old.values()) if old else float('nan'):>9.3f}"
                )

    bars.ROWS = ROWS
    bars.CORPUS_DISPLAY.update({c: (lbl, COLORS[c]) for lbl, c, _ in ROWS})
    plt.rcParams.update(PAPER_RCPARAMS)
    plt.rcParams.update(bars.FIGURE_RCPARAMS)
    for tag, budgets_for in (("available", lambda t, d: full[(t, d)]), ("common", lambda t, d: common[(t, d)])):
        cells = best(pb, budgets_for)
        rows = bars.sorted_rows(cells)
        bars.OUT_DIR = OUT / tag
        for stem in bars.render_split(cells, rows, labels=True):
            print("wrote", stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
