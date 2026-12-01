# Not a paper figure: MMLU-domain arms of the #2351 rerun, target-category mean choice log-prob vs tokens trained.
# Rows = model size (157M, 1B), columns = target domain; one line per corpus (each MMLU arm scored on its own target
# category; FineWeb-Edu natural runs scored on every category). Reads the verified-only MMLU rollup (never results.json).
#   uv run --no-sync python .cache/gc_rerun/plot_mmlu_lines_rerun.py
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

from experiments.scaling_law_sweeps.make_domain_comparison_table import TARGET_CATEGORY, TARGETS
from experiments.scaling_law_sweeps.plot_domain_v2_mmlu import SIZE_PARAMS, load_records
from experiments.scaling_law_sweeps.plot_loss_vs_tokens_by_size import PAPER_RCPARAMS

ROWS = (
    ("FineWeb", "fineweb_repro_10k", "#e377c2"),
    ("FineWeb-Edu (natural)", "fineweb_edu_10k", "#17becf"),
    ("DCLM", "dclm_repro_10k", "#1f77b4"),
    ("Resiliparse", "resiliparse_c075_10k", "#9467bd"),
    ("Nemotron-CC", "nemotron_repro_full_10k", "#ff7f0e"),
    ("Nemotron-CC (org)", "nemotron_repro_org_10k", "#fdae6b"),
    ("GC LLM", "gc_llm_c075_10k", "#74c476"),
    ("GC Cascade", "gc_cascade_c075_10k", "#006d2c"),
)
OURS = {"gc_llm_c075_10k", "gc_cascade_c075_10k"}
DIMS = (512, 1536)
DIM_TITLE = {512: "157M", 1536: "1B"}
TARGET_TITLE = {"mmlu_stem": "MMLU STEM", "mmlu_humanities": "MMLU Humanities", "mmlu_social_sciences": "MMLU Social Sciences"}
OUT = Path("scratch/plots/mmlu_lines_rerun")
MAX_BUDGET = 3e20


def series() -> dict[tuple[str, str, int], dict[float, float]]:
    """{(corpus, target, dim): {tokens: target-category clp}} for the k20 mix arms and FineWeb-Edu natural."""
    wanted = {c for _, c, _ in ROWS}
    out: dict[tuple[str, str, int], dict[float, float]] = {}
    for r in load_records():
        if r.corpus not in wanted or r.hidden_dim not in DIMS or r.gen not in ("k20", "natural"):
            continue
        if r.budget > MAX_BUDGET:  # FineWeb-Edu natural runs go past the arms' 3e20 cap
            continue
        cats = dict(r.clp_by_cat)
        for target in TARGETS if r.target == "all" else (r.target,):
            val = cats.get(TARGET_CATEGORY[target])
            if val is not None:
                out.setdefault((r.corpus, target, r.hidden_dim), {})[r.budget / (6.0 * SIZE_PARAMS[r.hidden_dim])] = val
    return out


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    data = series()
    plt.rcParams.update(PAPER_RCPARAMS)
    fig, axes = plt.subplots(len(DIMS), len(TARGETS), figsize=(18, 10), squeeze=False)
    for i, dim in enumerate(DIMS):
        for j, target in enumerate(TARGETS):
            ax = axes[i][j]
            for label, corpus, color in ROWS:
                pts = sorted(data.get((corpus, target, dim), {}).items())
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ours = corpus in OURS
                ax.plot(xs, ys, marker="o", color=color, lw=3.2 if ours else 1.8, ms=7 if ours else 5,
                        mec="white", mew=1.0, zorder=3 if ours else 2, label=f"{label} ({len(pts)})" if i == 0 and j == 0 else label)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: f"{x / 1e9:g}B" if x >= 1e9 else f"{x / 1e6:g}M"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=0.25)
            ax.set_title(f"{TARGET_TITLE[target]} — {DIM_TITLE[dim]}", fontsize=20)
            if j == 0:
                ax.set_ylabel("Choice log-prob (↑ better)")
            if i == len(DIMS) - 1:
                ax.set_xlabel("Tokens trained")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, [lbl.rsplit(" (", 1)[0] for lbl in labels], loc="lower center", ncol=4, frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"mmlu_clp_vs_tokens.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    print("wrote", OUT / "mmlu_clp_vs_tokens.png")
    for (corpus, target, dim), d in sorted(data.items()):
        print(f"{dim:>5} {target:<22} {corpus:<26} n={len(d):>2}  best={max(d.values()):.3f}")


if __name__ == "__main__":
    main()
