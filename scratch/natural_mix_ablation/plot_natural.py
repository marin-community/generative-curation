"""Natural-mix (no Olmix) figures: each corpus trained at its natural distribution.

Baselines are our reproductions of DCLM, Nemotron-CC, FineWeb and FineWeb-Edu from the pool's raw
WARCs; Resiliparse, GC-LLM and GC-Cascade are the paper's (pre-c075) corpora. Same panel layout and
palette as the main results figure. Reads the frozen snapshots written by dump_repro_points.py
(Olmix-51, CSV) and dump_uncheatable.py (W&B Uncheatable Eval macro bpb, JSON).

Usage (from the marin repo root):
    uv run --no-sync python scratch/natural_mix_ablation/plot_natural.py OLMIX_CSV UNCHEATABLE_JSON OUTPUT_DIR
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from experiments.scaling_law_sweeps.curation_plan import METHODS
from experiments.scaling_law_sweeps.plot_loss_vs_tokens_by_size import PAPER_RCPARAMS
from experiments.scaling_law_sweeps.plot_olmixexact_bpb_by_size import _tokens_label

DIMS = (512, 1536, 2432)
# (method, legend label, color), in legend order. Colors follow the paper's main-results palette.
ARMS = (
    ("dclm_repro_10k", "DCLM-baseline", "#1f77b4"),
    ("nemotron_repro_full_10k", "Nemotron-CC", "#ff7f0e"),
    ("fineweb_repro_10k", "FineWeb", "#e377c2"),
    ("fineweb_edu_repro_10k", "FineWeb-Edu", "#17becf"),
    ("resiliparse_10k", "Resiliparse", "#9467bd"),
    ("lpv11_10k_natural", "GC-LLM", "#74c476"),
    ("lpv11_fastpipe_v2", "GC-Cascade", "#006d2c"),
)
LINEWIDTH = {"lpv11_10k_natural": 4.2, "lpv11_fastpipe_v2": 4.2}
YLABEL = {"olmix51": "BPB (olmix 51-task suite)", "uncheatable": "BPB (Uncheatable Eval)"}
PARAMS = {512: "157M params", 1536: "998M params", 2432: "2.9B params"}
# Half the epoch mark's height, as a fraction of the y-axis range.
EPOCH_MARK_HALF_HEIGHT = 0.065


def olmix_points(path: Path) -> list[tuple[str, int, float, float]]:
    return [(r["method"], int(r["hidden_dim"]), float(r["tokens"]), float(r["bpb"])) for r in csv.DictReader(path.open())]


def uncheatable_points(path: Path) -> list[tuple[str, int, float, float]]:
    return [(r["method"], int(r["dim"]), float(r["tokens"]), float(r["macro_bpb"])) for r in json.loads(path.read_text())]


def plot(points: list[tuple[str, int, float, float]], metric: str, out_dir: Path) -> None:
    plt.rcParams.update(PAPER_RCPARAMS)
    fig, axes = plt.subplots(1, len(DIMS), figsize=(7.2 * len(DIMS), 6.4), sharey=True)
    for ax, dim in zip(axes, DIMS, strict=True):
        for method, label, color in ARMS:
            pts = sorted((t, b) for m, d, t, b in points if m == method and d == dim)
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                "-",
                color=color,
                linewidth=LINEWIDTH.get(method, 3.0),
                alpha=0.95,
                marker="o",
                markersize=9.2,
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=f"{label} — {METHODS[method].d_obs_tokens / 1e9:.1f}B tokens",
                zorder=3,
            )
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        subs = (1.0,) if np.log10(hi / lo) > 1.6 else (1.0, 2.0, 5.0)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_tokens_label))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_title(PARAMS[dim])
        ax.set_xlabel("Tokens trained")
        ax.grid(True, which="major", linewidth=0.5, alpha=0.35)
    axes[0].set_ylabel(YLABEL[metric])
    # A natural arm samples its corpus in proportion, so its first epoch ends at the corpus size.
    # Mark that point with a short dashed segment across the dataset's own curve (interpolated in
    # log tokens); left of it the run has seen no token twice. No mark if the curve stops short.
    # Drawn after every panel so the shared y-range, and so the segment length, is final.
    ylo, yhi = axes[0].get_ylim()
    half = EPOCH_MARK_HALF_HEIGHT * (yhi - ylo)
    for ax, dim in zip(axes, DIMS, strict=True):
        for method, _, color in ARMS:
            pts = sorted((t, b) for m, d, t, b in points if m == method and d == dim)
            epoch = METHODS[method].d_obs_tokens
            if len(pts) < 2 or not pts[0][0] <= epoch <= pts[-1][0]:
                continue
            y = np.interp(np.log10(epoch), np.log10([p[0] for p in pts]), [p[1] for p in pts])
            ax.plot(
                [epoch, epoch],
                [y - half, y + half],
                linestyle=(0, (2.5, 1.5)),
                linewidth=3.5,
                color=color,
                solid_capstyle="butt",
                zorder=5,
                path_effects=[pe.Stroke(linewidth=6.5, foreground="white"), pe.Normal()],
            )
    for ax in axes:
        ax.set_ylim(ylo, yhi)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=20, frameon=False, bbox_to_anchor=(0.5, -0.30))
    stem = out_dir / f"natural_{metric}_bpb_by_size"
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.3)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"wrote {stem}.{{png,pdf}}")


def main() -> None:
    olmix_csv, uncheatable_json, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    plot(olmix_points(olmix_csv), "olmix51", out_dir)
    if uncheatable_json.exists():
        plot(uncheatable_points(uncheatable_json), "uncheatable", out_dir)


if __name__ == "__main__":
    main()
