# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Token counts of released dataset subsets (v1) vs pool-only builds (v2) on the 10,364-WARC pool.

For DCLM-baseline, FineWeb, FineWeb-Edu and Nemotron-CC, compares the released subset that falls on
the pool (v1, deduplicated globally, against the full crawl) with our reproduction from the pool's
raw WARCs (v2, deduplicated only within the pool). For Atlantic-CC, the pool-only builds are the
Generative Curation cascade run on the same WARCs, versus the global-dedup release filtered to the
pool. The cascade has two bars: before the dedup fix (``lpv11_fastpipe_v2``, the paper's 286/26/5
cc_canonical dedup + CORE v2 decon) and after it (``gc_cascade_c075_10k``, the c075 dedup + decon v4
that Atlantic-CC shipped). Counts are llama3 tokens of each corpus's training cache
(``curation_plan.METHODS[...].d_obs_tokens``). The Nemotron-CC reproduction is stacked: its organic
documents (the organic-only cache) under its synthetic rephrasings (the organic-plus-synthetic
cache's tokens minus the organic cache's). Atlantic-CC's two cascade bars are captioned before and
after the dedup fix. Colors match ``plot_fourway_natural_olmix_bpb``; the
released bar is filled and the pool-only bars are hatched. A CSV is written beside the image.

Usage::

    uv run python -m experiments.scaling_law_sweeps.plot_repro_vs_released_tokens \\
        --out scratch/plots/repro_vs_released_tokens.png
"""

from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from experiments.scaling_law_sweeps.curation_plan import METHODS
from experiments.scaling_law_sweeps.plot_fourway_natural_olmix_bpb import (
    ATLANTIC,
    DCLM,
    FINEWEB,
    FINEWEB_EDU,
    NEMOTRON,
)

logger = logging.getLogger(__name__)

DEFAULT_OUT = Path("scratch/plots/repro_vs_released_tokens.png")
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"
LEGEND_GRAY = "#6f6e69"
RELEASED_LABEL = "Released v1 (global dedup)"
REPRO_LABEL = "Reproduction v2 (dedup within pool)"
SYNTHETIC_LABEL = "Synthetic rephrasings (Nemotron-CC reproduction)"
GROUP_WIDTHS = {2: 0.74, 3: 0.94}  # x-extent of one dataset's bars, by bar count
GAP = 0.02  # surface gap between neighbouring bars of a group


@dataclass(frozen=True)
class ReproBar:
    method: str
    with_synthetic_method: str | None
    """Cache holding ``method``'s documents plus synthetic ones, stacked on top of it."""
    caption: str | None
    """Names this bar when a dataset has more than one pool-only build."""


@dataclass(frozen=True)
class Dataset:
    label: str
    color: str
    released_method: str
    repro: tuple[ReproBar, ...]


DATASETS: tuple[Dataset, ...] = (
    Dataset("DCLM", DCLM, "dclm_10k", (ReproBar("dclm_repro_10k", None, None),)),
    Dataset("FineWeb", FINEWEB, "fineweb_cc_10k", (ReproBar("fineweb_repro_10k", None, None),)),
    Dataset("FineWeb-Edu", FINEWEB_EDU, "fineweb_edu_10k", (ReproBar("fineweb_edu_repro_10k", None, None),)),
    Dataset(
        "Nemotron-CC",
        NEMOTRON,
        "nemotron_10k",
        (ReproBar("nemotron_repro_org_10k", "nemotron_repro_full_10k", None),),
    ),
    Dataset(
        "Atlantic-CC",
        ATLANTIC,
        "atlantic_cc_10k",
        (
            ReproBar("lpv11_fastpipe_v2", None, "before\nfix"),
            ReproBar("gc_cascade_c075_10k", None, "after\nfix"),
        ),
    ),
)


def _billions(method: str) -> float:
    return METHODS[method].d_obs_tokens / 1e9


def _bar_total(b: ReproBar) -> float:
    return _billions(b.with_synthetic_method or b.method)


def _label(ax, x: float, y: float, text: str) -> None:
    ax.annotate(text, (x, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)


def _segment_label(ax, x: float, y: float, text: str, color: str) -> None:
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=7.5,
        color=INK,
        zorder=3,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=color, lw=0.8),
    )


def plot(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    for i, d in enumerate(DATASETS):
        n = 1 + len(d.repro)
        group = GROUP_WIDTHS[n]
        width = (group - (n - 1) * GAP) / n
        xs = [i - group / 2 + width / 2 + k * (width + GAP) for k in range(n)]
        released = _billions(d.released_method)
        ax.bar(xs[0], released, width, color=d.color, edgecolor=d.color, lw=1.2, zorder=2)
        _label(ax, xs[0], released, f"{released:.1f}B")
        for x, b in zip(xs[1:], d.repro, strict=True):
            repro, total = _billions(b.method), _bar_total(b)
            ax.bar(x, repro, width, color="white", edgecolor=d.color, hatch="///", lw=1.2, zorder=2)
            _label(ax, x, total, f"{total:.1f}B\n({total / released:.2f}x)")
            if b.caption is not None:
                _segment_label(ax, x, repro / 2, b.caption, d.color)
            if b.with_synthetic_method is None:
                continue
            synthetic = total - repro
            ax.bar(x, synthetic, width, bottom=repro, color="white", edgecolor=d.color, hatch="..", lw=1.2, zorder=2)
            _segment_label(ax, x, repro / 2, f"organic\n{repro:.1f}B", d.color)
            _segment_label(ax, x, repro + synthetic / 2, f"synthetic\n{synthetic:.1f}B", d.color)
    ax.set_xticks(range(len(DATASETS)), [d.label for d in DATASETS], fontsize=10, color=INK)
    ax.set_ylabel("llama3 tokens (billions)", color=INK_SECONDARY)
    ax.set_ylim(0, max(_bar_total(b) for d in DATASETS for b in d.repro) * 1.2)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", colors=INK_SECONDARY)
    ax.legend(
        handles=[
            Patch(facecolor=LEGEND_GRAY, edgecolor=LEGEND_GRAY, label=RELEASED_LABEL),
            Patch(facecolor="white", edgecolor=LEGEND_GRAY, hatch="///", label=REPRO_LABEL),
            Patch(facecolor="white", edgecolor=LEGEND_GRAY, hatch="..", label=SYNTHETIC_LABEL),
        ],
        loc="upper left",
        frameon=False,
        fontsize=9,
    )
    ax.set_title("Tokens on the 10,364-WARC pool: released (v1) vs. reproduction (v2)", fontsize=11, color=INK)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    logger.info("wrote %s", out)


def write_table(out: Path) -> None:
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "version", "method", "tokens"])
        for d in DATASETS:
            w.writerow([d.label, RELEASED_LABEL, d.released_method, METHODS[d.released_method].d_obs_tokens])
            for b in d.repro:
                for method in (b.method, b.with_synthetic_method):
                    if method is not None:
                        w.writerow([d.label, REPRO_LABEL, method, METHODS[method].d_obs_tokens])
    logger.info("wrote %s", out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    plot(args.out)
    write_table(args.out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
