# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OLMix-BPB of the natural-mix curation sweeps on the shared 10,364-WARC pool.

Compares released dataset subsets on the pool (DCLM-baseline, FineWeb, FineWeb-Edu,
Nemotron-CC, Atlantic-CC), our reproductions of DCLM / FineWeb / FineWeb-Edu / Nemotron-CC
from the pool's raw WARCs (Nemotron-CC both organic-only and organic plus its synthetic
rephrasings), and the GC-Cascade corpus both as in the paper (``lpv11_fastpipe_v2``) and with the dedup and
decon Atlantic-CC shipped (``gc_cascade_c075_10k``). Each is trained with the frozen ``expFM_natural``
isoflop grid and evaluated with ``run_olmo_bpb_eval``. One panel per model width; x is the number of
tokens trained (batch size x steps x sequence length); y is the mean bits-per-byte over the OLMix paper's
51-task suite (``build_olmix_exact_tasks(include_mmlu=True)``; ``--suite olmix47`` drops
the 4 MMLU tasks), lower is better.

Color identifies the dataset; line style separates the released subset (solid, filled markers)
from our reproduction (dashed, hollow markers). The organic-plus-synthetic Nemotron-CC
reproduction is dash-dotted with half-filled markers; GC-Cascade with the shipped dedup is dotted.
Only canonical grid cells are plotted (seed replicates and off-grid batch sizes are ignored), and a
cell is plotted only when every one of the suite's tasks has a bpb: partial evals are dropped, never
averaged. Results are read from every
region bucket an eval has run in. The legend carries each corpus's post-decon token count on
the pool. A CSV of the plotted points is written beside the image.

Usage::

    uv run python -m experiments.scaling_law_sweeps.plot_fourway_natural_olmix_bpb \\
        --out scratch/plots/fourway_natural_olmix_bpb.png
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import fsspec
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from rigging.filesystem.storage_path import StoragePath

from experiments.data_mixing.olmix_tasks import build_olmix_exact_tasks
from experiments.scaling_law_sweeps.curation_plan import METHODS
from experiments.scaling_law_sweeps.launch_10k_natural import enumerate_10k_natural_plans

logger = logging.getLogger(__name__)

BPB_REGIONS = ("us-east5", "us-central1", "us-east1", "eu-west4", "us-central2")
BPB_SUBPATH = "metadata/olmo_bpb_results"
RESULTS_PREFIX = "gs://marin-us-central1/metadata/data_curation_10k_natural_results/"
DEFAULT_OUT = Path("scratch/plots/fourway_natural_olmix_bpb.png")
# Task suites by CLI name. olmix47 drops the 4 MMLU tasks, which older eval waves did not run.
SUITES: dict[str, tuple[str, ...]] = {
    "olmix51": tuple(build_olmix_exact_tasks(include_mmlu=True)),
    "olmix47": tuple(build_olmix_exact_tasks(include_mmlu=False)),
}

# Width -> parameter label.
WIDTHS: dict[int, str] = {512: "157M", 1536: "998M", 2432: "2.9B"}
_CELL_RE = re.compile(r"-expFM_natural-(?P<budget>[0-9.]+e\+[0-9]+)-d(?P<dim>\d+)-L\d+-B\d+$")

RELEASED = "-"
REPRO = "--"
REPRO_FULL = "-."  # Nemotron-CC repro with its synthetic rephrasings
SHIPPED_DEDUP = ":"  # GC-Cascade with Atlantic-CC's shipped dedup (c075) and decon (v4)


@dataclass(frozen=True)
class Series:
    method: str
    label: str
    color: str
    marker: str
    linestyle: str


# One hue per dataset. DCLM blue and Nemotron orange follow the locked curation-plot
# convention; the five hues pass the palette validator's lightness, chroma, all-pairs CVD
# (worst dE 8.5) and normal-vision (worst dE 18.6) checks. Each dataset also has its own
# marker, and reproductions are dashed with hollow markers, so identity is never color alone.
# GC-Cascade is the full pipeline output that Atlantic-CC is released from, so it shares
# Atlantic-CC's hue and marker and is told apart by line style (paper dedup dashed, shipped dedup dotted).
DCLM, FINEWEB, FINEWEB_EDU = "#1f77b4", "#1baf7a", "#e377c2"
NEMOTRON, ATLANTIC = "#ff7f0e", "#d62728"
SERIES: tuple[Series, ...] = (
    Series("dclm_10k", "DCLM (released)", DCLM, "^", RELEASED),
    Series("dclm_repro_10k", "DCLM (repro)", DCLM, "^", REPRO),
    Series("fineweb_cc_10k", "FineWeb (released)", FINEWEB, "s", RELEASED),
    Series("fineweb_repro_10k", "FineWeb (repro)", FINEWEB, "s", REPRO),
    Series("fineweb_edu_10k", "FineWeb-Edu (released)", FINEWEB_EDU, "h", RELEASED),
    Series("fineweb_edu_repro_10k", "FineWeb-Edu (repro)", FINEWEB_EDU, "h", REPRO),
    Series("nemotron_10k", "Nemotron-CC (released)", NEMOTRON, "D", RELEASED),
    Series("nemotron_repro_org_10k", "Nemotron-CC (repro, organic only)", NEMOTRON, "D", REPRO),
    Series("nemotron_repro_full_10k", "Nemotron-CC (repro, organic + synthetic)", NEMOTRON, "D", REPRO_FULL),
    Series("atlantic_cc_10k", "Atlantic-CC (released)", ATLANTIC, "o", RELEASED),
    Series("lpv11_fastpipe_v2", "GC-Cascade (paper)", ATLANTIC, "o", REPRO),
    Series("gc_cascade_c075_10k", "GC-Cascade (shipped dedup + decon)", ATLANTIC, "o", SHIPPED_DEDUP),
)


@dataclass(frozen=True)
class Point:
    method: str
    run_name: str
    hidden_dim: int
    budget: float
    tokens: int
    bpb: float


def _tokens(method: str) -> float:
    return float(METHODS[method].d_obs_tokens)


def _results(run_name: str) -> dict | None:
    for region in BPB_REGIONS:
        path = StoragePath(f"gs://marin-{region}/{BPB_SUBPATH}/{run_name}/results.json")
        if path.exists():
            with path.open("r") as f:
                return json.load(f)
    return None


def suite_bpb(results: dict, suite: tuple[str, ...]) -> float | None:
    """Mean bpb over ``suite``, or None when any of its tasks is missing."""
    tasks = results.get("tasks") or {}
    vals = [tasks[k]["bpb"] for k in suite if k in tasks and tasks[k].get("bpb") is not None]
    if len(vals) != len(suite):
        return None
    return sum(vals) / len(vals)


def load_points(methods: tuple[str, ...], suite: tuple[str, ...]) -> list[Point]:
    """Every finished, fully evaluated canonical natural cell of ``methods``."""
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
    with ThreadPoolExecutor(16) as ex:
        loaded = dict(zip(stems, ex.map(_results, stems), strict=True))
    points = []
    for stem, method in sorted(stems.items()):
        res = loaded[stem]
        if res is None:
            continue
        bpb = suite_bpb(res, suite)
        if bpb is None:
            logger.warning("partial eval, dropped: %s", stem)
            continue
        cell = _CELL_RE.search(stem)
        if cell is None:
            raise ValueError(f"unexpected run name {stem}")
        points.append(Point(method, stem, int(cell["dim"]), float(cell["budget"]), tokens[stem], bpb))
    return points


def write_table(points: list[Point], out: Path) -> None:
    labels = {s.method: s.label for s in SERIES}
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "hidden_dim", "budget_flops", "tokens_trained", "bpb", "run_name"])
        for p in sorted(points, key=lambda p: (p.method, p.hidden_dim, p.budget)):
            w.writerow(
                [labels[p.method], p.method, p.hidden_dim, f"{p.budget:.0e}", p.tokens, f"{p.bpb:.4f}", p.run_name]
            )
    logger.info("wrote %s", out)


def token_label(n: float) -> str:
    """Axis label for a token count: 1e8 -> "100M", 1e11 -> "100B", 1e12 -> "1T"."""
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if n >= scale:
            return f"{n / scale:g}{suffix}"
    return f"{n:g}"


def _line_kwargs(s: Series) -> dict:
    if s.linestyle == REPRO_FULL:
        return dict(
            color=s.color,
            linestyle=s.linestyle,
            marker=s.marker,
            ms=6,
            lw=1.8,
            fillstyle="bottom",
            mfc=s.color,
            mfcalt="white",
            mec=s.color,
            mew=1.3,
        )
    hollow = s.linestyle in (REPRO, SHIPPED_DEDUP)
    return dict(
        color=s.color,
        linestyle=s.linestyle,
        marker=s.marker,
        ms=6,
        lw=1.8,
        mfc="white" if hollow else s.color,
        mec=s.color if hollow else "white",
        mew=1.3 if hollow else 0.8,
    )


def plot(points: list[Point], out: Path, suite_name: str) -> None:
    fig, axes = plt.subplots(1, len(WIDTHS), figsize=(4.4 * len(WIDTHS), 4.2), sharey=True)
    for ax, (dim, params) in zip(axes, WIDTHS.items(), strict=True):
        for s in SERIES:
            pts = sorted((p.tokens, p.bpb) for p in points if p.method == s.method and p.hidden_dim == dim)
            if not pts:
                continue
            xs, ys = zip(*pts, strict=True)
            ax.plot(xs, ys, **_line_kwargs(s))
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: token_label(x)))
        ax.set_title(f"{params} (d{dim})", fontsize=11)
        ax.set_xlabel("tokens trained")
        ax.grid(True, color="#e1e0d9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"OLMix-{len(SUITES[suite_name])} bpb (lower is better)")
    present = {p.method for p in points}
    handles = [
        Line2D([], [], **_line_kwargs(s), label=f"{s.label}: {_tokens(s.method) / 1e9:.1f}B tok")
        for s in SERIES
        if s.method in present
    ]
    fig.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9, handlelength=4.5
    )
    fig.suptitle("Natural-mix sweeps on the 10,364-WARC pool", fontsize=12)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    logger.info("wrote %s", out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--suite", choices=sorted(SUITES), default="olmix51", help="Task suite to average.")
    args = ap.parse_args()
    points = load_points(tuple(s.method for s in SERIES), SUITES[args.suite])
    for s in SERIES:
        logger.info("%s: %d cells", s.label, sum(p.method == s.method for p in points))
    plot(points, args.out, args.suite)
    write_table(points, args.out.with_suffix(".csv"))


if __name__ == "__main__":
    main()
