# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paper figure: Sankey diagram of how Atlantic-CC v1.0 was built from Common Crawl HTML pages.

The flow follows the document counts of the as-run pipeline (spec ``lpv11_fastpipe_v2_1_fused``):

1. Extraction (resiliparse-rs) and the three-stage classifier cascade: fastText gate, pooled
   transformer (confident accepts skip straight to the kept set, the uncertain band goes on),
   ModernBERT (Ettin-68M) on the band.
2. Global deduplication: exact duplicates, then MinHash components resolved by the c075 rule.
3. Decontamination: documents with 13-gram eval overlap are moved to ``contaminated-*`` files.

Counts are the frozen v1.0 totals: the per-WARC catalog (``v1.0.input.warc_catalog.parquet``,
Atlantic-CC ``docs/worklist.md``), the dedup run (``docs/dedup.md``) and the decon run
(``docs/decon.md``). The first 99,638 WARCs (shards 0-403) ran a two-phase build that did not record
phase-A counters, so their HTML-page and extraction-drop counts are imputed from their fastText
survivors at the ratio of the other 8,482,477 WARCs (1.2% of all pages). Percentages are of all
HTML pages read.

    uv run python -m experiments.fast_curation.plot_atlantic_cc_sankey
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from experiments.scaling_law_sweeps.plot_loss_vs_tokens_by_size import PAPER_RCPARAMS, crop_pdf_to_ink

logger = logging.getLogger(__name__)

OUT_DIR = Path("scratch/plots/olmo_bpb_10k/paper")
FIG_STEM = "atlantic_cc_sankey"

# --- Frozen v1.0 counts (documents). -------------------------------------------------------------
WARCS = 8_582_115
# Catalog sums over the 8,482,477 WARCs with phase-A counters.
HTML_PAGES_KNOWN = 322_798_446_328
PREFILTER_DROPPED_KNOWN = 1_538_604_933
EXTRACT_EMPTY_KNOWN = 5_955_413_543
EXTRACT_CRASHED_KNOWN = 216_793
PRESURVIVORS_KNOWN = 182_390_930_297
# Catalog sums over all 8,582,115 WARCs.
PRESURVIVORS = 184_628_377_721
POOLED_ACCEPTS = 33_804_891_712
BAND = 63_789_101_516
CASCADE_KEPT = 61_211_321_797
# Dedup read 37 fewer rows than the catalog's n_kept (docs/worklist.md); the difference is invisible.
DEDUP_INPUT = 61_211_321_760
EXACT_DUPLICATES = 39_375_554_171
FUZZY_REMOVED = 11_884_000_504
DEDUP_KEPT = 9_951_767_085
CONTAMINATED = 1_349_408
RELEASED = 9_950_417_677
RELEASED_TOKENS_T = 17.1

# --- Palette (dataviz default ramps; validated adjacent order violet, aqua, blue, orange). ----------
SOURCE_COLOR = "#6250d6"
CASCADE_COLOR = "#1baf7a"
DEDUP_COLOR = "#2a78d6"
DECON_COLOR = "#eb6834"
# Darker steps of the same hues for header text (>= 4.5:1 on white).
CASCADE_TEXT = "#0d7a52"
DEDUP_TEXT = "#1f5fae"
DECON_TEXT = "#b9481a"
SINK_COLOR = "#bdbcb8"
SINK_TEXT = "#6f6e6a"
INK = "#2b2b29"

RIBBON_ALPHA = 0.42
REMOVED_ALPHA = 0.30
NODE_W = 1.6
SOURCE_W = 3.2
# Smallest drawn ribbon height; decon's 0.0004% would otherwise vanish.
MIN_VISIBLE = 0.6


@dataclass(frozen=True)
class Funnel:
    """Document counts at every edge of the diagram."""

    html_pages: float
    extraction_dropped: float
    fasttext_dropped: float
    presurvivors: float
    pooled_accepts: float
    band: float
    pooled_dropped: float
    modernbert_kept: float
    modernbert_dropped: float
    cascade_kept: float
    exact_duplicates: float
    fuzzy_removed: float
    dedup_kept: float
    contaminated: float
    released: float

    def pct(self, count: float) -> float:
        return 100.0 * count / self.html_pages


def atlantic_funnel() -> Funnel:
    """Funnel counts, imputing phase-A counters for the WARCs that lack them."""
    scale = PRESURVIVORS / PRESURVIVORS_KNOWN
    html_pages = HTML_PAGES_KNOWN * scale
    extraction_dropped = (PREFILTER_DROPPED_KNOWN + EXTRACT_EMPTY_KNOWN + EXTRACT_CRASHED_KNOWN) * scale
    fasttext_dropped = html_pages - extraction_dropped - PRESURVIVORS
    modernbert_kept = CASCADE_KEPT - POOLED_ACCEPTS
    assert DEDUP_INPUT - EXACT_DUPLICATES - FUZZY_REMOVED == DEDUP_KEPT
    assert DEDUP_KEPT - CONTAMINATED == RELEASED
    return Funnel(
        html_pages=html_pages,
        extraction_dropped=extraction_dropped,
        fasttext_dropped=fasttext_dropped,
        presurvivors=PRESURVIVORS,
        pooled_accepts=POOLED_ACCEPTS,
        band=BAND,
        pooled_dropped=PRESURVIVORS - POOLED_ACCEPTS - BAND,
        modernbert_kept=modernbert_kept,
        modernbert_dropped=BAND - modernbert_kept,
        cascade_kept=CASCADE_KEPT,
        exact_duplicates=EXACT_DUPLICATES,
        fuzzy_removed=FUZZY_REMOVED,
        dedup_kept=DEDUP_KEPT,
        contaminated=CONTAMINATED,
        released=RELEASED,
    )


def fmt_pct(p: float) -> str:
    return f"{p:.1f}%" if p >= 1 else f"{p:.1g}%"


def fmt_count(n: float) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.3g}B"
    return f"{n / 1e6:.2f}M"


def _tint(color: str, amount: float) -> np.ndarray:
    """Blend `color` toward white by `amount` (0 = color, 1 = white)."""
    rgb = np.array(to_rgb(color))
    return rgb + (1.0 - rgb) * amount


@dataclass(frozen=True)
class Band:
    """A vertical slice of a node: x is the node's left edge, [top, bottom] in data units (y grows downward)."""

    x: float
    top: float
    bottom: float


def ribbon(ax, src: Band, src_w: float, dst: Band, c0: np.ndarray, c1: np.ndarray, alpha: float) -> None:
    """Draw a cubic-Bezier ribbon from the right edge of `src` to the left edge of `dst` with a horizontal gradient."""
    x0 = src.x + src_w
    x1 = dst.x
    xm = (x0 + x1) / 2
    verts = [
        (x0, src.top),
        (xm, src.top),
        (xm, dst.top),
        (x1, dst.top),
        (x1, dst.bottom),
        (xm, dst.bottom),
        (xm, src.bottom),
        (x0, src.bottom),
        (x0, src.top),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(MplPath(verts, codes), facecolor="none", edgecolor="none")
    ax.add_patch(patch)
    g = np.linspace(0.0, 1.0, 256)[:, None]
    rgba = np.concatenate([(1 - g) * c0 + g * c1, np.full_like(g, alpha)], axis=1)
    y_lo = min(src.top, dst.top)
    y_hi = max(src.bottom, dst.bottom)
    im = ax.imshow(
        rgba[None, :, :],
        extent=(x0, x1, y_hi, y_lo),
        aspect="auto",
        interpolation="bilinear",
        zorder=1,
    )
    im.set_clip_path(patch)


def node(ax, band: Band, width: float, color: str) -> None:
    ax.add_patch(
        Rectangle((band.x, band.top), width, band.bottom - band.top, facecolor=color, edgecolor="none", zorder=3)
    )


def stack(x: float, top: float, heights: list[float]) -> list[Band]:
    """Split a node into consecutive vertical bands of the given heights, top to bottom."""
    bands = []
    y = top
    for h in heights:
        bands.append(Band(x, y, y + h))
        y += h
    return bands


def pill(ax, x: float, y: float, text: str, color: str, size: float, ha: str = "center") -> None:
    """A big main-path percentage on a rounded light badge, like DCLM's figure."""
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=size,
        fontweight="bold",
        color=color,
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.6", facecolor="white", edgecolor="none", alpha=0.65),
    )


def draw(f: Funnel) -> plt.Figure:
    p = f.pct
    fig, ax = plt.subplots(figsize=(19, 8.2))

    src_c = _tint(SOURCE_COLOR, 0.55)
    casc_c = _tint(CASCADE_COLOR, 0.45)
    dedup_c = _tint(DEDUP_COLOR, 0.45)
    decon_c = _tint(DECON_COLOR, 0.35)
    gray = _tint(SINK_COLOR, 0.2)

    # Column positions (left edges).
    x_src, x_ft, x_mb, x_kept, x_dedup, x_final = 0.0, 20.0, 39.0, 56.0, 79.0, 99.0

    # Source: top to bottom = fastText pass, fastText reject, extraction drop.
    s_pass, s_ft_drop, s_ext_drop = stack(
        x_src, 0.0, [p(f.presurvivors), p(f.fasttext_dropped), p(f.extraction_dropped)]
    )
    node(ax, Band(x_src, 0.0, s_ext_drop.bottom), SOURCE_W, SOURCE_COLOR)

    # fastText survivors node, split by the pooled transformer: accept, band, reject.
    ft_accept, ft_band, ft_reject = stack(x_ft, 0.0, [p(f.pooled_accepts), p(f.band), p(f.pooled_dropped)])
    node(ax, Band(x_ft, 0.0, ft_reject.bottom), NODE_W, CASCADE_COLOR)

    # ModernBERT node sits below the skip ribbon.
    mb_top = ft_accept.bottom + 9.0
    mb_keep, mb_reject = stack(x_mb, mb_top, [p(f.modernbert_kept), p(f.modernbert_dropped)])
    node(ax, Band(x_mb, mb_top, mb_reject.bottom), NODE_W, CASCADE_COLOR)

    # Kept-by-cascade node: pooled accepts on top, ModernBERT keeps below. Split by dedup into
    # survivors, fuzzy removals, exact duplicates (exact runs first, so it peels off lowest).
    k_from_pooled, k_from_mb = stack(x_kept, 0.0, [p(f.pooled_accepts), p(f.modernbert_kept)])
    k_surv, k_fuzzy, k_exact = stack(x_kept, 0.0, [p(f.dedup_kept), p(f.fuzzy_removed), p(f.exact_duplicates)])
    node(ax, Band(x_kept, 0.0, k_from_mb.bottom), NODE_W, CASCADE_COLOR)

    # Deduplicated node, split by decon.
    d_clean, d_contam = stack(x_dedup, 0.0, [p(f.released), max(p(f.contaminated), MIN_VISIBLE)])
    node(ax, Band(x_dedup, 0.0, d_clean.bottom), NODE_W, DEDUP_COLOR)

    final = Band(x_final, 0.0, p(f.released))
    node(ax, final, NODE_W, DECON_COLOR)

    # --- Main path ribbons. ----------------------------------------------------------------------
    ribbon(ax, s_pass, SOURCE_W, Band(x_ft, 0.0, s_pass.bottom), src_c, casc_c, RIBBON_ALPHA)
    ribbon(ax, ft_accept, NODE_W, Band(x_kept, k_from_pooled.top, k_from_pooled.bottom), casc_c, casc_c, 0.62)
    ribbon(ax, ft_band, NODE_W, Band(x_mb, mb_top, mb_reject.bottom), casc_c, casc_c, RIBBON_ALPHA)
    ribbon(ax, mb_keep, NODE_W, Band(x_kept, k_from_mb.top, k_from_mb.bottom), casc_c, casc_c, RIBBON_ALPHA)
    ribbon(ax, k_surv, NODE_W, Band(x_dedup, 0.0, d_clean.bottom), casc_c, dedup_c, RIBBON_ALPHA + 0.1)
    ribbon(ax, d_clean, NODE_W, final, dedup_c, decon_c, RIBBON_ALPHA + 0.15)

    # --- Removed ribbons into gray sinks. ------------------------------------------------------------
    sinks: list[tuple[Band, Band, float, np.ndarray, str, float, float]] = []

    def removed(src: Band, src_w: float, sink_x: float, sink_top: float, c0, label: str, count: float) -> Band:
        h = max(src.bottom - src.top, MIN_VISIBLE)
        sink = Band(sink_x, sink_top, sink_top + h)
        alpha = 0.7 if h > src.bottom - src.top else REMOVED_ALPHA
        ribbon(ax, Band(src.x, src.top, src.top + h), src_w, sink, c0, gray, alpha)
        ax.add_patch(Rectangle((sink.x, sink.top), NODE_W, h, facecolor=SINK_COLOR, edgecolor="none", zorder=3))
        sinks.append((src, sink, src_w, c0, label, count, h))
        return sink

    removed(s_ext_drop, SOURCE_W, 11.0, 111.0, src_c, "Extraction\n(no text / prefiltered)", f.extraction_dropped)
    removed(s_ft_drop, SOURCE_W, 17.0, 66.0, src_c, "fastText reject", f.fasttext_dropped)
    removed(ft_reject, NODE_W, 34.0, 51.0, casc_c, "Pooled transformer\nreject", f.pooled_dropped)
    removed(mb_reject, NODE_W, 52.0, 42.0, casc_c, "ModernBERT reject", f.modernbert_dropped)
    removed(k_exact, NODE_W, 70.0, 25.0, casc_c, "Exact duplicates", f.exact_duplicates)
    removed(k_fuzzy, NODE_W, 66.5, 10.0, casc_c, "Fuzzy duplicates\n(MinHash + c075)", f.fuzzy_removed)
    removed(
        d_contam,
        NODE_W,
        95.5,
        22.0,
        dedup_c,
        f"Eval contamination\n({fmt_count(f.contaminated)} docs, {fmt_pct(p(f.contaminated))})",
        f.contaminated,
    )

    for src, sink, src_w, _c0, label, count, h in sinks:
        tiny = p(count) < MIN_VISIBLE
        ax.text(
            sink.x + NODE_W + 0.6,
            sink.top + h / 2,
            label,
            ha="left",
            va="center",
            fontsize=15,
            fontweight="bold",
            color=SINK_TEXT,
            linespacing=1.0,
            zorder=6,
        )
        if tiny:
            continue
        # Percentage at the start of the removed flow (DCLM style); tiny flows carry it in the sink label.
        ax.text(
            src.x + src_w + 0.4,
            src.top + h / 2 if h >= 6 else src.top + 2.2,
            fmt_pct(p(count)),
            ha="left",
            va="center",
            fontsize=14,
            fontweight="bold",
            color=SINK_TEXT,
            zorder=6,
        )

    # --- Main-path labels. ---------------------------------------------------------------------------
    pill(ax, 9.0, s_pass.top + 9, fmt_pct(p(f.presurvivors)), CASCADE_TEXT, 26)
    pill(ax, 28.0, ft_accept.top + ft_accept.bottom / 2, fmt_pct(p(f.pooled_accepts)), CASCADE_TEXT, 21)
    ax.text(
        33.0,
        ft_accept.top + ft_accept.bottom / 2,
        "bypasses ModernBERT",
        ha="left",
        va="center",
        fontsize=14,
        fontstyle="italic",
        color=CASCADE_TEXT,
        zorder=6,
    )
    pill(ax, 26.0, (ft_band.top + ft_band.bottom) / 2 + 3.0, fmt_pct(p(f.band)), CASCADE_TEXT, 19)
    ax.text(
        26.0,
        (ft_band.top + ft_band.bottom) / 2 + 8.0,
        "uncertain band",
        ha="center",
        va="center",
        fontsize=14,
        fontstyle="italic",
        color=CASCADE_TEXT,
        zorder=6,
    )
    pill(ax, 49.0, (mb_keep.top + mb_keep.bottom) / 2 - 2.5, fmt_pct(p(f.modernbert_kept)), CASCADE_TEXT, 17)
    pill(ax, x_kept + NODE_W / 2, -3.0, fmt_pct(p(f.cascade_kept)), CASCADE_TEXT, 19)
    pill(ax, (x_kept + x_dedup + NODE_W) / 2, -3.0, fmt_pct(p(f.dedup_kept)), DEDUP_TEXT, 19)

    # Source label inside the bar.
    ax.text(
        x_src + SOURCE_W / 2,
        s_ext_drop.bottom / 2,
        f"Common Crawl ({fmt_count(f.html_pages)} HTML pages)",
        rotation=90,
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="white",
        zorder=6,
    )

    # Classifier stage names, next to where each one decides.
    stage = dict(fontsize=15, fontweight="bold", color=CASCADE_TEXT, zorder=6)
    ax.text(x_src + SOURCE_W + 0.4, -2.6, "fastText", ha="left", va="center", **stage)
    ax.text(x_ft + NODE_W + 0.4, -2.6, "Pooled transformer", ha="left", va="center", **stage)
    ax.text(x_mb + NODE_W / 2, mb_reject.bottom + 2.4, "ModernBERT", ha="center", va="center", **stage)

    # Final framed label.
    label_x = x_final + NODE_W + 1.2
    box_w = 14.5
    ax.add_patch(
        FancyBboxPatch(
            (label_x, -3.4),
            box_w,
            17.4,
            boxstyle="round,pad=0.2,rounding_size=0.4",
            facecolor="white",
            edgecolor=DECON_COLOR,
            linewidth=2.5,
            zorder=5,
        )
    )
    ax.text(
        label_x + box_w / 2,
        1.2,
        "Atlantic-CC",
        ha="center",
        va="center",
        fontsize=21,
        fontweight="bold",
        color=DECON_TEXT,
        zorder=6,
    )
    ax.text(
        label_x + box_w / 2,
        9.2,
        f"{fmt_count(f.released)} docs\n{RELEASED_TOKENS_T:.1f}T tokens",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=INK,
        linespacing=1.15,
        zorder=6,
    )

    # Phase headers.
    header = dict(fontsize=23, fontweight="bold", ha="center", va="center", zorder=6)
    ax.text((x_src + x_kept) / 2, -11.0, "Model-based filtering (3-stage cascade)", color=CASCADE_TEXT, **header)
    ax.text((x_kept + x_dedup + NODE_W) / 2, -11.0, "Deduplication", color=DEDUP_TEXT, **header)
    ax.text((x_dedup + x_final + NODE_W) / 2 + 2.0, -11.0, "Decontamination", color=DECON_TEXT, **header)

    ax.set_xlim(-0.5, 118.5)
    ax.set_ylim(118.0, -15.0)
    ax.axis("off")
    return fig


def funnel_table(f: Funnel) -> str:
    rows = [
        ("HTML pages read", f.html_pages),
        ("  extraction dropped", f.extraction_dropped),
        ("  fastText reject", f.fasttext_dropped),
        ("fastText survivors", f.presurvivors),
        ("  pooled accept (skip ModernBERT)", f.pooled_accepts),
        ("  pooled band -> ModernBERT", f.band),
        ("  pooled reject", f.pooled_dropped),
        ("  ModernBERT keep", f.modernbert_kept),
        ("  ModernBERT reject", f.modernbert_dropped),
        ("kept by cascade", f.cascade_kept),
        ("  exact duplicates", f.exact_duplicates),
        ("  fuzzy duplicates (c075)", f.fuzzy_removed),
        ("after dedup", f.dedup_kept),
        ("  eval contaminated", f.contaminated),
        ("Atlantic-CC v1.0 (clean)", f.released),
    ]
    return "\n".join(f"{name:36s} {count:>18,.0f}  {f.pct(count):9.4f}%" for name, count in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    f = atlantic_funnel()
    logger.info("%s", funnel_table(f))
    with plt.rc_context(PAPER_RCPARAMS):
        fig = draw(f)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        pdf = args.out_dir / f"{FIG_STEM}.pdf"
        fig.savefig(pdf, bbox_inches="tight", pad_inches=0.0, dpi=300)
        fig.savefig(args.out_dir / f"{FIG_STEM}.png", bbox_inches="tight", pad_inches=0.05, dpi=300)
        plt.close(fig)
    crop_pdf_to_ink(pdf)
    logger.info("wrote %s and %s", pdf, pdf.with_suffix(".png"))


if __name__ == "__main__":
    main()
