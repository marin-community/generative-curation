# Paper Fig 6 (topic_share_panel_sns) for the #2351 rerun: WebOrganizer topic-group shares per corpus from each rerun
# corpus's grid_v1 store artifact (a few KB each), rendered with the paper script's own functions (paper code
# untouched; corpora, labels, store regions and output paths are patched here, so the paper's tally cache is kept).
# Writes two variants: with and without Nemotron-CC (org).
#   uv run --no-sync --with seaborn python .cache/gc_rerun/plot_fig6_rerun.py [--refresh]
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import seaborn as sns

import experiments.scaling_law_sweeps.plot_topic_share_panel as fig6
from experiments.scaling_law_sweeps.plot_loss_vs_tokens_by_size import crop_pdf_to_ink

# Corpus key ({key}_10k_gridv1 store) -> (label, region holding the store). Every store is read in one region only.
CORPORA = {
    "dclm_repro": ("DCLM", "us-central1"),
    "nemotron_repro_full": ("Nemotron-CC", "us-central1"),
    "nemotron_repro_org": ("Nemotron-CC (org)", "us-central1"),
    "fineweb_edu_repro": ("FineWeb-Edu", "us-central1"),
    "fineweb_repro": ("FineWeb", "us-central1"),
    "resiliparse_c075": ("Resiliparse", "us-central2"),
    "gc_llm_c075": ("GC-LLM", "us-central1"),
    "gc_cascade_c075": ("GC-Cascade", "us-central1"),
}
OUT = Path("scratch/plots/topic_share_rerun")


class _StorePath:
    """Stands in for fig6.STORE_ARTIFACT: same .format(corpus=...) call, per-corpus region."""

    def format(self, corpus: str) -> str:
        return f"gs://marin-{CORPORA[corpus][1]}/datakit/store/{corpus}_10k_gridv1/.artifact.json"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig6.OUT_DIR = OUT
    fig6.TALLY_CACHE = OUT / "topic_share_tally_rerun.json"
    fig6.STORE_ARTIFACT = _StorePath()
    fig6.CORPUS_LABELS = {k: label for k, (label, _) in CORPORA.items()}
    tally = fig6.load_tally(args.refresh)

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.5)
    for suffix, drop in (("", set()), ("_no_org", {"nemotron_repro_org"})):
        fig6.CORPUS_LABELS = {k: label for k, (label, _) in CORPORA.items() if k not in drop}
        rows = fig6.group_rows(tally)
        for corpus, cols, tot in rows:
            shares = " ".join(f"{g[0].split()[0]}={100 * v / tot:.1f}%" for g, v in zip(fig6.GROUPS, cols, strict=True))
            print(f"{fig6.CORPUS_LABELS[corpus]:<18} {tot:7.1f}B  {shares}")
        fig, candidates = fig6.draw_panel(rows)
        fig6._fit_segment_labels(fig, candidates)
        stem = OUT / f"topic_share_panel_sns{suffix}"
        fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.15)
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
        crop_pdf_to_ink(stem.with_suffix(".pdf"))
        print("wrote", stem.with_suffix(".png"))
    print(json.dumps({k: round(sum(v["tokens_by_topic"]) / 1e9, 2) for k, v in tally.items() if k != "topics"}))


if __name__ == "__main__":
    main()
