# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the DCLM-Baseline 400M-1x reproduction with ``dclm_10k`` at every stage.

``dclm_10k`` is the released DCLM-Baseline-1.0 restricted to the 400M-1x WARCs. For each of its documents
this finds the stage of our run that dropped it (no DCLM-Pool file, heuristics, BFF, fastText) or confirms
it was kept, and for kept documents whether the text is identical. For each document we keep that
``dclm_10k`` lacks, it records whether the same URL is in ``dclm_10k`` under another record (the release
kept a different copy). Token counts use one llama3 tokenizer call path (no special tokens) for every
corpus, so they compare directly; the Levanter cache stats of both corpora are reported alongside. It
also sums DCLM's per-file stats into a step-by-step funnel.

Writes ``{ROOT}/compare/summary.json``::

    uv run iris --cluster marin job run --tpu v4-8 --preemptible --region us-central2 \\
        --enable-extra-resources --cpu 200 --memory 360GB --disk 80GB --max-retries 3 --no-wait \\
        --job-name dclm-repro-compare -e HF_TOKEN "$HF_TOKEN" -- \\
        python -m experiments.dclm_repro.compare --cache gs://marin-us-central2/tokenized/<repro cache>
"""

import argparse
import gzip
import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from rigging.filesystem.buckets import filesystem_for

from experiments.dclm_repro.parity import DCLM_10K, DCLM_10K_SHARDS, bare_uuid, lines_removed_only
from experiments.dclm_repro.stage import ROOT
from experiments.fast_curation.subset_release_to_warcs import _count_tokens, _load_tokenizer, _stage_tokenizer
from experiments.fast_curation.tokenize_lpv11 import LLAMA3_TOKENIZER

logger = logging.getLogger(__name__)

DCLM_10K_CACHE_STATS = "gs://marin-us-central2/tokenized/dclm_400m_1x_10k_dclm-3df0ba/train/.stats.json"
STAGE_ROOTS = {
    "heuristics": f"{ROOT}/heuristics",
    "bff": f"{ROOT}/bff",
    "quality": f"{ROOT}/quality",
    "quality_nodedup": f"{ROOT}/quality_nodedup",
}
TOKENIZE_BATCH = 512


@dataclass(frozen=True)
class Doc:
    id: str
    url: str
    text: str
    tokens: int


def _list(url: str) -> list[str]:
    fs, path = filesystem_for(url)
    return sorted(fs.find(path))


def _open_lines(path: str):
    fs, _ = filesystem_for("gs://marin-us-central2")
    return gzip.open(fs.open(path, "rb"), "rt")


def _tokens(texts: list[str]) -> list[int]:
    counts = []
    for start in range(0, len(texts), TOKENIZE_BATCH):
        counts += _count_tokens(texts[start : start + TOKENIZE_BATCH])
    return counts


def _ids_and_chars(path: str) -> list[tuple[str, int]]:
    with _open_lines(path) as lines:
        return [(bare_uuid(page["metadata"]["WARC-Record-ID"]), len(page["text"])) for page in map(json.loads, lines)]


def _pool_docs(path: str) -> list[Doc]:
    """Documents of one of our output files, with llama3 token counts."""
    with _open_lines(path) as lines:
        pages = [json.loads(line) for line in lines]
    counts = _tokens([page["text"] for page in pages])
    return [
        Doc(bare_uuid(page["metadata"]["WARC-Record-ID"]), page["url"], page["text"], n)
        for page, n in zip(pages, counts, strict=True)
    ]


def _pool_totals(path: str) -> tuple[int, int, int]:
    """Docs, chars, and llama3 tokens of one of our output files."""
    docs = _pool_docs(path)
    return len(docs), sum(len(d.text) for d in docs), sum(d.tokens for d in docs)


def _dclm_10k_docs(shard: int) -> list[Doc]:
    with _open_lines(f"{DCLM_10K}/data-{shard:05d}-of-{DCLM_10K_SHARDS:05d}.jsonl.gz") as lines:
        records = [json.loads(line) for line in lines]
    counts = _tokens([r["text"] for r in records])
    return [Doc(r["warc_record_id"], r["url"], r["text"], n) for r, n in zip(records, counts, strict=True)]


_released_ids: frozenset[str] = frozenset()


def _init_released_ids(ids: frozenset[str]) -> None:
    global _released_ids
    _released_ids = ids


def _released_ids_in(path: str) -> tuple[int, list[str]]:
    """Number of input records in a pool file, and those that are dclm_10k documents."""
    with _open_lines(path) as lines:
        ids = [bare_uuid(line.strip()) for line in lines]
    return len(ids), [i for i in ids if i in _released_ids]


def _stats(path: str) -> list[dict]:
    fs, _ = filesystem_for("gs://marin-us-central2")
    with fs.open(path, "r") as lines:
        return [json.loads(line) for line in lines]


def funnel(stats_files: list[list[dict]]) -> list[dict]:
    """Pages in/out per DCLM step position, summed over files."""
    totals: dict[str, Counter] = defaultdict(Counter)
    for steps in stats_files:
        for position, step in enumerate(s for s in steps if "pages_in" in s):
            key = f"{position:02d}:{step['name']}"
            totals[key]["pages_in"] += step["pages_in"]
            totals[key]["pages_out"] += step["pages_out"]
    return [{"step": key.split(":", 1)[1], **totals[key]} for key in sorted(totals)]


def _read_json(url: str) -> dict:
    fs, path = filesystem_for(url)
    with fs.open(path, "r") as f:
        return json.load(f)


def totals(docs) -> dict:
    docs = list(docs)
    return {"docs": len(docs), "chars": sum(len(d.text) for d in docs), "llama3_tokens": sum(d.tokens for d in docs)}


def text_relation(ours: str, released: str) -> str:
    if ours == released:
        return "equal"
    if lines_removed_only(ours, released):
        return "released_is_ours_minus_lines"
    if lines_removed_only(released, ours):
        return "ours_is_released_minus_lines"
    return "other"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", required=True, help="Levanter cache of the reproduction (has train/.stats.json).")
    parser.add_argument("--workers", type=int, default=128)
    args = parser.parse_args()

    tokenizer_dir = _stage_tokenizer(LLAMA3_TOKENIZER)
    with ProcessPoolExecutor(args.workers, initializer=_load_tokenizer, initargs=(tokenizer_dir,)) as pool:
        released = {d.id: d for docs in pool.map(_dclm_10k_docs, range(DCLM_10K_SHARDS)) for d in docs}
        logger.info("dclm_10k: %d docs", len(released))
        final = [d for docs in pool.map(_pool_docs, _list(f"{STAGE_ROOTS['quality']}/processed_data")) for d in docs]
        nodedup_files = list(pool.map(_pool_totals, _list(f"{STAGE_ROOTS['quality_nodedup']}/processed_data")))
        nodedup = dict(zip(("docs", "chars", "llama3_tokens"), map(sum, zip(*nodedup_files, strict=True)), strict=True))
        logger.info("reproduction: %d docs; no-dedup variant: %d docs", len(final), nodedup["docs"])

    record_id_files = _list(f"{STAGE_ROOTS['heuristics']}/record_ids")
    in_pool = set()
    input_records = 0
    with ProcessPoolExecutor(args.workers, initializer=_init_released_ids, initargs=(frozenset(released),)) as pool:
        for count, ids in pool.map(_released_ids_in, record_id_files, chunksize=8):
            input_records += count
            in_pool.update(ids)
    logger.info("%d pool records; %d dclm_10k docs come from DCLM-Pool files", input_records, len(in_pool))

    with ProcessPoolExecutor(args.workers) as pool:
        survivors, chars = {}, {}
        for stage in ("heuristics", "bff"):
            pairs = [p for chunk in pool.map(_ids_and_chars, _list(f"{STAGE_ROOTS[stage]}/processed_data"), chunksize=8) for p in chunk]
            survivors[stage] = {i for i, _ in pairs}
            chars[stage] = sum(c for _, c in pairs)
            logger.info("%s: %d docs", stage, len(survivors[stage]))
        funnels = {
            stage: funnel(list(pool.map(_stats, _list(f"{STAGE_ROOTS[stage]}/stats"), chunksize=16)))
            for stage in ("heuristics", "quality", "quality_nodedup")
        }

    ours = {d.id: d for d in final}
    fates = Counter()
    for record_id in released:
        if record_id not in in_pool:
            fates["no_dclm_pool_file"] += 1
        elif record_id not in survivors["heuristics"]:
            fates["dropped_by_heuristics"] += 1
        elif record_id not in survivors["bff"]:
            fates["dropped_by_bff"] += 1
        elif record_id not in ours:
            fates["dropped_by_quality"] += 1
        else:
            fates["kept"] += 1

    shared = [i for i in released if i in ours]
    released_urls = {d.url for d in released.values()}
    reproduction_only = [d for d in final if d.id not in released]
    summary = {
        "dclm_10k": totals(released.values()) | {"levanter_cache_stats": _read_json(DCLM_10K_CACHE_STATS)},
        "reproduction": totals(final) | {"levanter_cache_stats": _read_json(f"{args.cache}/train/.stats.json")},
        "reproduction_no_dedup": nodedup,
        "shared_docs": {
            "reproduction_side": totals(ours[i] for i in shared),
            "dclm_10k_side": totals(released[i] for i in shared),
            "text_relation": dict(Counter(text_relation(ours[i].text, released[i].text) for i in shared)),
        },
        "dclm_10k_only": totals(released[i] for i in released if i not in ours),
        "dclm_10k_fates": dict(fates),
        "reproduction_only": totals(reproduction_only)
        | {"url_in_dclm_10k": sum(d.url in released_urls for d in reproduction_only)},
        "pool_input_records": input_records,
        "stage_docs": {stage: len(ids) for stage, ids in survivors.items()},
        "stage_chars": chars,
        "funnels": funnels,
    }
    fs, path = filesystem_for(f"{ROOT}/compare/summary.json")
    with fs.open(path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Summary: %s", json.dumps({k: v for k, v in summary.items() if k != "funnels"}, indent=2))


if __name__ == "__main__":
    main()
