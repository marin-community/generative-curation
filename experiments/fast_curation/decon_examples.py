# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample removed docs per eval source under a decon rule, for the removal-examples viewer.

Re-scores docs that an earlier filter run removed (``--from-eval-set``'s ``removed_docs.parquet``)
under a candidate rule (eval set plus extra drop sets). Extra drop sets can only shrink removals,
so every doc the candidate rule removes is in that earlier list. For each eval source it keeps up
to ``PER_SOURCE`` docs the rule still removes and ``PER_SOURCE_RESCUED`` docs it no longer
removes, each with the triggering paragraph and the eval example it matched. Writes one JSON for
the viewer.
"""

import argparse
import concurrent.futures
import json
import logging
import random
from collections import defaultdict

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

import experiments.fast_curation.decon_8m as d8
from experiments.fast_curation.decon_v4 import (
    _bloom_hash,
    _iter_paragraphs,
    _load_bloom,
    _paragraph_overlap_matches_and_presence,
)

logger = logging.getLogger(__name__)

PER_SOURCE = 12
PER_SOURCE_RESCUED = 6
CANDIDATES_PER_SOURCE = 80
VAL_PREFIXES = ("paloma_", "uncheatable_", "lima")
SEED = 0


def _sources() -> list[str]:
    return [
        "benchmarks_only",
        *[f"uncheatable_{s}" for s in d8.UNCHEATABLE_SUBSETS],
        *[f"paloma_{s}" for s in d8._PALOMA_SUBSETS],
        "lima",
    ]


def _source_of(evals: list[str]) -> set[str]:
    val = {e for e in evals if e.startswith(VAL_PREFIXES)}
    return val or {"benchmarks_only"}


def _eval_files(name: str) -> list[str]:
    if name.startswith(VAL_PREFIXES):
        return [f"{d8.VAL_ROOT}/{name}/eval.parquet"]
    root = d8.EVAL_ROOTS[d8.EvalSet.FULL]
    return sorted(str(m) for m in StoragePath(f"{root}/*/{name}/*.parquet").glob())


EXCERPT_CHARS = 1500


def eval_excerpt(eval_text: str, trigger: str, matched: set[int]) -> str:
    """A window of *eval_text* centered on the first 13-gram of *trigger* that matched.

    Falls back to the start of the eval text when no matched 13-gram appears verbatim
    (whitespace differs between the two texts, for example).
    """
    tokens = trigger.split()
    n = d8.FILTER_NGRAM.ngram_length
    for i in range(max(len(tokens) - n + 1, 1)):
        gram = " ".join(tokens[i : i + n])
        if _bloom_hash(gram) not in matched:
            continue
        pos = " ".join(eval_text.split()).find(gram)
        if pos >= 0:
            flat = " ".join(eval_text.split())
            start = max(0, pos - EXCERPT_CHARS // 3)
            prefix = "…" if start else ""
            return prefix + flat[start : start + EXCERPT_CHARS] + ("…" if start + EXCERPT_CHARS < len(flat) else "")
    return eval_text[:EXCERPT_CHARS]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-eval-set", type=d8.EvalSet, default=d8.EvalSet.FULL_VAL)
    ap.add_argument("--eval-set", type=d8.EvalSet, required=True)
    ap.add_argument("--pool-drop-min-df", type=int)
    ap.add_argument("--code-drop-min-df", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    p, f = d8._paths(d8.POOL), d8._filter_paths(d8.POOL, a.from_eval_set)
    with StoragePath(f["removed"]).open("rb") as fh:
        removed = pq.read_table(fh, columns=["doc_id", "url", "source_file", "matched_evals"]).to_pylist()
    wanted_sources = set(_sources()) if a.eval_set is d8.EvalSet.FULL_VAL else {"benchmarks_only"}
    by_source = defaultdict(list)
    for r in removed:
        for s in _source_of(r["matched_evals"]) & wanted_sources:
            by_source[s].append(r)
    rng = random.Random(SEED)
    picked = {s: rng.sample(rows, min(CANDIDATES_PER_SOURCE, len(rows))) for s, rows in by_source.items()}
    want = {r["doc_id"]: r for rows in picked.values() for r in rows}

    def fetch(name: str) -> dict:
        return {
            rec[d8.ID_FIELD]: rec["text"] for rec in d8._read_jsonl(f"{p['input']}/{name}") if rec[d8.ID_FIELD] in want
        }

    texts: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(32) as ex:
        for part in ex.map(fetch, sorted({r["source_file"] for r in want.values()})):
            texts.update(part)
    logger.info("fetched %d of %d docs", len(texts), len(want))

    bf = _load_bloom(d8._bloom_path(d8.POOL, a.eval_set))
    drop = d8._drop_hashes(
        d8.POOL, a.eval_set, d8.DropSets.PER_CRAWL, pool_min_df=a.pool_drop_min_df, code_min_df=a.code_drop_min_df
    )

    def triggers(text: str, drop_hashes: frozenset[int]) -> tuple[str, list[int]]:
        best: tuple[str, list[int]] = ("", [])
        for para in _iter_paragraphs(text, d8.FILTER_NGRAM.paragraph_delimiter):
            score, hits, _, _ = _paragraph_overlap_matches_and_presence(para, bf, d8.FILTER_NGRAM, drop_hashes)
            if score >= 0.5 and len(set(hits)) >= 2 and len(set(hits)) > len(set(best[1])):
                best = (para, hits)
        return best

    old_drop = d8._drop_hashes(d8.POOL, a.from_eval_set, d8.DropSets.PER_CRAWL)
    scored = {}
    for doc_id, text in texts.items():
        still = bool(d8.removal_matches(text, bf, drop))
        para, hits = triggers(text, drop if still else old_drop)
        scored[doc_id] = (still, para, hits)

    wanted_hashes = sorted({h for _, _, hs in scored.values() for h in hs})
    eval_ids: dict[int, set[str]] = defaultdict(set)
    value_set = pa.array(wanted_hashes, pa.uint64())
    for index in (p["index"], p["val_index"]):
        with StoragePath(index).open("rb") as fh:
            for batch in pq.ParquetFile(fh).iter_batches(columns=["hash", "eval_id"], batch_size=1_000_000):
                hits = batch.filter(pc.is_in(batch.column("hash"), value_set=value_set))
                for h, e in zip(hits.column("hash").to_pylist(), hits.column("eval_id").to_pylist(), strict=True):
                    eval_ids[h].add(e)

    eval_cache: dict[str, dict[str, str]] = {}

    def eval_text(eval_id: str) -> str | None:
        name = d8.eval_name(eval_id)
        if name not in eval_cache:
            rows: dict[str, str] = {}
            for path in _eval_files(name):
                with StoragePath(path).open("rb") as fh:
                    t = pq.read_table(fh, columns=["id", "text"])
                rows.update(zip(t.column("id").to_pylist(), t.column("text").to_pylist(), strict=True))
            eval_cache[name] = rows
        return eval_cache[name].get(eval_id)

    def item(r: dict) -> dict:
        _, para, hits = scored[r["doc_id"]]
        ids = sorted({e for h in hits for e in eval_ids.get(h, ())})
        return {
            "url": r["url"],
            "matched_evals": r["matched_evals"],
            "chars": len(texts[r["doc_id"]]),
            "trigger": para[:1800],
            "matched_eval_ids": ids[:5],
            "matched_eval_text": eval_excerpt(eval_text(ids[0]) or "", para, set(hits)) if ids else None,
        }

    result = {"rule": vars(a) | {"eval_set": str(a.eval_set), "from_eval_set": str(a.from_eval_set)}, "sources": {}}
    for source in _sources():
        rows = [r for r in picked.get(source, []) if r["doc_id"] in scored]
        kept_removed = [r for r in rows if scored[r["doc_id"]][0]]
        rescued = [r for r in rows if not scored[r["doc_id"]][0]]
        result["sources"][source] = {
            "pool_docs_removed_before": len(by_source.get(source, [])),
            "sampled": len(rows),
            "still_removed_share": len(kept_removed) / max(len(rows), 1),
            "still_removed": [item(r) for r in kept_removed[:PER_SOURCE]],
            "rescued": [item(r) for r in rescued[:PER_SOURCE_RESCUED]],
        }
    with StoragePath(a.out).open("w") as fh:
        json.dump(result, fh)
    logger.info("wrote %s", a.out)


if __name__ == "__main__":
    main()
