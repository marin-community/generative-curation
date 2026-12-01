# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare this reproduction's extraction with the released Nemotron-CC organic documents of the same WARCs.

For each released organic record (``released.py`` output, ``nemotron_kind2 == "actual"``), joined on
WARC-Record-ID to a variant's ``docs.jsonl.gz``:

- ``missing`` records are attributed to the WARC record's ``status`` in ``records.jsonl.gz`` (not English,
  no paragraphs, undecodable, ...) or to a language-ID score under 0.3;
- matched texts are ``exact_cleaned`` (equal to ours after NVIDIA's cleaning, ``prepare.clean`` on the ftfy
  text), ``deletions`` (the release is that with spans removed, as exact-substring dedup does), or ``other``. For deletions the removed spans'
  lengths (UTF-8 bytes) are histogrammed, which bounds the substring-dedup threshold the release used.

Writes ``{ROOT}/compare/<name>.json``.
"""

import argparse
import difflib
import gzip
import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import pilot_selection, warc_key, warc_paths
from experiments.nemotron_repro.extract import ROOT
from experiments.nemotron_repro.prepare import clean
from experiments.nemotron_repro.released import read_jsonl

logger = logging.getLogger(__name__)

LANGID_CUTOFF = 0.3
MAX_ALIGN_CHARS = 200_000
SPAN_BUCKETS = (0, 25, 50, 75, 100, 150, 200, 300, 500, 1000, 10**9)


def _char_deletions(ours: str, released: str, offset: int) -> list[tuple[int, int]] | None:
    """Deleted ``[start, end)`` ranges of ``ours`` (shifted by ``offset``), or None for any other edit."""
    if len(ours) > MAX_ALIGN_CHARS:
        return None
    ranges = []
    for op, i1, i2, _j1, _j2 in difflib.SequenceMatcher(None, ours, released, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op != "delete":
            return None
        ranges.append((offset + i1, offset + i2))
    return ranges


def deleted_spans(ours: str, released: str) -> list[int] | None:
    """UTF-8 byte lengths of the maximal spans removed from ``ours`` to get ``released``, or None if it is
    not a deletions-only edit. Aligns lines first and characters only inside changed blocks, so long
    documents stay cheap; touching deletions are merged into one span."""
    a, b = ours.split("\n"), released.split("\n")
    line_starts = [0]
    for line in a:
        line_starts.append(line_starts[-1] + len(line) + 1)
    ranges: list[tuple[int, int]] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "insert":
            return None
        if op == "delete":
            # Whole lines and one adjacent newline.
            ranges.append((line_starts[i1], min(line_starts[i2], len(ours))))
            continue
        inner = _char_deletions("\n".join(a[i1:i2]), "\n".join(b[j1:j2]), line_starts[i1])
        if inner is None:
            return None
        ranges.extend(inner)
    merged: list[list[int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [len(ours[start:end].encode("utf-8")) for start, end in merged]


def span_bucket(n: int) -> str:
    for lo, hi in zip(SPAN_BUCKETS, SPAN_BUCKETS[1:], strict=False):
        if lo <= n < hi:
            return f"[{lo},{hi})"
    raise ValueError(n)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--released", required=True, help="released.py output name")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    # Records matched only by URL are other captures of the same URL (other WARCs); compare by record ID.
    released = [
        r
        for r in read_jsonl(f"{ROOT}/released/{args.released}.jsonl.gz")
        if r["nemotron_kind2"] == "actual" and r["match"] != "url"
    ]
    # The release join repeats some records verbatim; compare each (id, text) once.
    released = list({(r["nemotron_id"], r["text"]): r for r in released}.values())
    warcs = pilot_selection(warc_paths()) if args.pilot else warc_paths()
    base = f"{ROOT}/extract/{args.variant}"

    def load(w: str) -> tuple[list[dict], list[dict]]:
        key = warc_key(w)
        return read_jsonl(f"{base}/{key}/docs.jsonl.gz"), read_jsonl(f"{base}/{key}/records.jsonl.gz")

    docs: dict[str, dict] = {}
    status: dict[str, dict] = {}
    with ThreadPoolExecutor(16) as pool:
        for d, rs in pool.map(load, warcs):
            docs.update((x["warc_record_id"], x) for x in d)
            status.update((x["warc_record_id"], x) for x in rs)

    counts: Counter[str] = Counter()
    by_quality: dict[str, Counter[str]] = defaultdict(Counter)
    spans: Counter[str] = Counter()
    min_span = None
    for r in released:
        q = r["nemotron_quality"]
        doc = docs.get(r["nemotron_id"])
        if doc is None:
            row = status.get(r["nemotron_id"])
            outcome = "missing:not_a_response" if row is None else f"missing:{row['status']}"
            if row is not None and row["status"] == "extracted":
                outcome = f"missing:lid_{row['lid_language']}"
        elif doc["lid_score"] < LANGID_CUTOFF:
            outcome = "missing:lid_below_cutoff"
        elif r["text"] == clean(doc.get("text_ftfy", doc["text"])):
            outcome = "exact_cleaned"
        else:
            deleted = deleted_spans(clean(doc.get("text_ftfy", doc["text"])), r["text"])
            if deleted is None:
                outcome = "other"
            else:
                outcome = "deletions"
                for n in deleted:
                    spans[span_bucket(n)] += 1
                    min_span = n if min_span is None else min(min_span, n)
        counts[outcome] += 1
        by_quality[q][outcome] += 1

    ours_english = sum(1 for d in docs.values() if d["lid_score"] >= LANGID_CUTOFF)
    released_ids = {r["nemotron_id"] for r in released}
    summary = {
        "variant": args.variant,
        "released_organic": len(released),
        "outcomes": dict(counts.most_common()),
        "by_quality": {q: dict(c.most_common()) for q, c in sorted(by_quality.items())},
        "deleted_span_bytes": dict(sorted(spans.items(), key=lambda kv: int(kv[0][1:].split(",")[0]))),
        "min_deleted_span_bytes": min_span,
        "ours_english_docs": ours_english,
        "ours_english_in_release": sum(1 for i, d in docs.items() if d["lid_score"] >= LANGID_CUTOFF and i in released_ids),
    }
    fs, path = filesystem_for(f"{ROOT}/compare/{args.name}.json")
    with fs.open(path, "w") as f:
        f.write(json.dumps(summary, indent=1))
    logger.info("%s", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
