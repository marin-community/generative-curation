# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Parity of the FineWeb reproduction's base processing against the released documents of the same WARCs.

For each variant and each released document (``released.py``), finds where it went in our run:
kept, removed at a named stage (datatrove's exclusion writers and ``filter_reason``), dropped by the
extractor (empty, error, or over the cap), or never yielded by the WARC reader (non-``response`` record,
payload type, or undecodable). Over released documents we kept it reports:

- text identity, with emails and IPv4 addresses masked on both sides (datatrove's ``PIIFormatter``
  regexes) because FineWeb's PII step cycled through fixed replacement values in processing order:
  exact, ours = released minus lines, released = ours minus lines, other;
- gpt2 token counts of our (pre-PII) text against the released ``token_count`` (also pre-PII);
- ``language_score`` difference where the sidecar has the document;
- extraction time, and the recall left after FineWeb's 0.1 s cutoff is applied on our hardware.

``--full`` compares every dump of the full run against all of ``fineweb_cc_10k`` (one process per dump)
and adds the deduplicated output: its document and gpt2 token totals and the released documents it kept.
Writes ``{ROOT}/compare/<output-name>.json``::

    uv run iris --cluster marin job run --region us-central2 --cpu 16 --memory 64GB \\
        --enable-extra-resources --no-wait --job-name fineweb-repro-compare -- \\
        python -m experiments.fineweb_repro.compare --variants t181 t181_asis t180 t170 t164
"""

import argparse
import gzip
import io
import json
import logging
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for
from tokenizers import Tokenizer

from experiments.fineweb_repro.base import ROOT, WARC_COUNT, dump_of, output_url, pilot_selection, warc_paths
from experiments.fineweb_repro.fineweb_runtime import VARIANTS
from experiments.fineweb_repro.released import FINEWEB_CC_DOCS

logger = logging.getLogger(__name__)

STAGES = ("1_url", "2_non_english", "3_gopher_rep", "4_gopher_qual", "5_c4", "6_fineweb_qual")
FINEWEB_TIMEOUT = 0.1
EMAIL_RE = re.compile(
    r"\b[a-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[a-z0-9!#$%&'*+/=?^_`{|}~-]+)*@(?:(?:[a-z0-9](?:[a-z0-9-]*["
    r"a-z0-9])?\.)+[a-z0-9](?:[a-z0-9-]*[a-z0-9])?|\[(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25["
    r"0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?|[a-z0-9-]*[a-z0-9]:)])"
)
IP_RE = re.compile(r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)")
READ_THREADS = 16


def mask_pii(text: str) -> str:
    return IP_RE.sub("<IP>", EMAIL_RE.sub("<EMAIL>", text))


def text_relation(ours: str, released: str) -> str:
    a, b = mask_pii(ours), mask_pii(released)
    if a == b:
        return "exact"
    lines_a, lines_b = a.split("\n"), b.split("\n")
    if _is_subsequence(lines_b, lines_a):
        return "released_is_ours_minus_lines"
    if _is_subsequence(lines_a, lines_b):
        return "ours_is_released_minus_lines"
    return "other"


def _is_subsequence(short: list[str], long: list[str]) -> bool:
    it = iter(long)
    return len(short) < len(long) and all(line in it for line in short)


def _read_jsonl(url: str) -> list[dict]:
    fs, path = filesystem_for(url)
    if not fs.exists(path):
        return []
    with fs.open(path, "rb") as raw:
        data = raw.read()
    with gzip.open(io.BytesIO(data), "rt") as f:
        return [json.loads(line) for line in f]


def _glob_jsonl(url_dir: str) -> list[dict]:
    fs, path = filesystem_for(url_dir)
    rows = []
    for p in sorted(fs.glob(f"{path}/*.jsonl.gz")):
        rows += _read_jsonl(f"gs://{p}")
    return rows


def warc_outcomes(variant: str, warc_path: str) -> dict[str, dict]:
    """Per document id: where it ended up in this variant's run of this WARC."""
    url = output_url(variant, warc_path)
    outcome: dict[str, dict] = {}
    for row in _read_jsonl(f"{url}/extraction_log.jsonl.gz"):
        outcome[row["id"]] = {"stage": f"extract_{row['outcome']}", "secs": row["secs"]}
    for stage in STAGES:
        for row in _glob_jsonl(f"{url}/removed/{stage}"):
            prior = outcome.get(row["id"], {})
            outcome[row["id"]] = {**prior, "stage": stage, "reason": row["metadata"].get("filter_reason")}
    for row in _glob_jsonl(f"{url}/output"):
        prior = outcome.get(row["id"], {})
        outcome[row["id"]] = {
            **prior,
            "stage": "kept",
            "text": row["text"],
            "language_score": row["metadata"].get("language_score"),
            "secs": row["metadata"].get("extraction_secs", prior.get("secs")),
        }
    return outcome


@dataclass
class Tally:
    """Mergeable parity counts over released documents (one dump, or a whole run)."""

    released: int = 0
    outcome: Counter = field(default_factory=Counter)
    lost_reason: Counter = field(default_factory=Counter)
    relation: Counter = field(default_factory=Counter)
    token_count: Counter = field(default_factory=Counter)
    kept_secs_ms: Counter = field(default_factory=Counter)
    lid_n: int = 0
    lid_max: float = 0.0
    lid_over: int = 0
    ours_kept: int = 0
    by_dump: dict = field(default_factory=dict)
    final_docs: int = 0
    final_tokens: int = 0
    released_in_final: int = 0

    def merge(self, other: "Tally") -> None:
        for name in ("released", "lid_n", "lid_over", "ours_kept", "final_docs", "final_tokens", "released_in_final"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        for name in ("outcome", "lost_reason", "relation", "token_count", "kept_secs_ms"):
            getattr(self, name).update(getattr(other, name))
        self.lid_max = max(self.lid_max, other.lid_max)
        self.by_dump |= other.by_dump


def tally_released(ours: dict[str, dict], released: dict[str, dict], sidecar: dict[str, float], gpt2) -> Tally:
    t = Tally(released=len(released), ours_kept=sum(1 for o in ours.values() if o["stage"] == "kept"))
    for doc_id, rel in released.items():
        mine = ours.get(doc_id)
        stage = mine["stage"] if mine else "not_read"
        t.outcome[stage] += 1
        d = t.by_dump.setdefault(rel["dump"], Counter())
        d["released"] += 1
        if stage != "kept":
            d[f"lost_{stage}"] += 1
            t.lost_reason[f"{stage}:{mine.get('reason') if mine else None}"] += 1
            continue
        d["kept"] += 1
        t.relation[text_relation(mine["text"], rel["text"])] += 1
        t.token_count["equal" if len(gpt2.encode(mine["text"]).ids) == rel["token_count"] else "differ"] += 1
        if mine.get("secs") is not None:
            t.kept_secs_ms[round(mine["secs"] * 1000)] += 1
        if doc_id in sidecar and mine.get("language_score") is not None:
            delta = abs(mine["language_score"] - sidecar[doc_id])
            t.lid_n += 1
            t.lid_max = max(t.lid_max, delta)
            t.lid_over += delta > 1e-6
    return t


def summarize(variant: str, t: Tally) -> dict:
    kept = t.outcome["kept"]
    n_secs = sum(t.kept_secs_ms.values())
    under = sum(c for ms, c in t.kept_secs_ms.items() if ms <= FINEWEB_TIMEOUT * 1000)
    median_ms = None
    if n_secs:
        running = 0
        for ms in sorted(t.kept_secs_ms):
            running += t.kept_secs_ms[ms]
            if running >= n_secs / 2:
                median_ms = ms
                break
    summary = {
        "variant": variant,
        "released_docs": t.released,
        "recall": kept / t.released if t.released else None,
        "recall_with_0.1s_cutoff": under / t.released if n_secs else None,
        "released_docs_by_outcome": dict(t.outcome.most_common()),
        "lost_released_docs_by_reason": dict(t.lost_reason.most_common()),
        "text_relation_of_kept": dict(t.relation.most_common()),
        "gpt2_token_count_of_kept": dict(t.token_count),
        "language_score_abs_delta": {"n": t.lid_n, "max": t.lid_max if t.lid_n else None, "over_1e-6": t.lid_over},
        "extraction_secs_of_kept": {
            "n": n_secs,
            "median": median_ms / 1000 if median_ms is not None else None,
            "over_0.1s": n_secs - under,
        },
        "our_kept_docs": t.ours_kept,
        "our_kept_not_released": t.ours_kept - kept,
        "by_dump": {k: dict(v) for k, v in sorted(t.by_dump.items())},
    }
    if t.final_docs:
        summary["after_dedup"] = {
            "docs": t.final_docs,
            "gpt2_tokens": t.final_tokens,
            "released_docs_kept": t.released_in_final,
            "recall": t.released_in_final / t.released if t.released else None,
        }
    return summary


def compare_variant(variant: str, warcs: list[str], released: dict[str, dict], sidecar: dict[str, float], gpt2) -> dict:
    with ThreadPoolExecutor(READ_THREADS) as pool:
        per_warc = list(pool.map(lambda w: warc_outcomes(variant, w), warcs))
    ours: dict[str, dict] = {}
    for outcome in per_warc:
        ours.update(outcome)
    return summarize(variant, tally_released(ours, released, sidecar, gpt2))


def compare_dump(variant: str, dump: str, warcs: list[str]) -> Tally:
    """Full-run parity for one dump: released fineweb_cc docs, base outcomes, and the deduplicated output."""
    released = {row["id"]: row for row in _glob_jsonl_matching(FINEWEB_CC_DOCS, f"data-{dump}-*.jsonl.gz")}
    ours: dict[str, dict] = {}
    for warc_path in warcs:
        ours.update(warc_outcomes(variant, warc_path))
    t = tally_released(ours, released, {}, Tokenizer.from_pretrained("gpt2"))
    for row in _read_jsonl(f"{ROOT}/final/{variant}/{dump}/00000.jsonl.gz"):
        t.final_docs += 1
        t.final_tokens += row["metadata"].get("token_count", 0)
        t.released_in_final += row["id"] in released
    logger.info(
        "%s: released %d, recall %.4f, final %d docs",
        dump,
        t.released,
        t.outcome["kept"] / max(t.released, 1),
        t.final_docs,
    )
    return t


def _glob_jsonl_matching(url_dir: str, pattern: str) -> list[dict]:
    fs, path = filesystem_for(url_dir)
    rows = []
    for p in sorted(fs.glob(f"{path}/{pattern}")):
        rows += _read_jsonl(f"gs://{p}")
    return rows


def compare_full(variant: str, workers: int) -> dict:
    by_dump: dict[str, list[str]] = {}
    for warc_path in warc_paths():
        by_dump.setdefault(dump_of(warc_path), []).append(warc_path)
    total = Tally()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(compare_dump, variant, d, ws): d for d, ws in sorted(by_dump.items())}
        for future in as_completed(futures):
            total.merge(future.result())
    return summarize(variant, total)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=sorted(VARIANTS))
    parser.add_argument("--limit", type=int, help="Only the first N pilot WARCs (e.g. the smoke test's).")
    parser.add_argument("--full", action="store_true", help="All 10,364 WARCs against all of fineweb_cc_10k.")
    parser.add_argument("--workers", type=int, default=8, help="--full: dumps compared in parallel processes.")
    parser.add_argument("--output-name", default="pilot_summary")
    args = parser.parse_args()

    summary: dict = {"variants": {}}
    if args.full:
        summary["warcs"] = WARC_COUNT
        for variant in args.variants:
            result = compare_full(variant, args.workers)
            summary["variants"][variant] = result
            logger.info("%s: %s", variant, json.dumps({k: v for k, v in result.items() if k != "by_dump"}))
    else:
        warcs = pilot_selection(warc_paths())[: args.limit]
        warc_set = set(warcs)
        released = {}
        for dump in sorted({dump_of(w) for w in warcs}):
            for row in _read_jsonl(f"{ROOT}/released/fineweb_cc_pilot/{dump}.jsonl.gz"):
                if row["file_path"] in warc_set:
                    released[row["id"]] = row
        fs, path = filesystem_for(f"{ROOT}/released/sidecar_pilot.parquet")
        sidecar = {}
        if fs.exists(path):
            with fs.open(path, "rb") as f:
                table = pq.read_table(f, columns=["id", "language_score"])
            sidecar = dict(zip(table.column("id").to_pylist(), table.column("language_score").to_pylist(), strict=True))
        logger.info("%d released docs over %d WARCs; sidecar %d", len(released), len(warcs), len(sidecar))
        gpt2 = Tokenizer.from_pretrained("gpt2")
        summary["warcs"] = len(warcs)
        for variant in args.variants:
            result = compare_variant(variant, warcs, released, sidecar, gpt2)
            summary["variants"][variant] = result
            logger.info("%s: %s", variant, json.dumps({k: v for k, v in result.items() if k != "by_dump"}))
    out_fs, out_path = filesystem_for(f"{ROOT}/compare/{args.output_name}.json")
    with out_fs.open(out_path, "w") as f:
        f.write(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
