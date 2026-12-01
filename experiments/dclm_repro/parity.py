# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check stage-1 output of the DCLM-Baseline 400M-1x reproduction against ``dclm_10k``.

``dclm_10k`` is the released DCLM-Baseline-1.0 restricted to the 400M-1x WARCs, so each of its documents
passed DCLM's heuristics, BFF dedup, and fastText filter. For the pool files stage 1 has finished, this
measures whether our heuristics reproduce DCLM's on those documents:

- recall: share of ``dclm_10k`` docs from these files that survive our heuristics (expect ~100%);
- text: released text equals ours, or equals ours with whole lines removed (BFF paragraph removal);
- language-ID score: ours vs the released ``dclm_language_score`` (same model and text, so equal);
- quality score: DCLM's own enricher on released text vs the released ``dclm_fasttext_score``, and on
  our text for the same documents.

Writes ``{ROOT}/parity/<name>.json``::

    uv run iris --cluster marin job run --tpu v4-8 --preemptible --region us-central2 \\
        --enable-extra-resources --cpu 200 --memory 360GB --disk 80GB --no-wait \\
        --job-name dclm-repro-parity-pilot -- \\
        python -m experiments.dclm_repro.parity --name pilot --sample 40
"""

import argparse
import difflib
import gzip
import json
import logging
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from experiments.dclm_repro.dclm_runtime import (
    LID_MODEL,
    QUALITY_MODEL,
    QUALITY_SCORE_KEY,
    QUALITY_SCORE_YAML,
    DclmRuntime,
    provision,
)
from experiments.dclm_repro.heuristics import HEURISTICS, select_relpaths
from experiments.dclm_repro.stage import ROOT

logger = logging.getLogger(__name__)

DCLM_10K = "gs://marin-us-central2/filtered/dclm_400m_1x_10k_dclm_resharded-1fe977"
DCLM_10K_SHARDS = 100
LID_KEY = "language_id_whole_page_fasttext"
SCORE_TOLERANCE = 1e-6
QUALITY_THRESHOLD = 0.018112
MISS_EXAMPLES = 50
TEXT_EXAMPLES = 25
DIFF_LINES = 12

_wanted_ids: frozenset[str] = frozenset()


def bare_uuid(record_id: str) -> str:
    return record_id.removeprefix("<urn:uuid:").removesuffix(">")


def _read_jsonl_gz(url: str) -> list[dict]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as raw, gzip.open(raw, "rt") as lines:
        return [json.loads(line) for line in lines]


def _read_record_ids(relpath: str) -> list[str]:
    fs, path = filesystem_for(HEURISTICS.record_ids_url(relpath))
    with fs.open(path, "rb") as raw, gzip.open(raw, "rt") as lines:
        return [bare_uuid(line.strip()) for line in lines]


def _init_scan(ids: frozenset[str]) -> None:
    global _wanted_ids
    _wanted_ids = ids


def _scan_dclm_10k_shard(shard: int) -> list[dict]:
    url = f"{DCLM_10K}/data-{shard:05d}-of-{DCLM_10K_SHARDS:05d}.jsonl.gz"
    return [doc for doc in _read_jsonl_gz(url) if doc["warc_record_id"] in _wanted_ids]


def lines_removed_only(ours: str, released: str) -> bool:
    """True if ``released`` is ``ours`` with zero or more whole lines deleted.

    BFF sometimes leaves an empty line where it removed a paragraph (always for a removed first
    paragraph), so empty released lines are not required to match a line of ``ours``.
    """
    remaining = iter(ours.split("\n"))
    return all(line in remaining for line in released.split("\n") if line)


def score_quality(runtime: DclmRuntime, texts: dict[str, str], work: Path) -> dict[str, float]:
    """DCLM's own fastText OH-2.5+ELI5 enricher applied to each text, keyed like ``texts``."""
    input_root = work / "score_in"
    relpath = "texts.jsonl.gz"
    input_root.mkdir(parents=True, exist_ok=True)
    with gzip.open(input_root / relpath, "wt") as f:
        for key, text in texts.items():
            f.write(json.dumps({"text": text, "key": key}) + "\n")
    result = runtime.run_file(QUALITY_SCORE_YAML, input_root, relpath, work / "score_out", work / "score.log")
    scored = {}
    with gzip.open(result.output_path, "rt") as f:
        for line in f:
            page = json.loads(line)
            scored[page["key"]] = page[QUALITY_SCORE_KEY]
    if len(scored) != len(texts):
        raise RuntimeError(f"scored {len(scored)} of {len(texts)} texts")
    return scored


@dataclass(frozen=True)
class ScoreAgreement:
    compared: int
    within_tolerance: int
    max_abs_diff: float
    threshold_disagreements: int
    """Pairs on opposite sides of DCLM's 0.018112 quality threshold."""


def agreement(pairs: list[tuple[float, float]]) -> ScoreAgreement:
    diffs = [abs(a - b) for a, b in pairs]
    return ScoreAgreement(
        compared=len(pairs),
        within_tolerance=sum(d <= SCORE_TOLERANCE for d in diffs),
        max_abs_diff=max(diffs, default=0.0),
        threshold_disagreements=sum((a > QUALITY_THRESHOLD) != (b > QUALITY_THRESHOLD) for a, b in pairs),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--sample", type=int, help="Restrict to the stage-1 pilot sample of this size.")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/dclm_repro_parity"))
    args = parser.parse_args()

    runtime = provision(args.workdir, (LID_MODEL, QUALITY_MODEL))
    selected = set(select_relpaths(runtime.pool_relpaths(), 0, 1, args.sample))
    done = HEURISTICS.completed_shards()
    relpaths = sorted(r for r in selected if HEURISTICS.shard_name(r) in done)
    logger.info("%d of %d selected pool files have stage-1 output", len(relpaths), len(selected))

    with ThreadPoolExecutor(args.workers) as pool:
        record_ids = dict(zip(relpaths, pool.map(_read_record_ids, relpaths), strict=True))
        processed = dict(
            zip(relpaths, pool.map(lambda r: _read_jsonl_gz(HEURISTICS.processed_url(r)), relpaths), strict=True)
        )
    id_to_relpath = {record_id: relpath for relpath, ids in record_ids.items() for record_id in ids}
    ours = {bare_uuid(page["metadata"]["WARC-Record-ID"]): page for pages in processed.values() for page in pages}
    logger.info("%d input records, %d survive our heuristics", len(id_to_relpath), len(ours))

    with ProcessPoolExecutor(args.workers, initializer=_init_scan, initargs=(frozenset(id_to_relpath),)) as pool:
        released = {doc["warc_record_id"]: doc for docs in pool.map(_scan_dclm_10k_shard, range(DCLM_10K_SHARDS)) for doc in docs}
    logger.info("%d dclm_10k docs come from these pool files", len(released))

    matched = sorted(released.keys() & ours.keys())
    missing = sorted(released.keys() - ours.keys())
    text_equal = sum(ours[i]["text"] == released[i]["text"] for i in matched)
    text_lines_removed = sum(
        ours[i]["text"] != released[i]["text"] and lines_removed_only(ours[i]["text"], released[i]["text"]) for i in matched
    )
    text_other = [
        i
        for i in matched
        if ours[i]["text"] != released[i]["text"] and not lines_removed_only(ours[i]["text"], released[i]["text"])
    ]
    lid = agreement([(ours[i][LID_KEY]["en"], released[i]["dclm_language_score"]["en"]) for i in matched])

    texts = {f"released:{i}": released[i]["text"] for i in released}
    texts |= {f"ours:{i}": ours[i]["text"] for i in matched}
    scores = score_quality(runtime, texts, args.workdir / "scoring")
    quality_released = agreement([(scores[f"released:{i}"], released[i]["dclm_fasttext_score"]) for i in released])
    quality_ours = agreement([(scores[f"ours:{i}"], released[i]["dclm_fasttext_score"]) for i in matched])

    rng = random.Random(0)
    report = {
        "pool_files": len(relpaths),
        "input_records": len(id_to_relpath),
        "heuristics_survivors": len(ours),
        "heuristics_survivor_chars": sum(len(page["text"]) for page in ours.values()),
        "dclm_10k_docs": len(released),
        "dclm_10k_chars": sum(len(doc["text"]) for doc in released.values()),
        "recall": len(matched) / max(len(released), 1),
        "matched": len(matched),
        "missing": len(missing),
        "missing_examples": [
            {"warc_record_id": i, "relpath": id_to_relpath[i], "url": released[i]["url"]}
            for i in rng.sample(missing, min(MISS_EXAMPLES, len(missing)))
        ],
        "text_equal": text_equal,
        "text_lines_removed_only": text_lines_removed,
        "text_other": len(text_other),
        "text_other_examples": [
            {
                "warc_record_id": i,
                "ours_lines": ours[i]["text"].count("\n") + 1,
                "released_lines": released[i]["text"].count("\n") + 1,
                "diff": list(
                    difflib.unified_diff(
                        ours[i]["text"].split("\n"), released[i]["text"].split("\n"), lineterm="", n=0
                    )
                )[:DIFF_LINES],
            }
            for i in rng.sample(text_other, min(TEXT_EXAMPLES, len(text_other)))
        ],
        "language_score_vs_released": asdict(lid),
        "quality_score_released_text_vs_released": asdict(quality_released),
        "quality_score_our_text_vs_released": asdict(quality_ours),
    }
    fs, path = filesystem_for(f"{ROOT}/parity/{args.name}.json")
    with fs.open(path, "w") as f:
        json.dump(report, f, indent=2)
    examples = ("missing_examples", "text_other_examples")
    logger.info("Parity report: %s", json.dumps({k: v for k, v in report.items() if k not in examples}, indent=2))


if __name__ == "__main__":
    main()
