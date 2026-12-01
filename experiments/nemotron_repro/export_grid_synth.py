# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Finalize finished SDG shards: post-process them (``sdg_post post``) and export flat grid shards.

Each SDG shard (``{gen_root}/e<e>/shard-<s>``) whose generation finished is post-processed into
``final.jsonl.gz`` (skipped if present), then packed into ``data-synth-e<e>-s<ss>-<part>.jsonl.gz`` shards of at
most ``DOCS_PER_SHARD`` records under ``--output``, the same flat shape as ``export_grid.py``'s organic shards, so
the grid labels the synthetic text itself. Rows keep ``text``; ``id`` is ``<source id>:<task>:<segment index>``
(unique per record); ``url`` is the source page's (``sdg_urls.py``), since WebOrganizer's topic input is
``{url}\\n\\n{text}`` and a generated record is about its source page; ``label`` records
``synthetic/<source quality>/<task>`` for provenance. A shard is finished when its ``_done/e<e>-s<ss>.json``
marker exists, so a rerun skips it. ``--shards`` entries are ``e<e>/<shard>/<num shards of the eighth>``, as
the generation job split ``{input_root}/e<e>``. Run in us-west4, where the generations live::

    W=gs://marin-us-west4/tmp/ttl=30d/nemotron_repro
    python -m experiments.nemotron_repro.export_grid_synth --gen-root $W/sdg/full \\
        --input-root $W/sdg_input/s2408 --urls $W/sdg_urls/s2408 \\
        --output gs://marin-us-west4/documents/nemotron_400m_1x_repro/grid_flat_synth --shards e1/0/21 e1/1/21
"""

import argparse
import gzip
import json
import logging
import re
from collections import defaultdict

from rigging.filesystem.buckets import filesystem_for
from transformers import AutoTokenizer

from experiments.nemotron_repro.export_grid import DOCS_PER_SHARD, GZIP_LEVEL
from experiments.nemotron_repro.sdg import MODEL, MODEL_REVISION, read_jsonl
from experiments.nemotron_repro.sdg_post import run_post
from experiments.nemotron_repro.sdg_text import Tokenizer

logger = logging.getLogger(__name__)

CHUNK_NAME = re.compile(r"/engine-(\d+)-chunk-(\d+)\.jsonl\.gz$")


def shard_name(eighth: int, shard: int) -> str:
    return f"e{eighth}-s{shard:02d}"


def source_urls(input_root: str, urls_root: str, eighth: int, shard: int, num_shards: int) -> dict[str, str]:
    """id -> url of the shard's input documents: the files ``sdg.read_jsonl`` gave the shard, keyed by WARC."""
    fs, root = filesystem_for(f"{input_root}/e{eighth}")
    files = sorted(fs.glob(f"{root}/**/*.jsonl.gz"))[shard::num_shards]
    urls: dict[str, str] = {}
    for path in files:
        urls.update((r["id"], r["url"]) for r in read_jsonl(f"{urls_root}/{path[len(root) + 1 :]}"))
    return urls


def grid_rows(finals: list[dict], urls: dict[str, str]) -> list[str]:
    missing = {r["id"] for r in finals} - urls.keys()
    if missing:
        raise ValueError(f"{len(missing)} source documents have no url, e.g. {sorted(missing)[:3]}")
    return [
        json.dumps(
            {
                "text": r["text"],
                "id": f"{r['id']}:{r['task']}:{r['segment_index']}",
                "url": urls[r["id"]],
                "label": f"synthetic/{r['quality']}/{r['task']}",
            },
            ensure_ascii=False,
        )
        for r in finals
    ]


def write_part(url: str, lines: list[str]) -> None:
    fs, path = filesystem_for(url)
    with fs.open(path, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8", compresslevel=GZIP_LEVEL) as out:
        for line in lines:
            out.write(line + "\n")


def check_chunks(gen: str) -> None:
    """Raise unless each engine's raw chunks are indices 0..n-1 with no gap.

    A shard finished by top-down tail helpers alone has its top chunk written first, so a gap is the only way
    a chunk can be missing; ``run_post`` reads whatever chunks exist and would silently drop it.
    """
    fs, raw = filesystem_for(f"{gen}/raw")
    chunks: dict[str, set[int]] = defaultdict(set)
    for path in fs.glob(f"{raw}/engine-*-chunk-*.jsonl.gz"):
        m = CHUNK_NAME.search(path)
        chunks[m[1]].add(int(m[2]))
    if not chunks:
        raise ValueError(f"{gen} has no raw chunks")
    for engine, indices in chunks.items():
        missing = sorted(set(range(max(indices) + 1)) - indices)
        if missing:
            raise ValueError(f"{gen} engine {engine} is missing chunks {missing}")


def finalize(args: argparse.Namespace, eighth: int, shard: int, num_shards: int, tokenizer: Tokenizer) -> dict:
    """Post-process one SDG shard if needed, write its grid parts, then its done marker."""
    gen = f"{args.gen_root}/e{eighth}/shard-{shard}"
    output = args.output
    fs, final_path = filesystem_for(f"{gen}/final.jsonl.gz")
    if not fs.exists(final_path):
        check_chunks(gen)
        run_post(gen, tokenizer, seed=0, final_output=None)
    urls = source_urls(args.input_root, args.urls, eighth, shard, num_shards)
    lines = grid_rows(read_jsonl(f"{gen}/final.jsonl.gz"), urls)
    if not lines:
        raise ValueError(f"{gen} has no post-processed records")
    name = shard_name(eighth, shard)
    parts = 0
    for start in range(0, len(lines), DOCS_PER_SHARD):
        write_part(f"{output}/data-synth-{name}-{parts:04d}.jsonl.gz", lines[start : start + DOCS_PER_SHARD])
        parts += 1
    summary = {"shard": name, "docs": len(lines), "parts": parts}
    out_fs, marker = filesystem_for(f"{output}/_done/{name}.json")
    with out_fs.open(marker, "w") as f:
        json.dump(summary, f)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gen-root", required=True, help="sdg.py outputs: <gen-root>/e<e>/shard-<s>")
    parser.add_argument("--input-root", required=True, help="the generation inputs: <input-root>/e<e>/<warc key>")
    parser.add_argument("--urls", required=True, help="sdg_urls.py output: <urls>/<warc key>.jsonl.gz")
    parser.add_argument("--output", required=True, help="directory for the flat grid shards")
    parser.add_argument("--shards", nargs="+", required=True, help="SDG shards as e<e>/<shard>/<num shards>")
    args = parser.parse_args()

    out_fs, out_root = filesystem_for(args.output)
    tokenizer = Tokenizer(AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION))
    for spec in args.shards:
        eighth, shard, num_shards = spec.removeprefix("e").split("/")
        eighth, shard, num_shards = int(eighth), int(shard), int(num_shards)
        if out_fs.exists(f"{out_root}/_done/{shard_name(eighth, shard)}.json"):
            logger.info("%s already exported", spec)
            continue
        logger.info("exported %s", finalize(args, eighth, shard, num_shards, tokenizer))


if __name__ == "__main__":
    main()
