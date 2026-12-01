# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run FineWeb's base processing on one local WARC with datatrove's own pipeline blocks.

Executes inside the pinned Python 3.10 environment built by ``fineweb_runtime``, so it imports only the
standard library and datatrove. The pipeline is the first ``SlurmPipelineExecutor`` of datatrove's
``examples/fineweb.py`` (v0.2.0), block for block, run by datatrove's ``LocalPipelineExecutor`` in two
passes: reader -> URL -> Trafilatura -> language, ending in a ``JsonlWriter`` checkpoint (``pre_gopher/``),
then ``JsonlReader`` of that checkpoint -> Gopher repetition -> Gopher quality -> C4 -> FineWeb quality,
once per ``--gopher`` version (JSONL round-trips text and metadata exactly). Other differences from that
file, none of which changes what the blocks compute:

- input is one downloaded WARC; its original ``s3://commoncrawl/...`` path goes in ``file_path``
  (``default_metadata``, which ``BaseDiskReader`` prefers over the local path), as in the release;
- ``URLFilter``'s ``TLDExtract()`` would fetch today's public-suffix list, so it gets tldextract's
  bundled snapshot of the same package version instead (``suffix_list_urls=()``);
- with ``--extraction-timeout`` omitted, ``Trafilatura`` runs datatrove's own loop without the 0.1 s
  wall-clock cutoff and logs every document's extraction time (``extraction_log.jsonl.gz``), so the
  hardware-dependent cutoff can be applied afterwards. With it, the block runs unmodified;
- ``--gopher NAME=PATH`` swaps in the ``GopherQualityFilter`` of another datatrove commit's module.

Removed documents go to datatrove exclusion writers per stage, as in the example; the URL stage keeps
only metadata, since its documents are still raw HTML. Layout: ``shared/`` (``removed/1_url``,
``removed/2_non_english``, ``extraction_log.jsonl.gz``, ``pre_gopher/``, ``logs/``) and ``gopher/<name>/``
(``removed/3_gopher_rep`` .. ``removed/6_fineweb_qual``, ``output/``, ``logs/``). Prints one ``RESULT {json}``.
"""

import argparse
import gzip
import importlib.util
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from datatrove.data import Document
from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.extractors import Trafilatura
from datatrove.pipeline.filters import (
    C4QualityFilter,
    FineWebQualityFilter,
    GopherQualityFilter,
    GopherRepetitionFilter,
    LanguageFilter,
    URLFilter,
)
from datatrove.pipeline.readers import JsonlReader, WarcReader
from datatrove.pipeline.writers.jsonl import JsonlWriter
from datatrove.utils.typeshelper import StatHints
from tldextract import TLDExtract

# Guard against pathological pages when the 0.1 s timeout is off; such documents are logged as timeouts.
UNTIMED_EXTRACTION_CAP = 60.0
GOPHER_V020 = "v020"


def _metadata_only(document: Document) -> dict:
    return {"id": document.id, "metadata": document.metadata}


class TimedTrafilatura(Trafilatura):
    """datatrove's ``BaseExtractor.run`` (v0.2.0) with the timeout lifted and per-document timing logged."""

    def __init__(self, log_path: str, **kwargs):
        super().__init__(timeout=UNTIMED_EXTRACTION_CAP, **kwargs)
        self.log_path = log_path

    def run(self, data, rank: int = 0, world_size: int = 1):
        with gzip.open(self.log_path, "wt") as log, ThreadPoolExecutor() as executor:
            for doc in data:
                self.stat_update(StatHints.total)
                outcome = "ok"
                with self.track_time():
                    start = time.perf_counter()
                    future = executor.submit(self.extract, doc.text)
                    try:
                        doc.text = future.result(timeout=self.timeout)
                    except FutureTimeoutError:
                        outcome = "timeout"
                    except Exception as e:
                        outcome = f"error:{type(e).__name__}"
                    elapsed = time.perf_counter() - start
                if outcome == "ok" and not doc.text:
                    outcome = "empty"
                log.write(json.dumps({"id": doc.id, "secs": round(elapsed, 6), "outcome": outcome}) + "\n")
                if outcome != "ok":
                    if outcome == "empty":
                        self.stat_update(StatHints.dropped)
                    continue
                doc.metadata["extraction_secs"] = round(elapsed, 6)
                self.stat_update(StatHints.forwarded)
                self.update_doc_stats(doc)
                yield doc


def gopher_quality_class(spec: str) -> type:
    """``v020`` -> datatrove's own class; ``NAME=PATH`` -> ``GopherQualityFilter`` from that module file."""
    if spec == GOPHER_V020:
        return GopherQualityFilter
    name, path = spec.split("=", 1)
    module_spec = importlib.util.spec_from_file_location(f"gopher_quality_filter_{name}", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.GopherQualityFilter


def extraction_pipeline(warc: str, file_path: str, dump: str, shared: str, extraction_timeout: float | None) -> list:
    url_filter = URLFilter(exclusion_writer=JsonlWriter(f"{shared}/removed/1_url", adapter=_metadata_only))
    url_filter.tldextractor = TLDExtract(suffix_list_urls=())
    if extraction_timeout is None:
        extractor = TimedTrafilatura(log_path=f"{shared}/extraction_log.jsonl.gz", favour_precision=True)
    else:
        extractor = Trafilatura(favour_precision=True, timeout=extraction_timeout)
    return [
        WarcReader(
            os.path.dirname(warc),
            glob_pattern=os.path.basename(warc),
            default_metadata={"dump": dump, "file_path": file_path},
        ),
        url_filter,
        extractor,
        LanguageFilter(exclusion_writer=JsonlWriter(f"{shared}/removed/2_non_english")),
        JsonlWriter(f"{shared}/pre_gopher"),
    ]


def filter_pipeline(shared: str, out: str, gopher_quality: type) -> list:
    return [
        JsonlReader(f"{shared}/pre_gopher"),
        GopherRepetitionFilter(exclusion_writer=JsonlWriter(f"{out}/removed/3_gopher_rep")),
        gopher_quality(exclusion_writer=JsonlWriter(f"{out}/removed/4_gopher_qual")),
        C4QualityFilter(filter_no_terminal_punct=False, exclusion_writer=JsonlWriter(f"{out}/removed/5_c4")),
        FineWebQualityFilter(exclusion_writer=JsonlWriter(f"{out}/removed/6_fineweb_qual")),
        JsonlWriter(f"{out}/output"),
    ]


def _count_lines(folder: str) -> int:
    total = 0
    for name in os.listdir(folder) if os.path.isdir(folder) else []:
        with gzip.open(os.path.join(folder, name), "rt") as f:
            total += sum(1 for _ in f)
    return total


def _run(pipeline: list, logging_dir: str) -> None:
    LocalPipelineExecutor(pipeline=pipeline, tasks=1, workers=1, logging_dir=logging_dir).run()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warc", required=True, help="Local .warc.gz path.")
    parser.add_argument("--file-path", required=True, help="The WARC's s3://commoncrawl/... path.")
    parser.add_argument("--dump", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--extraction-timeout", type=float, default=None)
    parser.add_argument("--gopher", action="append", required=True, help=f"{GOPHER_V020} or NAME=PATH; repeatable.")
    args = parser.parse_args()

    start = time.time()
    shared = f"{args.output_dir}/shared"
    _run(extraction_pipeline(args.warc, args.file_path, args.dump, shared, args.extraction_timeout), f"{shared}/logs")
    with open(f"{shared}/logs/stats/00000.json") as f:
        stats = json.load(f)
    documents = next(s for s in stats if "Warc" in s["name"])["stats"].get("documents", 0)
    docs_kept = {}
    for spec in args.gopher:
        name = spec.split("=", 1)[0]
        out = f"{args.output_dir}/gopher/{name}"
        _run(filter_pipeline(shared, out, gopher_quality_class(spec)), f"{out}/logs")
        docs_kept[name] = _count_lines(f"{out}/output")
    result = {
        # MetricStats serializes a plain counter as {"total": n, ...}.
        "docs_read": documents["total"] if isinstance(documents, dict) else documents,
        "docs_kept": docs_kept,
        "secs": time.time() - start,
    }
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
