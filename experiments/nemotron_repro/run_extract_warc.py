# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-CC's extraction and English selection on one local WARC, with NeMo Curator's own code.

Runs inside a ``nemotron_runtime`` environment (Python 3.10, pinned jusText/lxml/pycld2, and the
verbatim NeMo Curator v0.4.1 modules on ``PYTHONPATH``); it imports nothing from Marin.

Per response record, exactly as NeMo Curator's ``download_and_extract`` does it:
``CommonCrawlWARCIterator`` yields (url, warc_id) and the payload; ``CommonCrawlWARCExtractor.extract``
decodes it (UTF-8, else charset-normalizer), picks the jusText stoplist from pycld2's language of the
HTML, runs ``JusTextExtractor`` with its defaults and joins the kept paragraphs with a blank line. The
English filter is ``FastTextLangId`` (lid.176 on the text with newlines turned into spaces, label
upper-cased, kept when score >= 0.3), and NVIDIA's Nemotron-CC tutorial then applies
``UnicodeReformatter`` (``ftfy.fix_text``).

Writes to ``--output-dir``:

- ``docs.jsonl.gz``: every record fastText labels English (any score, so the 0.3 cut can be checked):
  ``warc_record_id, url, cld2_language, lid_score, text`` plus ``text_ftfy`` when ftfy changes the text;
- ``records.jsonl.gz``: every response record with its outcome (``status``), for recall diagnosis;
- stdout ``RESULT {...}``: counts per status and the wall time.

One deviation: NeMo Curator lets an exception escape ``extract`` (failing the whole WARC); here it is
caught per record and counted as ``error``, so one record cannot hide the rest of the WARC.

``--brotli-shim``: warcio 1.7.4 drives the old brotlipy API (``decompress``, ``flush``, a settable
``unused_data``), but this environment (like any with resiliparse) has Google's ``brotli``, whose
``Decompressor`` has none of them, so the first ``Content-Encoding: br`` payload crashes NeMo Curator's
iterator and with it the WARC (10 of the 10,364 WARCs). The shim adapts Google's decompressor to that API and
tags each record that used it (``brotli: true`` in both outputs), so the release can show whether NVIDIA's run
decoded such records.
"""

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

import brotli
import fasttext
import ftfy
import warcio.bufferedreaders
from nemo_curator.download.commoncrawl import (
    CommonCrawlWARCExtractor,
    CommonCrawlWARCIterator,
    JusTextExtractor,
    decode_html,
    lang_detect,
)

LANGID_CUTOFF = 0.3
TARGET_LANGUAGE = "EN"


class BrotliShim:
    """Google's brotli Decompressor behind the brotlipy interface warcio expects."""

    used = False

    def __init__(self) -> None:
        self._decompressor = brotli.Decompressor()
        self.unused_data = None
        BrotliShim.used = True

    def decompress(self, data: bytes) -> bytes:
        return self._decompressor.process(data)

    def flush(self) -> bytes:
        return b""


def fasttext_langid(model, text: str) -> tuple[float, str]:
    """``nemo_curator.filters.FastTextLangId.score_document`` (v0.4.1), one document at a time."""
    pp = text.strip().replace("\n", " ")
    label, score = model.predict(pp, k=1)
    return float(score[0]), label[0][-2:].upper()


def record_status(extractor: CommonCrawlWARCExtractor, content: bytes) -> str:
    """Why ``extract`` returned no text: the branch of ``CommonCrawlWARCExtractor.extract`` taken."""
    html = decode_html(content)
    if html is None:
        return "undecodable"
    if lang_detect(html) not in extractor._stop_lists:
        return "no_stoplist"
    return "no_paragraphs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warc", type=Path, required=True)
    parser.add_argument("--warc-path", required=True, help="Common Crawl path of the WARC, for provenance.")
    parser.add_argument("--lid-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--brotli-shim", action="store_true")
    args = parser.parse_args()
    if args.brotli_shim:
        warcio.bufferedreaders.BufferedReader.DECOMPRESSORS["br"] = BrotliShim

    start = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    iterator = CommonCrawlWARCIterator(log_frequency=sys.maxsize)
    extractor = CommonCrawlWARCExtractor(algorithm=JusTextExtractor())
    model = fasttext.load_model(str(args.lid_model))
    counts: Counter[str] = Counter()

    with (
        gzip.open(args.output_dir / "docs.jsonl.gz", "wt", encoding="utf-8") as docs,
        gzip.open(args.output_dir / "records.jsonl.gz", "wt", encoding="utf-8") as records,
    ):
        for record_meta, content in iterator.iterate(str(args.warc)):
            row = {"warc_record_id": record_meta["warc_id"], "url": record_meta["url"]}
            if BrotliShim.used:  # set while iterate() read this record's payload
                row["brotli"] = True
                counts["brotli"] += 1
                BrotliShim.used = False
            try:
                extracted = extractor.extract(content)
            except Exception as e:  # see module docstring: counted, not fatal
                row.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
                counts["error"] += 1
                records.write(json.dumps(row) + "\n")
                continue
            text_meta, text = extracted if extracted is not None else (None, None)
            if text is None:
                status = record_status(extractor, content)
                row["status"] = status
                counts[status] += 1
                records.write(json.dumps(row) + "\n")
                continue
            lid_score, lid_language = fasttext_langid(model, text)
            row.update(status="extracted", cld2_language=text_meta["language"], lid_language=lid_language)
            row["lid_score"] = lid_score
            counts["extracted"] += 1
            if lid_language == TARGET_LANGUAGE:
                counts["english_any_score"] += 1
                counts["english"] += lid_score >= LANGID_CUTOFF
                doc = {**row, "text": text}
                del doc["status"], doc["lid_language"]
                fixed = ftfy.fix_text(text)
                if fixed != text:
                    doc["text_ftfy"] = fixed
                    counts["ftfy_changed"] += 1
                docs.write(json.dumps(doc, ensure_ascii=False) + "\n")
            records.write(json.dumps(row) + "\n")

    counts["responses"] = sum(counts[s] for s in ("error", "undecodable", "no_stoplist", "no_paragraphs", "extracted"))
    print("RESULT " + json.dumps({"counts": dict(counts), "secs": time.time() - start}))


if __name__ == "__main__":
    main()
