# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure how much of Atlantic-CC carries an explicit open-license marker, on a ~1M-document sample.

First step toward a permissively licensed slice we can host ourselves. The released text has lost
page footers, so licence evidence comes from the original HTML: every release row keeps its
``warc_path`` and ``record_id`` (the normalized WARC-Record-ID), so we re-read whole WARCs from Common
Crawl and join on the record id.

Three steps, all in-region (us-central2, where the release lives):

1. ``sample``: shuffle the clean release files with a fixed seed; from each, take every row of one
   WARC (picked through a random row, so larger WARCs are proportionally likelier), until the sample
   holds ``--target-docs`` documents. Writes ``{OUTPUT}/sample.parquet`` with one row per WARC.
2. ``scan --part I/N``: for each sampled WARC, stream its HTML records, keep those in the sample, and
   record licence signals per document (see :func:`license_signals`). Pages with any Creative Commons
   marker also keep their full HTML for later verification. One output file per WARC, so a preempted
   job resumes.
3. ``report``: per-host table and a summary of how many documents and characters each signal covers.

Signals are evidence, not decisions: deciding which hosts to trust is a later, human-reviewed step.

Run (preemptible v4-8 used as a CPU box, as in ``subset_release_to_warcs``)::

    uv run iris --config lib/iris/config/marin.yaml job run --no-wait --enable-extra-resources \\
        --tpu v4-8 --preemptible --region us-central2 --priority interactive --max-retries 5 \\
        --job-name atlantic-license-scan -- \\
        bash -c "python -m experiments.fast_curation.license_scan sample && \\
                 python -m experiments.fast_curation.license_scan scan --part 0/1 --workers 48 && \\
                 python -m experiments.fast_curation.license_scan report"
"""

import argparse
import gzip
import html as html_lib
import json
import logging
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from enum import StrEnum
from html.parser import HTMLParser
from itertools import accumulate
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from experiments.baseline_collection.decode_warcs_clean import _decode_one_warc_stream, _warc_path_hash
from experiments.fast_curation.release_regroup import (
    CC_BUCKET_PREFIX,
    CLEAN_PATHS_FILE,
    OUT,
    PUBLISHED_PREFIX,
    WARC_PATH_FIELD,
)

logger = logging.getLogger(__name__)

OUTPUT = "gs://marin-us-central2/documents/atlantic_cc_license_scan/sample_1m"
CLEAN_PATHS = f"{OUT}/{CLEAN_PATHS_FILE}"
TARGET_DOCS = 1_000_000
SEED = 20261101
CONTEXT_CHARS = 300
CHARS_PER_TOKEN = 4.239  # llama3, measured on the release (ccf_format_sample)
TOP_HOSTS = 2000
SCAN_REPORT_COLUMNS = ["record_id", "host", "text_chars", "cc_any", "cc_rel", "cc_meta", "other"]
_STRINGS = pa.list_(pa.string())
SCAN_REPORT_SCHEMA = pa.schema(
    [("record_id", pa.string()), ("host", pa.string()), ("text_chars", pa.int64())]
    + [(name, _STRINGS) for name in ("cc_any", "cc_rel", "cc_meta", "other")]
)
TEXTSCAN_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("host", pa.string()),
        ("in_sampled_warc", pa.bool_()),
        ("text_chars", pa.int64()),
        ("text_licenses", _STRINGS),
    ]
)

# Licences whose terms allow us to redistribute modified text (with attribution / share-alike).
PERMISSIVE = frozenset({"by", "by-sa", "zero", "mark"})

_CC_RE = re.compile(
    r"creativecommons\.org/(?:licenses/(by(?:-(?:nc|nd|sa))*)|publicdomain/(zero|mark))/(\d\.\d)", re.IGNORECASE
)
_LINK_TAG_RE = re.compile(r"<(?:a|link)\b[^>]*>", re.IGNORECASE)
_REL_LICENSE_RE = re.compile(r"""\brel\s*=\s*["']?[^"'>]*\blicense\b""", re.IGNORECASE)
_META_TAG_RE = re.compile(
    r"""<meta\b[^>]*(?:name|property)\s*=\s*["'](?:dc\.rights|dcterms\.rights|dc\.license|dcterms\.license|"""
    r"""license|og:license|copyright)["'][^>]*>""",
    re.IGNORECASE,
)
_JSONLD_LICENSE_RE = re.compile(r""""license"\s*:\s*"[^"]*creativecommons\.org[^"]*\"""", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")

OTHER_MARKERS = {
    "all_rights_reserved": re.compile(r"all\s+rights\s+reserved", re.IGNORECASE),
    "copyright_symbol": re.compile(r"©|&copy;|&#169;|&#xa9;", re.IGNORECASE),
    "gfdl": re.compile(r"GNU\s+Free\s+Documentation\s+License|/licenses/fdl", re.IGNORECASE),
    "ogl": re.compile(r"Open\s+Government\s+Licen[cs]e", re.IGNORECASE),
    "public_domain_phrase": re.compile(r"\bin\s+the\s+public\s+domain\b", re.IGNORECASE),
    "usc_105": re.compile(r"17\s+U\.?\s?S\.?\s?C\.?\s*(?:§\s*|section\s+)?105\b", re.IGNORECASE),
}


@dataclass(frozen=True)
class LicenseSignals:
    cc_any: list[str]  # every CC licence id linked anywhere on the page, e.g. "by-sa-4.0"
    cc_rel: list[str]  # CC licences linked from an <a>/<link> with rel="license"
    cc_meta: list[str]  # CC licences in a licence <meta> tag or a JSON-LD "license" field
    other: list[str]  # names of OTHER_MARKERS present on the page
    context: str  # tag-stripped text around the first CC link


def _license_ids(fragment: str) -> set[str]:
    ids = set()
    for m in _CC_RE.finditer(fragment):
        kind = (m.group(1) or m.group(2)).lower()
        ids.add(f"{kind}-{m.group(3)}")
    return ids


def license_kind(license_id: str) -> str:
    """``"by-sa-4.0" -> "by-sa"``."""
    return license_id.rsplit("-", 1)[0]


def _context(page: str, start: int, end: int) -> str:
    window = page[max(0, start - CONTEXT_CHARS * 4) : end + CONTEXT_CHARS * 4]
    text = _SPACE_RE.sub(" ", html_lib.unescape(_TAG_RE.sub(" ", window))).strip()
    return text[: CONTEXT_CHARS * 2]


def license_signals(page: str) -> LicenseSignals:
    """Licence evidence found in one page's HTML."""
    first = _CC_RE.search(page)
    rel: set[str] = set()
    meta: set[str] = set()
    if first:
        for tag in _LINK_TAG_RE.findall(page):
            if _REL_LICENSE_RE.search(tag):
                rel |= _license_ids(tag)
        for tag in _META_TAG_RE.findall(page):
            meta |= _license_ids(tag)
        for field in _JSONLD_LICENSE_RE.findall(page):
            meta |= _license_ids(field)
    return LicenseSignals(
        cc_any=sorted(_license_ids(page)) if first else [],
        cc_rel=sorted(rel),
        cc_meta=sorted(meta),
        other=sorted(name for name, pattern in OTHER_MARKERS.items() if pattern.search(page)),
        context=_context(page, first.start(), first.end()) if first else "",
    )


def host_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host.removeprefix("www.")


def _release_file(key: str) -> str:
    return f"{OUT}/{key.removeprefix(PUBLISHED_PREFIX + '/')}"


def _read_parquet(path: str, **kwargs) -> pa.Table:
    with StoragePath(path).open("rb") as fh:
        return pq.read_table(fh, **kwargs)


def _write_parquet(table: pa.Table, path: str, **write_options) -> None:
    with StoragePath(path).open("wb") as fh:
        pq.write_table(table, fh, compression="zstd", **write_options)


def _pick_warc(release_file: str, rng_seed: int) -> dict:
    warcs = _read_parquet(release_file, columns=[WARC_PATH_FIELD]).column(WARC_PATH_FIELD)
    warc = warcs[random.Random(rng_seed).randrange(len(warcs))].as_py()
    n_docs = pc.sum(pc.equal(warcs, warc)).as_py()
    return {"release_file": release_file, WARC_PATH_FIELD: warc, "n_docs": n_docs}


def sample(output: str, target_docs: int, workers: int) -> None:
    with StoragePath(CLEAN_PATHS).open("rb") as fh:
        keys = gzip.decompress(fh.read()).decode().split()
    random.Random(SEED).shuffle(keys)
    rows, total, batch = [], 0, workers
    with ProcessPoolExecutor(workers) as ex:
        for start in range(0, len(keys), batch):
            files = [_release_file(k) for k in keys[start : start + batch]]
            for row in ex.map(_pick_warc, files, [SEED + start + i for i in range(len(files))]):
                rows.append(row)
                total += row["n_docs"]
            if total >= target_docs:
                break
    _write_parquet(pa.Table.from_pylist(rows), f"{output}/sample.parquet")
    logger.info(
        "sample: %d WARCs, %d docs, %d crawls", len(rows), total, len({r[WARC_PATH_FIELD].split("/")[1] for r in rows})
    )


def _scan_path(output: str, warc_path: str) -> str:
    return f"{output}/scans/{_warc_path_hash(CC_BUCKET_PREFIX + warc_path)}.parquet"


def scan_warc(output: str, release_file: str, warc_path: str) -> int:
    out = _scan_path(output, warc_path)
    if StoragePath(out).exists():
        return 0
    docs = _read_parquet(
        release_file,
        columns=["record_id", "url", "crawl", "text", "fuzzy_cluster_size"],
        filters=[(WARC_PATH_FIELD, "==", warc_path)],
    )
    chars = dict(zip(docs.column("record_id").to_pylist(), pc.utf8_length(docs.column("text")).to_pylist(), strict=True))
    meta = {r["record_id"]: r for r in docs.drop_columns(["text"]).to_pylist()}
    rows = []
    for chunk in _decode_one_warc_stream(CC_BUCKET_PREFIX + warc_path):
        for record in chunk:
            doc = meta.get(record["doc_id"])
            if doc is None:
                continue
            signals = license_signals(record["html"])
            rows.append(
                {
                    **doc,
                    "host": host_of(doc["url"]),
                    WARC_PATH_FIELD: warc_path,
                    "text_chars": chars[record["doc_id"]],
                    **asdict(signals),
                    "html": record["html"] if signals.cc_any else None,
                }
            )
    missing = len(meta) - len(rows)
    if missing:
        logger.warning("%s: %d of %d release docs not found in the WARC", warc_path, missing, len(meta))
    _write_parquet(pa.Table.from_pylist(rows), out)
    return len(rows)


def scan(output: str, part: int, num_parts: int, workers: int) -> None:
    todo = _read_parquet(f"{output}/sample.parquet").to_pylist()[part::num_parts]
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        futures = [ex.submit(scan_warc, output, r["release_file"], r[WARC_PATH_FIELD]) for r in todo]
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 50 == 0:
                logger.info("scanned %d/%d WARCs", done, len(todo))
    logger.info("scan part %d/%d done: %d WARCs", part, num_parts, len(todo))


_TEXT_PREFILTER = r"(?i)creative\s+commons|\bcc[\s-]?(?:by|0|zero)\b|public\s+domain"
_TEXT_CC_RE = re.compile(
    r"(?i)\b(?:creative\s+commons\s+(attribution(?:[\s-]+share[\s-]?alike)?|zero|cc0)"
    r"|cc[\s-]?(by(?:[\s-](?:sa|nc|nd))*|0|zero))\b"
)
_TEXT_PD_RE = re.compile(r"(?i)\b(?:in|into|to)\s+the\s+public\s+domain\b")


def _text_kind_of(m: re.Match) -> str:
    if m.group(1):
        words = m.group(1).lower()
        return "zero" if words in ("zero", "cc0") else ("by-sa" if "share" in words else "by")
    kind = m.group(2).lower()
    return "zero" if kind in ("0", "zero") else "-".join(p for p in re.split(r"[\s-]+", kind) if p)


def text_signals(text: str) -> list[str]:
    """Licence kinds stated in extracted text, e.g. ``["by-sa", "public-domain"]``."""
    ids = {_text_kind_of(m) for m in _TEXT_CC_RE.finditer(text)}
    if _TEXT_PD_RE.search(text):
        ids.add("public-domain")
    return sorted(ids)


def _textscan_path(output: str, release_file: str) -> str:
    crawl, name = release_file.split("/")[-2:]
    return f"{output}/textscan/{crawl.removeprefix('crawl=')}-{name}"


def textscan_file(output: str, release_file: str, warc_path: str) -> dict:
    """Text-only licence signals for a whole release file, timed for the full-corpus projection.

    Keeps every row of the sampled WARC (to compare with the HTML scan) plus every text hit in the
    file (a much larger sample of the text-only yield).
    """
    out = _textscan_path(output, release_file)
    start = time.monotonic()
    size = StoragePath(release_file).size()
    table = _read_parquet(release_file, columns=["record_id", "url", "text", WARC_PATH_FIELD])
    read_seconds = time.monotonic() - start
    texts = table.column("text")
    hit = pc.fill_null(pc.match_substring_regex(texts, _TEXT_PREFILTER), False)
    keep = pc.or_(hit, pc.equal(table.column(WARC_PATH_FIELD), warc_path))
    kept = table.filter(keep)
    rows = [
        {
            "record_id": r["record_id"],
            "host": host_of(r["url"]),
            "in_sampled_warc": r[WARC_PATH_FIELD] == warc_path,
            "text_chars": len(r["text"]),
            "text_licenses": text_signals(r["text"]),
        }
        for r in kept.to_pylist()
    ]
    _write_parquet(pa.Table.from_pylist(rows), out)
    stats = {
        "release_file": release_file,
        "bytes": size,
        "docs": table.num_rows,
        "chars": pc.sum(pc.utf8_length(texts)).as_py(),
        "prefilter_hits": pc.sum(hit).as_py(),
        "read_seconds": read_seconds,
        "total_seconds": time.monotonic() - start,
    }
    with StoragePath(out.removesuffix(".parquet") + ".stats.json").open("w") as fh:
        json.dump(stats, fh)
    return stats


def textscan(output: str, workers: int) -> None:
    todo = _read_parquet(f"{output}/sample.parquet").to_pylist()
    start = time.monotonic()
    total_bytes = 0
    with ProcessPoolExecutor(workers) as ex:
        futures = [ex.submit(textscan_file, output, r["release_file"], r[WARC_PATH_FIELD]) for r in todo]
        for done, future in enumerate(as_completed(futures), 1):
            total_bytes += future.result()["bytes"]
            if done % 50 == 0:
                elapsed = time.monotonic() - start
                logger.info(
                    "textscan %d/%d files, %.1f MB/s aggregate over %d workers",
                    done,
                    len(todo),
                    total_bytes / elapsed / 1e6,
                    workers,
                )
    logger.info(
        "textscan done: %d files, %.0f s, %.1f MB/s",
        len(todo),
        time.monotonic() - start,
        total_bytes / (time.monotonic() - start) / 1e6,
    )


def _permissive(ids: list[str]) -> bool:
    return bool(ids) and all(license_kind(i) in PERMISSIVE for i in ids)


TEXT_PERMISSIVE = frozenset({"by", "by-sa", "zero"})
TEXT_SIGNALS = ("text_cc_permissive", "text_cc_any", "text_public_domain", "text_any")
HOST_COVERAGE_TOPS = (10, 50, 200, 1000)


def _read_scans(output: str) -> pa.Table:
    files = sorted(str(p) for p in StoragePath(f"{output}/scans/*.parquet").glob())
    # Files whose list columns were always empty were written as list<null>; cast to one schema.
    tables = (_read_parquet(f) for f in files)
    return pa.concat_tables(t.select(SCAN_REPORT_COLUMNS).cast(SCAN_REPORT_SCHEMA) for t in tables if t.num_rows)


def _read_textscan(output: str) -> pa.Table:
    files = sorted(str(p) for p in StoragePath(f"{output}/textscan/*.parquet").glob())
    return pa.concat_tables(_read_parquet(f).cast(TEXTSCAN_SCHEMA) for f in files)


def _read_json(path: str) -> dict:
    with StoragePath(path).open("r") as fh:
        return json.load(fh)


def text_flags(kinds: list[str]) -> dict[str, bool]:
    """Candidate rules over the licence kinds found in extracted text, loosest last."""
    cc = [k for k in kinds if k != "public-domain"]
    return {
        "text_cc_permissive": bool(cc) and all(k in TEXT_PERMISSIVE for k in cc),
        "text_cc_any": bool(cc),
        "text_public_domain": "public-domain" in kinds,
        "text_any": bool(kinds),
    }


def _compare(scans: list[dict], text_kinds: dict[str, list[str]]) -> dict:
    """How well each text-only rule recovers pages whose HTML declares a permissive CC licence."""
    truth_docs = truth_chars = 0
    stats = {name: defaultdict(int) for name in TEXT_SIGNALS}
    for r in scans:
        truth = _permissive(r["cc_rel"] or r["cc_meta"])
        truth_docs += truth
        truth_chars += r["text_chars"] * truth
        for name, flagged in text_flags(text_kinds.get(r["record_id"], [])).items():
            if not flagged:
                continue
            stats[name]["flagged_docs"] += 1
            stats[name]["flagged_and_html_permissive_docs"] += truth
            stats[name]["flagged_and_html_permissive_chars"] += r["text_chars"] * truth
    out = {"html_permissive_docs": truth_docs, "html_permissive_chars": truth_chars}
    for name, st in stats.items():
        out[name] = {
            **st,
            "share_html_confirmed": st["flagged_and_html_permissive_docs"] / max(st["flagged_docs"], 1),
            "recall_of_html_permissive_chars": st["flagged_and_html_permissive_chars"] / max(truth_chars, 1),
        }
    return out


def _host_coverage(host_rows: list[dict]) -> dict[str, float]:
    """Share of HTML-permissive characters held by the top-N hosts (host_rows sorted by that count)."""
    total = sum(r["cc_marked_permissive_chars"] for r in host_rows) or 1
    return {f"top_{n}": sum(r["cc_marked_permissive_chars"] for r in host_rows[:n]) / total for n in HOST_COVERAGE_TOPS}


def _candidate_rates(text: pa.Table, textscan_docs: int) -> dict[str, float]:
    """Share of all text-scanned documents each text rule would send to HTML confirmation."""
    counts: dict[str, int] = defaultdict(int)
    for kinds in text.column("text_licenses").to_pylist():
        for name, flagged in text_flags(kinds).items():
            counts[name] += flagged
    return {name: counts[name] / textscan_docs for name in TEXT_SIGNALS}


def report(output: str) -> None:
    scans = _read_scans(output).to_pylist()
    hosts: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    totals: dict[str, int] = defaultdict(int)
    for r in scans:
        marked = r["cc_rel"] or r["cc_meta"]
        flags = {
            "docs": 1,
            "chars": r["text_chars"],
            "cc_any_docs": bool(r["cc_any"]),
            "cc_marked_docs": bool(marked),
            "cc_marked_permissive_docs": _permissive(marked),
            "cc_marked_permissive_chars": r["text_chars"] if _permissive(marked) else 0,
            "cc_marked_restrictive_docs": bool(marked) and not _permissive(marked),
            **{f"{name}_docs": name in r["other"] for name in OTHER_MARKERS},
        }
        h = hosts[r["host"]]
        for key, value in flags.items():
            h[key] += int(value)
            totals[key] += int(value)
        for license_id in marked:
            h[f"license:{license_id}"] += 1
    host_rows = [
        {
            "host": host,
            **{k: v for k, v in h.items() if not k.startswith("license:")},
            "licenses": json.dumps({k.removeprefix("license:"): v for k, v in h.items() if k.startswith("license:")}),
        }
        for host, h in hosts.items()
    ]
    host_rows.sort(key=lambda r: (r["cc_marked_permissive_chars"], r["cc_any_docs"]), reverse=True)
    _write_parquet(pa.Table.from_pylist(host_rows), f"{output}/hosts.parquet")

    text = _read_textscan(output)
    sampled = text.filter(text.column("in_sampled_warc"))
    text_kinds = dict(
        zip(sampled.column("record_id").to_pylist(), sampled.column("text_licenses").to_pylist(), strict=True)
    )
    textscan_docs = sum(_read_json(str(p))["docs"] for p in StoragePath(f"{output}/textscan/*.stats.json").glob())
    summary = {
        "hosts": len(hosts),
        "hosts_with_permissive_marker": sum(1 for r in host_rows if r["cc_marked_permissive_docs"]),
        **totals,
        "cc_marked_permissive_tokens_est": totals["cc_marked_permissive_chars"] / CHARS_PER_TOKEN,
        "host_coverage_of_html_permissive_chars": _host_coverage(host_rows),
        "text_rules_vs_html": _compare(scans, text_kinds),
        "textscan_docs": textscan_docs,
        "candidate_rate_by_text_rule": _candidate_rates(text, textscan_docs),
        "top_hosts": host_rows[:50],
    }
    with StoragePath(f"{output}/summary.json").open("w") as fh:
        json.dump(summary, fh, indent=1)
    with StoragePath(f"{output}/top_hosts.jsonl").open("w") as fh:
        for r in host_rows[:TOP_HOSTS]:
            fh.write(json.dumps(r) + "\n")
    logger.info("report: %s", json.dumps({k: v for k, v in summary.items() if k != "top_hosts"}))


AUDIT_SIZE = 200
AUDIT_TEXT_CHARS = 800
AUDIT_AROUND_CHARS = 400
AUDIT_MAX_TAGS = 3
AUDIT_PATH_DEPTH = 8
_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
)


class _LicenseTagLocator(HTMLParser):
    """Records each rel="license" CC link with its element path and character offset in the page."""

    def __init__(self, page: str):
        super().__init__(convert_charrefs=True)
        self._line_starts = [0, *accumulate(len(line) for line in page.splitlines(keepends=True))]
        self._stack: list[str] = []
        self.found: list[dict] = []

    def handle_starttag(self, tag, attrs):
        attr = {k: v or "" for k, v in attrs}
        if tag in ("a", "link") and "license" in attr.get("rel", "").lower() and _CC_RE.search(attr.get("href", "")):
            line, col = self.getpos()
            self.found.append(
                {
                    "tag": self.get_starttag_text(),
                    "path": " > ".join(self._stack[-AUDIT_PATH_DEPTH:]),
                    "offset": self._line_starts[line - 1] + col,
                }
            )
        if tag in _VOID_TAGS:
            return
        label = tag
        if attr.get("id"):
            label += f"#{attr['id']}"
        if attr.get("class"):
            label += "." + ".".join(attr["class"].split()[:2])
        self._stack.append(label)

    def handle_endtag(self, tag):
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i].split("#")[0].split(".")[0] == tag:
                del self._stack[i:]
                return


def license_tag_evidence(page: str) -> list[dict]:
    """Up to AUDIT_MAX_TAGS rel="license" links: raw tag, element path, and the page text around each."""
    locator = _LicenseTagLocator(page)
    locator.feed(page)
    return [
        {"tag": f["tag"], "path": f["path"], "around": _context(page, f["offset"], f["offset"] + len(f["tag"]))}
        for f in locator.found[:AUDIT_MAX_TAGS]
    ]


_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_BLOCK_TAG_RE = re.compile(r"</?(?:p|div|li|td|tr|br|footer|section|aside|h[1-6]|span|small)\b[^>]*>", re.IGNORECASE)
_SEGMENT_SPLIT_RE = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-Z])")
_LICENSE_NAME_RE = re.compile(r"creative\s*commons|\bcc[\s-]?(?:by|0|zero)\b|public\s+domain", re.IGNORECASE)
_LICENSE_VERB_RE = re.compile(r"licen[cs]ed|available|released|distributed|published|dedicat|waive", re.IGNORECASE)
_LICENCE_MENTION_RE = re.compile(r"licen[cs]|creative\s*commons|public\s+domain|copyright", re.IGNORECASE)
MAX_STATEMENTS = 6
MAX_STATEMENT_CHARS = 300


def _text_segments(page: str) -> list[str]:
    text = _BLOCK_TAG_RE.sub("\n", _SCRIPT_STYLE_RE.sub(" ", page))
    text = html_lib.unescape(_TAG_RE.sub(" ", text))
    return [_SPACE_RE.sub(" ", segment).strip() for segment in _SEGMENT_SPLIT_RE.split(text)]


def license_statements(page: str) -> list[str]:
    """Visible-text segments of the page that name an open licence and say something is licensed under it."""
    found = []
    for segment in _text_segments(page):
        if _LICENSE_NAME_RE.search(segment) and _LICENSE_VERB_RE.search(segment) and segment not in found:
            found.append(segment[:MAX_STATEMENT_CHARS])
            if len(found) == MAX_STATEMENTS:
                break
    return found


def licence_mentions(page: str) -> list[str]:
    """Visible-text segments that mention a licence or copyright at all; carve-outs are searched here."""
    return [s for s in _text_segments(page) if _LICENCE_MENTION_RE.search(s)]


def _title(page: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", page, re.IGNORECASE | re.DOTALL)
    return _SPACE_RE.sub(" ", html_lib.unescape(m.group(1))).strip()[:200] if m else ""


# Hosts whose terms of service license every contributor's text (CC BY-SA); matched on exact domains so
# mirrors and lookalikes do not pass.
ALLOWLISTED_HOST_RE = re.compile(
    r"(^|\.)(wikipedia|wikisource|wikibooks|wikiquote|wiktionary|wikimedia|wikivoyage|wikinews|wikiversity"
    r"|mediawiki|wikidata)\.org$"
    r"|(^|\.)(stackoverflow|stackexchange|superuser|serverfault|askubuntu|mathoverflow|stackapps)\.(com|net)$"
)
# A sentence licensing this one article ("This is an open access article distributed under ...").
# Site-wide footers ("This work is licensed ...") are not accepted: sites often carry them over text
# they republish but do not own.
_ARTICLE_STATEMENT_RE = re.compile(
    r"\b(this is an? open[- ]access (article|paper)|open[- ]access:? this (article|paper)"
    r"|this (article|paper)( is an? open[- ]access (article|paper))?)"
    r"\s+(is |are )?(licensed|distributed|published|released|made available)\b",
    re.IGNORECASE,
)
_CARVEOUT_RE = re.compile(
    r"unless (otherwise|stated|noted|mentioned|indicated)|except (where|as|for) |excluding|"
    r"otherwise (noted|stated|indicated|specified)|third[- ]party (material|content)|respective (owners|authors)|"
    r"copyright (is )?reserved",
    re.IGNORECASE,
)
# Library-proxy rewrites of another site's hostname ("0-www-mdpi-com.brum.beds.ac.uk").
_PROXY_HOST_RE = re.compile(r"(^|\.)0-|-(com|org|net|edu|gov)\.")
_RESTRICTIVE_RE = re.compile(r"non-?commercial|no-?deriv|\bby-nc|\bby-nd|\bnc-|\bnd\b", re.IGNORECASE)
_WIKI_FOOTER_RE = re.compile(r"^(text|content) is available under", re.IGNORECASE)
_FORM_PATH_RE = re.compile(r"(^|> )form\b")


class Decision(StrEnum):
    ALLOWLISTED_HOST = "allowlisted host"
    ARTICLE_STATEMENT = "article-level statement"
    NOT_PERMISSIVE = "no permissive rel/meta licence"
    PROXY_HOST = "library proxy host"
    JSONLD_ONLY = "jsonld only"
    IN_FORM = "licence inside a form"
    NO_ARTICLE_STATEMENT = "no article-level statement"
    CARVEOUT = "carve-out"
    RESTRICTIVE_MENTION = "NC/ND mentioned"
    WIKI_MIRROR_FOOTER = "wiki footer off allowlist"
    ALL_RIGHTS_RESERVED = "all rights reserved"


ACCEPT = frozenset({Decision.ALLOWLISTED_HOST, Decision.ARTICLE_STATEMENT})


def license_decision(host: str, page: str, cc_rel: list[str], cc_meta: list[str], other: list[str]) -> Decision:
    """High-precision rule deciding whether a page's main text is permissively licensed (see ACCEPT)."""
    if not _permissive(cc_rel or cc_meta):
        return Decision.NOT_PERMISSIVE
    if ALLOWLISTED_HOST_RE.search(host):
        return Decision.ALLOWLISTED_HOST
    if _PROXY_HOST_RE.search(host):
        return Decision.PROXY_HOST
    if not cc_rel and not [t for t in _META_TAG_RE.findall(page) if _CC_RE.search(t)]:
        return Decision.JSONLD_ONLY
    if any(_FORM_PATH_RE.search(t["path"]) for t in license_tag_evidence(page)):
        return Decision.IN_FORM
    statements = license_statements(page)
    if not any(_ARTICLE_STATEMENT_RE.search(s) for s in statements):
        return Decision.NO_ARTICLE_STATEMENT
    if any(_CARVEOUT_RE.search(s) for s in licence_mentions(page)):
        return Decision.CARVEOUT
    if any(_RESTRICTIVE_RE.search(s) for s in statements):
        return Decision.RESTRICTIVE_MENTION
    if any(_WIKI_FOOTER_RE.search(s) for s in statements):
        return Decision.WIKI_MIRROR_FOOTER
    if "all_rights_reserved" in other:
        return Decision.ALL_RIGHTS_RESERVED
    return Decision.ARTICLE_STATEMENT


def _permissive_pages(output: str) -> list[dict]:
    pages = []
    for f in sorted(str(p) for p in StoragePath(f"{output}/scans/*.parquet").glob()):
        table = _read_parquet(f)
        pages.extend(
            r for r in (table.to_pylist() if table.num_rows else []) if _permissive(r["cc_rel"] or r["cc_meta"])
        )
    return pages


def _audit_rows(output: str, pages: list[dict]) -> list[dict]:
    release_of = {r[WARC_PATH_FIELD]: r["release_file"] for r in _read_parquet(f"{output}/sample.parquet").to_pylist()}
    rows = []
    for r in pages:
        text = (
            _read_parquet(
                release_of[r[WARC_PATH_FIELD]], columns=["text"], filters=[("record_id", "==", r["record_id"])]
            )
            .column("text")[0]
            .as_py()
        )
        meta_tags = [t for t in _META_TAG_RE.findall(r["html"]) if _CC_RE.search(t)]
        rows.append(
            {
                "record_id": r["record_id"],
                "url": r["url"],
                "host": r["host"],
                "crawl": r["crawl"],
                "title": _title(r["html"]),
                "cc_rel": r["cc_rel"],
                "cc_meta": r["cc_meta"],
                "rel_tags": license_tag_evidence(r["html"]),
                "statements": license_statements(r["html"]),
                "meta_tags": meta_tags[:AUDIT_MAX_TAGS],
                "jsonld": _JSONLD_LICENSE_RE.findall(r["html"])[:AUDIT_MAX_TAGS],
                "other_markers": r["other"],
                "text_chars": r["text_chars"],
                "text_start": text[:AUDIT_TEXT_CHARS],
            }
        )
    return rows


def _write_jsonl(rows: list[dict], path: str) -> None:
    with StoragePath(path).open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def audit(output: str, size: int) -> None:
    """Seeded uniform sample of HTML-permissive pages with the evidence a reviewer needs."""
    pages = _permissive_pages(output)
    rows = _audit_rows(output, random.Random(SEED).sample(pages, size))
    _write_jsonl(rows, f"{output}/audit/sample_{size}.jsonl")
    logger.info("audit: %d of %d HTML-permissive pages written", len(rows), len(pages))


def validate(output: str, size: int, round_index: int) -> None:
    """Apply license_decision to every HTML-permissive page; sample held-out rule-accepted pages.

    The sample excludes allowlisted hosts and every page in an earlier audit or validation sample.
    """
    pages = _permissive_pages(output)
    reviewed = {
        r["record_id"]
        for path in StoragePath(f"{output}/audit/*.jsonl").glob()
        if not str(path).endswith(f"/validate{round_index}_{size}.jsonl")
        for r in _read_jsonl_rows(str(path))
    }
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    accepted = []
    for r in pages:
        decision = license_decision(r["host"], r["html"], r["cc_rel"], r["cc_meta"], r["other"])
        counts[decision][0] += 1
        counts[decision][1] += r["text_chars"]
        if decision == Decision.ARTICLE_STATEMENT and r["record_id"] not in reviewed:
            accepted.append(r)
    sampled = random.Random(SEED + round_index).sample(accepted, min(size, len(accepted)))
    _write_jsonl(_audit_rows(output, sampled), f"{output}/audit/validate{round_index}_{size}.jsonl")
    summary = {str(k): {"docs": v[0], "chars": v[1]} for k, v in sorted(counts.items(), key=lambda kv: -kv[1][1])}
    with StoragePath(f"{output}/audit/decisions{round_index}.json").open("w") as fh:
        json.dump(summary, fh, indent=1)
    logger.info("validate: %d held-out accepted pages, sampled %d; decisions %s", len(accepted), len(sampled), summary)


def _accepted_docs(warc_path: str, urls: dict[str, str]) -> tuple[dict[str, int], list[dict]]:
    """Licence decisions for the Atlantic-CC docs (``record_id -> url``) of one WARC.

    Returns per-decision counts and, for accepted docs, the licence evidence (no text, no HTML).
    """
    counts: dict[str, int] = defaultdict(int)
    accepted = []
    for chunk in _decode_one_warc_stream(CC_BUCKET_PREFIX + warc_path):
        for record in chunk:
            url = urls.get(record["doc_id"])
            if url is None:
                continue
            counts["found"] += 1
            page = record["html"]
            signals = license_signals(page)
            host = host_of(url)
            decision = license_decision(host, page, signals.cc_rel, signals.cc_meta, signals.other)
            counts[str(decision)] += 1
            if decision in ACCEPT:
                accepted.append(
                    {
                        "record_id": record["doc_id"],
                        "host": host,
                        "decision": str(decision),
                        "licenses": signals.cc_rel or signals.cc_meta,
                        "license_statements": license_statements(page),
                    }
                )
    counts["docs"] = len(urls)
    return counts, accepted


def _subset_rows(release_file: str, accepted: list[dict]) -> pa.Table:
    """Accepted docs' release rows (text included) joined with their licence evidence."""
    evidence = {r["record_id"]: r for r in accepted}
    docs = _read_parquet(
        release_file,
        columns=["record_id", "url", "crawl", WARC_PATH_FIELD, "text"],
        filters=[("record_id", "in", list(evidence))],
    )
    return pa.Table.from_pylist([{**doc, **evidence[doc["record_id"]]} for doc in docs.to_pylist()])


def _extract_path(output: str, warc_path: str) -> str:
    return f"{output}/subset/{_warc_path_hash(CC_BUCKET_PREFIX + warc_path)}.parquet"


def extract_warc(output: str, release_file: str, warc_path: str) -> dict[str, int]:
    """Write the accepted Atlantic-CC rows of one sampled WARC; a stats JSON written last marks it done."""
    out = _extract_path(output, warc_path)
    stats_path = out.removesuffix(".parquet") + ".stats.json"
    if StoragePath(stats_path).exists():
        return {}
    meta = _read_parquet(release_file, columns=["record_id", "url"], filters=[(WARC_PATH_FIELD, "==", warc_path)])
    counts, accepted = _accepted_docs(warc_path, dict(zip(*meta.columns, strict=True)))
    if accepted:
        _write_parquet(_subset_rows(release_file, accepted), out)
    with StoragePath(stats_path).open("w") as fh:
        json.dump({"release_file": release_file, "warc_path": warc_path, **counts}, fh)
    return counts


def extract(output: str, part: int, num_parts: int, workers: int) -> None:
    todo = _read_parquet(f"{output}/sample.parquet").to_pylist()[part::num_parts]
    totals: dict[str, int] = defaultdict(int)
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as ex:
        futures = [ex.submit(extract_warc, output, r["release_file"], r[WARC_PATH_FIELD]) for r in todo]
        for done, future in enumerate(as_completed(futures), 1):
            for key, value in future.result().items():
                totals[key] += value
            if done % 200 == 0:
                logger.info(
                    "extracted %d/%d WARCs in %.0f s: %s", done, len(todo), time.monotonic() - start, dict(totals)
                )
    logger.info("extract part %d/%d done: %d WARCs, %s", part, num_parts, len(todo), dict(totals))


def _release_tag(release_file: str) -> str:
    crawl, name = release_file.split("/")[-2:]
    return f"{crawl.removeprefix('crawl=')}-{name.removesuffix('.parquet')}"


def _warc_result(output: str, warc_path: str, urls: dict[str, str]) -> dict:
    """Decisions for one WARC, checkpointed to GCS so a preempted release file resumes per WARC.

    A WARC that still fails after the decoder's retries is recorded as failed (and skipped) rather than
    stopping its release file; the next run of ``full`` retries it.
    """
    path = f"{output}/warcs/{_warc_path_hash(CC_BUCKET_PREFIX + warc_path)}.json"
    if StoragePath(path).exists():
        result = _read_json(path)
        if not result["counts"].get("failed_warcs"):
            return result
    try:
        counts, accepted = _accepted_docs(warc_path, urls)
        result = {"warc_path": warc_path, "counts": counts, "accepted": accepted}
    except RuntimeError as e:
        logger.warning("WARC failed, recorded for re-run: %s: %s", warc_path, e)
        result = {"warc_path": warc_path, "counts": {"failed_warcs": 1, "docs": len(urls)}, "accepted": []}
    with StoragePath(path).open("w") as fh:
        json.dump(result, fh)
    return result


def extract_release_file(output: str, release_file: str) -> dict[str, int]:
    """Licence-filter every WARC of one release file and write its accepted rows as one parquet.

    The release file is read twice (ids and urls first, then text for accepted rows only); its rows
    are not grouped by WARC, so reading it per WARC would re-read the whole file each time. A finished
    file is skipped unless some of its WARCs failed; those are retried and the file rewritten.
    """
    tag = _release_tag(release_file)
    stats_path = f"{output}/subset/{tag}.stats.json"
    if StoragePath(stats_path).exists() and not _read_json(stats_path).get("failed_warcs"):
        return {}
    meta = _read_parquet(release_file, columns=["record_id", "url", WARC_PATH_FIELD]).to_pylist()
    urls_by_warc: dict[str, dict[str, str]] = defaultdict(dict)
    for r in meta:
        urls_by_warc[r[WARC_PATH_FIELD]][r["record_id"]] = r["url"]
    counts: dict[str, int] = defaultdict(int)
    accepted = []
    for warc_path in sorted(urls_by_warc):
        result = _warc_result(output, warc_path, urls_by_warc[warc_path])
        for key, value in result["counts"].items():
            counts[key] += value
        accepted.extend(result["accepted"])
    if accepted:
        rows = _subset_rows(release_file, accepted)
        counts["accepted_chars"] = pc.sum(pc.utf8_length(rows.column("text"))).as_py()
        _write_parquet(rows, f"{output}/subset/{tag}.parquet")
    counts["warcs"] = len(urls_by_warc)
    with StoragePath(stats_path).open("w") as fh:
        json.dump({"release_file": release_file, **counts}, fh)
    return counts


def full(output: str, part: int, num_parts: int, workers: int) -> None:
    """Licence-filter every clean release file (this host's share of them)."""
    with StoragePath(CLEAN_PATHS).open("rb") as fh:
        keys = gzip.decompress(fh.read()).decode().split()
    random.Random(SEED).shuffle(keys)
    todo = [_release_file(k) for k in keys[part::num_parts]]
    totals: dict[str, int] = defaultdict(int)
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as ex:
        futures = [ex.submit(extract_release_file, output, f) for f in todo]
        for done, future in enumerate(as_completed(futures), 1):
            for key, value in future.result().items():
                totals[key] += value
            logger.info("release files %d/%d in %.0f s: %s", done, len(todo), time.monotonic() - start, dict(totals))
    logger.info("full part %d/%d done: %d release files, %s", part, num_parts, len(todo), dict(totals))


# Most to least restrictive: a page linking several licences gets the most restrictive one.
LICENSE_FAMILIES = {"by-sa": "CC-BY-SA", "by": "CC-BY", "zero": "CC0", "mark": "PDM"}
SHARD_CHARS = 1_000_000_000  # ~0.5 GB of zstd parquet per shard
RELEASE_COLUMNS = [
    "record_id",
    "url",
    "crawl",
    WARC_PATH_FIELD,
    "text",
    "fasttext_score",
    "pooled_prob",
    "modernbert_prob",
    "exact_copies",
    "fuzzy_cluster_size",
    "decon_matches",
]
# Release columns not in the subset files; reading only these skips each release file's text.
SCORE_COLUMNS = [
    "fasttext_score",
    "pooled_prob",
    "modernbert_prob",
    "exact_copies",
    "fuzzy_cluster_size",
    "decon_matches",
]
SHARD_READ_THREADS = 32
# ~30 MB compressed row groups with a page index: the Hugging Face viewer reads at most 300 MB per scan.
RELEASE_ROW_GROUP_ROWS = 5_000


def license_family(license_ids: list[str]) -> str:
    """``["by-4.0", "by-sa-3.0"] -> "CC-BY-SA"``; fails on an empty list or a non-permissive id."""
    kinds = {license_kind(i) for i in license_ids}
    if not kinds or not kinds <= PERMISSIVE:
        raise ValueError(f"not a permissive licence set: {license_ids}")
    return next(name for kind, name in LICENSE_FAMILIES.items() if kind in kinds)


def _subset_stats(subset_file: str) -> dict:
    return {"subset_file": subset_file, **_read_json(subset_file.removesuffix(".parquet") + ".stats.json")}


def _shard_plan(output: str) -> list[list[dict]]:
    """Groups subset files' stats, in file-name order, into shards of about SHARD_CHARS text characters."""
    files = sorted(str(p) for p in StoragePath(f"{output}/subset/*.parquet").glob())
    with ThreadPoolExecutor(SHARD_READ_THREADS) as ex:
        stats = list(ex.map(_subset_stats, files))
    shards: list[list[dict]] = [[]]
    chars = 0
    for s in stats:
        if chars >= SHARD_CHARS:
            shards.append([])
            chars = 0
        shards[-1].append(s)
        chars += s["accepted_chars"]
    return shards


def _licensed_release_rows(subset: dict) -> pa.Table:
    """The accepted docs' full Atlantic-CC rows, plus their ``license`` family.

    Text and provenance come from the subset file; only the small score columns are read from the
    release file.
    """
    accepted = _read_parquet(subset["subset_file"], columns=[c for c in RELEASE_COLUMNS if c not in SCORE_COLUMNS])
    licences = _read_parquet(subset["subset_file"], columns=["licenses"]).column("licenses").to_pylist()
    ids = accepted.column("record_id").to_pylist()
    # pyarrow's native GCS reader is ~9x faster than an fsspec file object here and releases the GIL.
    filesystem, path = pafs.FileSystem.from_uri(subset["release_file"])
    scores = pq.read_table(
        path,
        filesystem=filesystem,
        partitioning=None,
        columns=["record_id", *SCORE_COLUMNS],
        filters=[("record_id", "in", ids)],
    )
    assert scores.num_rows == len(ids), f"{subset['subset_file']}: {scores.num_rows} release rows for {len(ids)} docs"
    position = {r: i for i, r in enumerate(scores.column("record_id").to_pylist())}
    scores = scores.take([position[r] for r in ids])  # align with the subset's row order
    for column in SCORE_COLUMNS:
        accepted = accepted.append_column(column, scores.column(column))
    licenses = pa.array([license_family(x) for x in licences], pa.string())
    return accepted.append_column("license", licenses).select([*RELEASE_COLUMNS, "license"])


def _write_shard(files: list[dict], path: str, stats_path: str) -> dict[str, dict[str, int]]:
    """Writes one release shard and its docs and chars per licence family, unless already written."""
    if StoragePath(stats_path).exists():
        return _read_json(stats_path)
    with ThreadPoolExecutor(SHARD_READ_THREADS) as ex:
        table = pa.concat_tables(ex.map(_licensed_release_rows, files))
    _write_parquet(table, path, row_group_size=RELEASE_ROW_GROUP_ROWS, write_page_index=True)
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"docs": 0, "chars": 0})
    lengths = pc.utf8_length(table.column("text")).to_pylist()
    for family, chars in zip(table.column("license").to_pylist(), lengths, strict=True):
        stats[family]["docs"] += 1
        stats[family]["chars"] += chars
    with StoragePath(stats_path).open("w") as fh:
        json.dump(stats, fh)
    return dict(stats)


def package(output: str, dest: str, workers: int) -> None:
    """Writes ``{dest}/data/train-*.parquet`` (Hugging Face layout) and ``{dest}/stats.json``.

    Each shard's stats go to ``{dest}/shard_stats/`` once it is written, so a preempted run resumes.
    """
    shards = _shard_plan(output)
    n = len(shards)
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"docs": 0, "chars": 0})
    with ProcessPoolExecutor(workers) as ex:
        futures = []
        for i, files in enumerate(shards):
            name = f"train-{i:05d}-of-{n:05d}"
            futures.append(
                ex.submit(_write_shard, files, f"{dest}/data/{name}.parquet", f"{dest}/shard_stats/{name}.json")
            )
        for future in as_completed(futures):
            for family, s in future.result().items():
                totals[family]["docs"] += s["docs"]
                totals[family]["chars"] += s["chars"]
    stats = {
        "shards": n,
        "docs": sum(s["docs"] for s in totals.values()),
        "chars": sum(s["chars"] for s in totals.values()),
        "by_license": dict(sorted(totals.items())),
    }
    stats["est_llama3_tokens"] = round(stats["chars"] / CHARS_PER_TOKEN)
    with StoragePath(f"{dest}/stats.json").open("w") as fh:
        json.dump(stats, fh, indent=2)
    logger.info("packaged %s", stats)


def _read_jsonl_rows(path: str) -> list[dict]:
    with StoragePath(path).open("r") as fh:
        return [json.loads(line) for line in fh]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "step", choices=["sample", "scan", "extract", "full", "package", "textscan", "report", "audit", "validate"]
    )
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--target-docs", type=int, default=TARGET_DOCS)
    parser.add_argument("--part", default="0/1", help="I/N: scan every N-th sampled WARC starting at I")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--dest", help="package: release directory (default {output}/hf)")
    parser.add_argument("--audit-size", type=int, default=AUDIT_SIZE)
    parser.add_argument("--round", type=int, default=2, help="validation round; seeds and names its sample")
    args = parser.parse_args()
    if args.step == "sample":
        sample(args.output, args.target_docs, args.workers)
    elif args.step == "scan":
        part, num_parts = (int(x) for x in args.part.split("/"))
        scan(args.output, part, num_parts, args.workers)
    elif args.step == "extract":
        part, num_parts = (int(x) for x in args.part.split("/"))
        extract(args.output, part, num_parts, args.workers)
    elif args.step == "full":
        part, num_parts = (int(x) for x in args.part.split("/"))
        full(args.output, part, num_parts, args.workers)
    elif args.step == "package":
        package(args.output, args.dest or f"{args.output}/hf", args.workers)
    elif args.step == "audit":
        audit(args.output, args.audit_size)
    elif args.step == "validate":
        validate(args.output, args.audit_size, args.round)
    elif args.step == "textscan":
        textscan(args.output, args.workers)
    else:
        report(args.output)


if __name__ == "__main__":
    main()
