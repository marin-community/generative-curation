# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.fast_curation import license_scan
from experiments.fast_curation.license_scan import (
    Decision,
    _compare,
    host_of,
    license_decision,
    license_signals,
    license_statements,
    license_tag_evidence,
    text_signals,
)

FOOTER = '<footer><a rel="license" href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a></footer>'


def test_rel_license_link_is_marked():
    signals = license_signals(f"<html><body><p>Article</p>{FOOTER}</body></html>")
    assert signals.cc_rel == ["by-sa-4.0"]
    assert signals.cc_any == ["by-sa-4.0"]
    assert "CC BY-SA 4.0" in signals.context


def test_plain_cc_link_is_not_a_page_licence():
    page = '<p>Photo: <a href="http://creativecommons.org/licenses/by-nc/2.0/">CC BY-NC</a> &copy; 2020</p>'
    signals = license_signals(page)
    assert signals.cc_any == ["by-nc-2.0"]
    assert signals.cc_rel == []
    assert signals.cc_meta == []
    assert signals.other == ["copyright_symbol"]


def test_meta_and_jsonld_licences():
    page = (
        '<meta name="dcterms.license" content="https://creativecommons.org/publicdomain/zero/1.0/">'
        '<script type="application/ld+json">{"license": "https://creativecommons.org/licenses/by/4.0/"}</script>'
    )
    assert license_signals(page).cc_meta == ["by-4.0", "zero-1.0"]


def test_page_without_markers():
    signals = license_signals("<p>All Rights Reserved.</p>")
    assert signals.cc_any == []
    assert signals.context == ""
    assert signals.other == ["all_rights_reserved"]


def test_host_strips_www():
    assert host_of("https://WWW.Example.org/a?b=1") == "example.org"


def test_text_signals_reads_license_statements():
    text = (
        "Content is available under CC BY-SA 4.0 unless otherwise noted. "
        "This photo is licensed under a Creative Commons Attribution licence. Dedicated to the public domain."
    )
    assert text_signals(text) == ["by", "by-sa", "public-domain"]


def test_text_signals_ignores_unrelated_text():
    assert text_signals("We discussed the commons and a CC email list.") == []


def test_compare_counts_text_rules_against_html_truth():
    scans = [
        {"record_id": "a", "text_chars": 100, "cc_rel": ["by-4.0"], "cc_meta": []},
        {"record_id": "b", "text_chars": 300, "cc_rel": [], "cc_meta": ["by-sa-3.0"]},
        {"record_id": "c", "text_chars": 50, "cc_rel": ["by-nc-4.0"], "cc_meta": []},
        {"record_id": "d", "text_chars": 10, "cc_rel": [], "cc_meta": []},
    ]
    text_kinds = {"a": ["by"], "c": ["by-nc"], "d": ["public-domain"]}
    result = _compare(scans, text_kinds)
    assert result["html_permissive_chars"] == 400
    assert result["text_cc_permissive"]["flagged_docs"] == 1
    assert result["text_cc_permissive"]["recall_of_html_permissive_chars"] == 0.25
    assert result["text_cc_any"]["share_html_confirmed"] == 0.5
    assert result["text_public_domain"]["flagged_and_html_permissive_docs"] == 0


def test_license_tag_evidence_reports_element_path():
    page = (
        "<html><body><div id='content'><p>Body text.</p></div>\n"
        "<footer class='site-footer'><p>Text is available under "
        f"{FOOTER}</p></footer></body></html>"
    )
    [evidence] = license_tag_evidence(page)
    assert evidence["path"].endswith("footer.site-footer > p > footer")
    assert 'rel="license"' in evidence["tag"]
    assert "Text is available under" in evidence["around"]


def test_license_statements_finds_footer_sentence_without_tag_context():
    page = (
        '<html><head><link rel="license" href="https://creativecommons.org/licenses/by-sa/4.0/"></head>'
        "<body><p>Article body.</p><script>var x = 'creative commons licensed';</script>"
        "<div id='footer'>Text is available under the Creative Commons Attribution-ShareAlike License; "
        "additional terms may apply.</div></body></html>"
    )
    assert license_statements(page) == [
        "Text is available under the Creative Commons Attribution-ShareAlike License; additional terms may apply."
    ]


def _page(statement: str, tag_parent: str = "footer") -> str:
    return (
        f'<html><body><p>Article.</p><{tag_parent}><a rel="license" href="https://creativecommons.org/licenses/by/4.0/">'
        f"badge</a> {statement}</{tag_parent}></body></html>"
    )


def test_license_decision_accepts_article_statement_and_rejects_site_footer():
    article = _page("This is an open access article distributed under the Creative Commons Attribution License.")
    footer = _page("This work is licensed under a Creative Commons Attribution 4.0 International License.")
    assert license_decision("journal.example", article, ["by-4.0"], [], []) == Decision.ARTICLE_STATEMENT
    assert license_decision("blog.example", footer, ["by-4.0"], [], []) == Decision.NO_ARTICLE_STATEMENT


def test_license_decision_rejects_object_scoped_carveout_and_form_licences():
    obj = _page("Spool Clamp by someone is licensed under the Creative Commons Attribution license.")
    carve = _page(
        "Open Access This article is licensed under a Creative Commons Attribution 4.0 International License. "
        "The images or other third party material in this article are included in the article's licence."
    )
    form = _page("This work is licensed under a Creative Commons Attribution License.", tag_parent="form")
    assert license_decision("a.example", obj, ["by-4.0"], [], []) == Decision.NO_ARTICLE_STATEMENT
    assert license_decision("a.example", carve, ["by-4.0"], [], []) == Decision.CARVEOUT
    assert license_decision("a.example", form, ["by-4.0"], [], []) == Decision.IN_FORM


def test_license_decision_allowlist_is_exact_domain():
    page = _page("Text is available under the Creative Commons Attribution-ShareAlike License.")
    assert license_decision("en.wikipedia.org", page, ["by-sa-4.0"], [], []) == Decision.ALLOWLISTED_HOST
    assert license_decision("wikipedia.org.mirror.example", page, ["by-sa-4.0"], [], []) != Decision.ALLOWLISTED_HOST


def test_license_decision_rejects_library_proxy_hosts():
    page = _page("This is an open access article distributed under the Creative Commons Attribution License.")
    assert license_decision("0-www-mdpi-com.brum.beds.ac.uk", page, ["by-4.0"], [], []) == Decision.PROXY_HOST
    assert license_decision("mdpi.com", page, ["by-4.0"], [], []) == Decision.ARTICLE_STATEMENT


ARTICLE = _page("This is an open access article distributed under the Creative Commons Attribution License.")


def test_extract_release_file_keeps_accepted_text_and_resumes_per_warc(tmp_path, monkeypatch):
    release = tmp_path / "crawl=CC-MAIN-2020-05" / "part-00001-of-00002.parquet"
    release.parent.mkdir()
    rows = [
        {"record_id": "a", "url": "https://journal.example/1", "crawl": "c", "warc_path": "w1", "text": "article"},
        {"record_id": "b", "url": "https://blog.example/2", "crawl": "c", "warc_path": "w1", "text": "blog"},
        {"record_id": "c", "url": "https://en.wikipedia.org/x", "crawl": "c", "warc_path": "w2", "text": "wiki"},
    ]
    pq.write_table(pa.Table.from_pylist(rows), release)
    pages = {"a": ARTICLE, "b": "<p>all rights reserved</p>", "c": ARTICLE, "x": ARTICLE}
    warcs = {"w1": ["a", "b", "x"], "w2": ["c"]}
    decoded = []

    def fake_stream(path):
        warc = path.removeprefix(license_scan.CC_BUCKET_PREFIX)
        decoded.append(warc)
        yield [{"doc_id": i, "html": pages[i]} for i in warcs[warc]]

    monkeypatch.setattr(license_scan, "_decode_one_warc_stream", fake_stream)
    output = str(tmp_path / "out")
    license_scan._warc_result(output, "w2", {"c": "https://en.wikipedia.org/x"})  # checkpointed before a preemption
    decoded.clear()

    counts = license_scan.extract_release_file(output, str(release))

    assert decoded == ["w1"]
    assert counts["docs"] == 3 and counts["warcs"] == 2
    subset = pq.read_table(f"{output}/subset/CC-MAIN-2020-05-part-00001-of-00002.parquet").to_pylist()
    assert sorted((r["record_id"], r["text"], r["decision"]) for r in subset) == [
        ("a", "article", str(Decision.ARTICLE_STATEMENT)),
        ("c", "wiki", str(Decision.ALLOWLISTED_HOST)),
    ]
    stats = json.loads((tmp_path / "out/subset/CC-MAIN-2020-05-part-00001-of-00002.stats.json").read_text())
    assert stats["accepted_chars"] == len("article") + len("wiki")


def test_extract_release_file_retries_failed_warcs_on_the_next_run(tmp_path, monkeypatch):
    release = tmp_path / "crawl=CC-MAIN-2020-05" / "part-00001-of-00002.parquet"
    release.parent.mkdir()
    rows = [
        {"record_id": "a", "url": "https://journal.example/1", "crawl": "c", "warc_path": "w1", "text": "article"},
        {"record_id": "c", "url": "https://en.wikipedia.org/x", "crawl": "c", "warc_path": "w2", "text": "wiki"},
    ]
    pq.write_table(pa.Table.from_pylist(rows), release)
    attempts = []

    def fake_stream(path):
        warc = path.removeprefix(license_scan.CC_BUCKET_PREFIX)
        attempts.append(warc)
        if attempts == ["w1", "w2"]:
            raise RuntimeError("503 SlowDown")
        yield [{"doc_id": {"w1": "a", "w2": "c"}[warc], "html": ARTICLE}]

    monkeypatch.setattr(license_scan, "_decode_one_warc_stream", fake_stream)
    output = str(tmp_path / "out")

    assert license_scan.extract_release_file(output, str(release))["failed_warcs"] == 1
    retried = license_scan.extract_release_file(output, str(release))

    assert attempts == ["w1", "w2", "w2"]
    assert "failed_warcs" not in retried
    subset = pq.read_table(f"{output}/subset/CC-MAIN-2020-05-part-00001-of-00002.parquet")
    assert sorted(subset.column("record_id").to_pylist()) == ["a", "c"]
    assert license_scan.extract_release_file(output, str(release)) == {}


def test_license_family_takes_most_restrictive_and_rejects_non_permissive():
    assert license_scan.license_family(["by-4.0", "by-sa-3.0"]) == "CC-BY-SA"
    assert license_scan.license_family(["zero-1.0"]) == "CC0"
    for bad in ([], ["by-nc-4.0"], ["by-4.0", "by-nd-4.0"]):
        try:
            license_scan.license_family(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_package_joins_release_columns_and_license_family(tmp_path, monkeypatch):
    monkeypatch.setattr(license_scan, "SHARD_CHARS", 5)
    release = tmp_path / "release.parquet"
    docs = {"a": ("hello", ["by-sa-4.0"]), "b": ("wiki", ["by-4.0"]), "c": ("cc", ["zero-1.0", "by-4.0"])}
    release_rows = [
        {"record_id": rid, "url": "u", "crawl": "c", "warc_path": "w", "text": text, "fasttext_score": 0.5}
        | {"pooled_prob": 0.9, "modernbert_prob": None, "exact_copies": 1, "fuzzy_cluster_size": 2}
        | {"decon_matches": ["mmlu"] if rid == "b" else []}
        for rid, (text, _) in [*docs.items(), ("z", ("rejected", []))]
    ]
    pq.write_table(pa.Table.from_pylist(release_rows), release)
    output = tmp_path / "out"
    (output / "subset").mkdir(parents=True)
    for rid, (text, ids) in docs.items():
        row = {"record_id": rid, "url": "u", "crawl": "c", "warc_path": "w", "text": text, "licenses": ids}
        pq.write_table(pa.Table.from_pylist([row]), output / "subset" / f"{rid}.parquet")
        stats = {"release_file": str(release), "accepted_chars": len(text)}
        (output / "subset" / f"{rid}.stats.json").write_text(json.dumps(stats))

    license_scan.package(str(output), str(output / "hf"), workers=1)

    shards = sorted((output / "hf" / "data").iterdir())
    assert [p.name for p in shards] == ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]
    table = pa.concat_tables(pq.read_table(p) for p in shards)
    assert table.column_names == [*license_scan.RELEASE_COLUMNS, "license"]
    assert pq.ParquetFile(shards[0]).metadata.row_group(0).column(0).has_offset_index
    assert {r["record_id"]: (r["license"], r["decon_matches"]) for r in table.to_pylist()} == {
        "a": ("CC-BY-SA", []),
        "b": ("CC-BY", ["mmlu"]),
        "c": ("CC-BY", []),
    }
    stats = json.loads((output / "hf" / "stats.json").read_text())
    assert stats["docs"] == 3 and stats["by_license"]["CC-BY"] == {"docs": 2, "chars": 6}

    release.unlink()  # a resumed run must skip written shards rather than re-read their release files
    license_scan.package(str(output), str(output / "hf"), workers=1)
    assert json.loads((output / "hf" / "stats.json").read_text()) == stats
