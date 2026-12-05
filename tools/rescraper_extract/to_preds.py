"""Turn raw ReScraper programs (infer_wmb.py) into prediction files for score_wmb_rouge5.py.

Writes two files:
  <prefix>_extract.jsonl.gz  the <extract> step: its line removals applied to the <lid:n> rendering (extraction only);
  <prefix>_final.jsonl.gz    the final text, as infer_pool.py writes it (<delete> pages and skipped pages are empty).

usage: RESCRAPER_ROOT=<ReScraper repo> python to_preds.py <prefix> raw_r0.jsonl raw_r1.jsonl ...
"""
import collections, gzip, json, os, sys

sys.path.insert(0, os.path.join(os.environ["RESCRAPER_ROOT"], "lib"))
import editops as E  # noqa: E402
import rescraper_ops as X  # noqa: E402

DEC_LEAD = {"<keep>", "<edit>", "<delete>", "<rewrite>", "<clean>"}


def extract_text(raw, ninp):
    """<extract> line removals applied to the numbered input; the first line may be the decision tag."""
    ls = (raw or "").strip().split("\n")
    if ls and ls[0].strip() in DEC_LEAD and len(ls) > 1:
        ls = ls[1:]
    if not ls or ls[0].strip() != "<extract>":
        return ""
    ops1, _, _ = X.parse_staged("\n".join(ls))
    return E.apply_ops(ninp, ops1) or ""


def final_text(raw, ninp):
    tag, text = X.body_from_prediction_dfirst(ninp, raw or "")
    return "" if tag == "<delete>" else (text or "")


prefix, paths = sys.argv[1], sys.argv[2:]
stats = collections.Counter()
with gzip.open(prefix + "_extract.jsonl.gz", "wt", encoding="utf-8") as ge, \
        gzip.open(prefix + "_final.jsonl.gz", "wt", encoding="utf-8") as gf:
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            ext = fin = ""
            if r["status"] == "ok":
                try:
                    ext = extract_text(r["raw"], r["ninp"])
                except Exception:
                    stats["extract_parse_fail"] += 1
                try:
                    fin = final_text(r["raw"], r["ninp"])
                except Exception:
                    stats["final_parse_fail"] += 1
            stats[r["status"]] += 1
            stats["extract_empty"] += not ext.strip()
            stats["final_empty"] += not fin.strip()
            meta = {"track_id": r["track_id"]}
            ge.write(json.dumps({"text": ext, "metadata": meta}, ensure_ascii=False) + "\n")
            gf.write(json.dumps({"text": fin, "metadata": meta}, ensure_ascii=False) + "\n")
print(dict(stats))
