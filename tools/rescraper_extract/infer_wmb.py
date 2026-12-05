"""Run the released ReScraper model on WebMainBench and keep the raw program of every page.

Same settings as ReScraper's inference/infer_pool.py: render the full raw HTML (webkit_txt), number the lines
(<lid:n>), skip prompts over 29,696 tokens, generate with T=1.0, top-p 1.0, 3,072 new tokens, no stop sequence.
The only difference: the raw program is saved, so to_preds.py can read either the <extract> step or the final text.

usage: python infer_wmb.py --wmb webmainbench.jsonl --model cx-cmu/ReScraper \
           --system-prompt <ReScraper>/prompts/student_system_stage2.txt --out raw_r0.jsonl --rank 0 --world 4
Needs vLLM and dripper==1.0.0 (MinerU-HTML, which provides the renderer), as in ReScraper's requirements/refiner.txt.
"""
import argparse, collections, json, os, re, signal
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument("--wmb", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--system-prompt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rank", type=int, default=0); ap.add_argument("--world", type=int, default=1)
ap.add_argument("--render-procs", type=int, default=8)
a = ap.parse_args()
MAX_LEN, MAX_NEW = 32768, 3072
MAX_PROMPT = MAX_LEN - MAX_NEW
SP = open(a.system_prompt, encoding="utf-8").read().strip()


def number_lines(t):
    return "\n".join(f"<lid:{i + 1}> {x}" for i, x in enumerate(x.strip() for x in t.split("\n") if x.strip()))


def webkit_txt(html):
    # renderer of infer_pool.py
    import dripper.process.simplify_html as sh
    from bs4 import BeautifulSoup
    from webpage_converter.convert import convert_html_to_structured_data
    sh.tags_to_remove = {"head", "style", "script", "noscript", "link", "meta", "iframe", "frame"}
    sh.ATTR_PATTERNS_TO_REMOVE = set()
    raw = convert_html_to_structured_data(html, output_format="txt")
    text = BeautifulSoup(raw, "html.parser").get_text(separator=" ")
    text = re.sub(r"\|+", " ", text)
    text = re.sub(r"^[\s\-\|]+$", "", text, flags=re.M)
    text = re.sub(r"\\([\$\*\[\]_`#])", r"\1", text)
    return "\n".join(l for l in (re.sub(r"\s+", " ", x).strip() for x in text.split("\n")) if l)


class Timeout(Exception):
    pass


def _init():
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(Timeout()))


def render(html, sec=60):
    signal.alarm(sec)
    try:
        return webkit_txt(html)
    except Exception:
        return None
    finally:
        signal.alarm(0)


recs = []
with open(a.wmb, encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i % a.world == a.rank:
            d = json.loads(line)
            recs.append((d["track_id"], d.get("html") or ""))
with Pool(a.render_procs, initializer=_init) as pool:
    rendered = pool.map(render, [h for _, h in recs], chunksize=8)

from vllm import LLM, SamplingParams

llm = LLM(model=a.model, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.85, enable_prefix_caching=True)
tok = llm.get_tokenizer()
sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=MAX_NEW, seed=a.rank)


def prompt_of(ninp):
    msgs = [{"role": "system", "content": SP}, {"role": "user", "content": ninp}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


stats, rows, prompts, idx = collections.Counter(), [], [], []
for (tid, html), txt in zip(recs, rendered):
    r = {"track_id": tid, "status": "ok", "ninp": None, "raw": None}
    if not html.strip():
        r["status"] = "empty_input"
    elif not txt or len(txt) < 20:
        r["status"] = "render_fail_or_empty"
    else:
        r["ninp"] = number_lines(txt)
        p = prompt_of(r["ninp"])
        if len(tok.encode(p)) > MAX_PROMPT:
            r["status"] = "too_long"
        else:
            prompts.append(p); idx.append(len(rows))
    stats[r["status"]] += 1; rows.append(r)
for j, o in zip(idx, llm.generate(prompts, sp, use_tqdm=False)):
    rows[j]["raw"] = o.outputs[0].text
    if o.outputs[0].finish_reason == "length":
        stats["hit_max_new"] += 1
tmp = a.out + ".tmp"
with open(tmp, "w", encoding="utf-8") as g:
    for r in rows:
        g.write(json.dumps(r, ensure_ascii=False) + "\n")
os.replace(tmp, a.out)
print(f"rank {a.rank} done {dict(stats)}", flush=True)
