"""Drive gc_cascade_c075_10k from labelling to a running swarm (laptop control plane, one round per ROUND).

1. Labels (us-central1 v5p-8): when shards lack a topic or quality done marker and no label job is live, submit a
   new wave. When every shard is labelled, cancel label jobs that never started.
2. Grid tokenize (us-central1 CPU): resubmit when the last one failed (at most MAX_TOKENIZE attempts).
3. Build (merge -> grid_store -> verify_grid_store) once labels and tokenize are done.
4. After the build: swarm coordinator in us-central1, then server-side store mirrors to us-east5 and us-east1
   (user-approved one-time copies) and a coordinator in each. Coordinators share indices via index_claims.
State: .cache/gc_rerun/gc_cascade_state.json. Never stops or relaunches a live job.
"""

import json
import math
import re
import subprocess
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import gcsfs

ROOT = Path("/Users/michaelryan/Documents/School/Stanford/Research/marin")
STATE = ROOT / ".cache/gc_rerun/gc_cascade_state.json"
DS = "gc_cascade_c075_10k"
SHORT = DS.replace("_", "-")
OB = "gs://marin-us-central1"
DOCS = "marin-us-central1/documents/atlantic_cc_dclm_pools/400m-1x/deduped_c075_decon-full-val-pooldf1000-codedf100"
TOPIC_DONE = f"marin-us-central1/datakit/cluster_assign/{DS}_gridv1/_done"
QUALITY_DONE = f"marin-us-central1/datakit/quality/{DS}_gridv1/_done"
STORE = f"datakit/store/{DS}_gridv1"
QUALITY_MODEL = "gs://marin-us-central1/datakit/quality_model/pooled_junkgate2"
MIRROR_REGIONS = ("us-east5", "us-east1")
ROUND = 900
SHARDS_PER_TASK = 5
MAX_TASKS = 64
MAX_TOKENIZE = 3
# Shards above ~575 MB gzip OOM at the 16g default (t2, 2026-11-14: the 14 largest, up to 623 MB, never finished):
# a worker holds a whole shard's token lists in memory before writing.
TOKENIZE_WORKER_RAM = "32g"
STORE_WORKERS = 128
LIVE = (1, 2, 3, 9)
FAILED = (5, 6, 7, 8)
EXCL = [
    "^\\.cache/", "^experiments/scaling_law_sweeps/dclm_core/custom_tasks/", "^vendor/evalchemy/", "^docs/",
    r"^mixtrends\.html$", "^scripts/ray_multihost_vllm/", r"^experiments/baseline_collection/[^/]*\.html$", "^tests/",
]  # fmt: skip


def log(msg: str) -> None:
    print(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {msg}", flush=True)


def query(sql: str) -> list[list[str]]:
    out = subprocess.run(
        ["uv", "run", "--no-sync", "iris", "--cluster", "marin", "query", sql],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    if out.returncode != 0:
        raise RuntimeError(f"iris query failed: {out.stderr[-300:]}")
    return [line.split() for line in out.stdout.splitlines() if line.strip().startswith("/michaelryan/")]


def shell(line: str, timeout: int = 1800) -> str:
    out = subprocess.run(
        ["zsh", "-c", f"set -a; source .env; set +a; {line}"], cwd=ROOT, capture_output=True, text=True,
        timeout=timeout,
    )  # fmt: skip
    return out.stdout + out.stderr


def quote(args: list[str]) -> str:
    return " ".join("'" + a.replace("'", "'\\''") + "'" for a in args)


def excludes() -> list[str]:
    return [x for e in EXCL for x in ("--exclude", e)]


def iris_run(name: str, region: str, flags: list[str], command: list[str]) -> bool:
    line = (
        "uv run --no-sync iris --cluster marin job run --no-wait "
        + quote(["--region", region, "--enable-extra-resources", "--job-name", name, *flags, *excludes()])
        + ' -e HF_TOKEN "$HF_TOKEN" -e WANDB_API_KEY "$WANDB_API_KEY" -- '
        + quote(command)
    )
    ok = f"/michaelryan/{name}" in shell(line, timeout=600)
    log(f"{'submitted' if ok else 'SUBMIT FAILED'} {name}")
    return ok


def job_states(prefix: str) -> dict[str, tuple[int, str]]:
    rows = query(f"SELECT job_id, state, COALESCE(started_at_ms, 0) FROM jobs WHERE job_id LIKE '{prefix}%'")
    return {r[0]: (int(r[1]), r[2]) for r in rows if len(r) == 3 and "/zephyr" not in r[0]}


def label_pending(fs: gcsfs.GCSFileSystem) -> list[str]:
    shards = {p.rsplit("/", 1)[1].removesuffix(".jsonl.gz") for p in fs.glob(f"{DOCS}/*.jsonl.gz")}
    if len(shards) != 334:
        raise RuntimeError(f"expected 334 shards, listed {len(shards)}")
    done = []
    for d in (TOPIC_DONE, QUALITY_DONE):
        done.append({p.rsplit("/", 1)[1] for p in fs.ls(d)} if fs.exists(d) else set())
    return sorted(shards - (done[0] & done[1]))


def coordinator(region: str) -> list[str]:
    ob = f"gs://marin-{region}"
    chain = (
        "set -euxo pipefail\n"
        f"python -m experiments.data_mixing.validate_grid_domains --corpus {DS} --region {region} "
        f"--output {ob}/metadata/olmix/{DS}/cells.json\n"
        f"exec python -m experiments.data_mixing.launch_olmix_swarm --corpus {DS} --region {region} --launch "
        "--index-start 0 --index-end 363 --child-priority interactive"
    )
    return ["bash", "-c", chain]


def round_once(state: dict, fs: gcsfs.GCSFileSystem) -> bool:
    """One pass; True when every stage is done."""
    # 1. Labels.
    pending = label_pending(fs)
    labels = job_states(f"/michaelryan/grid-{SHORT}-")
    live = [j for j, (st, _) in labels.items() if st in LIVE]
    started = sum(1 for st, start in labels.values() if st in LIVE and start != "0")
    if pending and not live:
        wave = f"tq{len(state['waves']) + 2}"
        tasks = max(8, min(MAX_TASKS, math.ceil(len(pending) / SHARDS_PER_TASK)))
        out = shell(
            "uv run --no-sync python -m experiments.baseline_collection.launch_grid label "
            + quote(["--dataset", DS, "--stages", "topic,quality", "--tasks", str(tasks), "--source", "native",
                     "--quality-model", QUALITY_MODEL, "--tpu", "v5p-8", "--region", "us-central1",
                     "--output-base", OB, "--submit-parallelism", "1", "--wave", wave, *excludes()])
        )  # fmt: skip
        landed = re.findall(r"submitted (\d+)/(\d+)", out)
        log(f"label wave {wave}: {tasks} tasks for {len(pending)} shards; {landed[-1] if landed else out[-300:]}")
        if landed and int(landed[-1][0]) > 0:
            state["waves"].append(wave)
    if not pending:
        for job, (st, start) in labels.items():
            if st == 1 and start == "0" and job not in state["cancelled"]:
                out = shell(f"uv run --no-sync iris --cluster marin job cancel --exact '{job}'", timeout=300)
                log(f"cancelled never-started label job {job} (all shards labelled): {'Cancelled' in out}")
                state["cancelled"].append(job)

    # 2. Grid tokenize.
    toks = job_states(f"/michaelryan/grid-tokenize-{SHORT}-t")
    tok_done = any(st == 4 for st, _ in toks.values())
    tok_live = any(st in LIVE for st, _ in toks.values())
    if not tok_done and not tok_live:
        if len(toks) >= MAX_TOKENIZE:
            log(f"TOKENIZE FAILED {len(toks)} times; not resubmitting: {sorted(toks)}")
        else:
            iris_run(f"grid-tokenize-{SHORT}-t{len(toks) + 1}", "us-central1",
                     ["--priority", "batch", "--max-retries", "3", "--cpu", "1", "--memory", "4GB"],
                     ["python", "-m", "experiments.baseline_collection.grid_tokenize", "--dataset", DS, "--source",
                      "native", "--compute-region", "us-central1", "--output-base", OB, "--max-workers", "64",
                      "--worker-ram", TOKENIZE_WORKER_RAM])  # fmt: skip

    # 3. Build.
    build_name = f"grid-build-{SHORT}"
    if not pending and tok_done and not state["build"]:
        build = (
            "set -euxo pipefail\n"
            f"python -m experiments.baseline_collection.grid_label merge --dataset {DS} --output-base {OB}\n"
            f"python -m experiments.baseline_collection.grid_store --dataset {DS} --source native --compute-region "
            f"us-central1 --output-base {OB} --max-workers {STORE_WORKERS} --resume\n"
            f"python -m experiments.baseline_collection.verify_grid_store --dataset {DS} --output-base {OB} "
            "--token-read-parallelism 8"
        )
        if iris_run(build_name, "us-central1", ["--priority", "batch", "--max-retries", "3", "--cpu", "4",
                                                "--memory", "24GB"], ["bash", "-c", build]):  # fmt: skip
            state["build"] = f"/michaelryan/{build_name}"
    build_state = job_states(state["build"]).get(state["build"], (None, ""))[0] if state["build"] else None
    if build_state in FAILED:
        log(f"BUILD FAILED: {state['build']} state {build_state}; not resubmitting")

    # 4. Coordinators and mirrors.
    if build_state == 4:
        for region in ("us-central1", *MIRROR_REGIONS):
            if region in state["coords"]:
                continue
            if region != "us-central1" and region not in state["mirrored"]:
                out = shell(
                    f"uv run --no-sync python -m experiments.fast_curation.mirror_cache --src {OB}/{STORE} "
                    f"--dst gs://marin-{region}/{STORE}", timeout=4 * 3600,
                )  # fmt: skip
                ok = "MIRROR_VERIFIED" in out
                log(f"mirror {region}: {'MIRROR_VERIFIED' if ok else 'FAILED ' + out[-400:]}")
                if not ok:
                    continue
                state["mirrored"].append(region)
            name = f"olmix-coord-{DS}-{region}"
            if iris_run(name, region, ["--priority", "interactive", "--no-preemptible", "--extra", "cpu", "--cpu", "2",
                                       "--memory", "6GB"], coordinator(region)):  # fmt: skip
                state["coords"].append(region)

    log(
        f"labels: {334 - len(pending)}/334 shards done, {len(live)} jobs live ({started} started), waves "
        f"{['tq1', *state['waves']]}; tokenize {sorted((j.rsplit('-', 1)[1], s) for j, (s, _) in toks.items())}; "
        f"build {state['build']} state {build_state}; mirrored {state['mirrored']}; coords {state['coords']}"
    )
    return len(state["coords"]) == 1 + len(MIRROR_REGIONS)


def main() -> None:
    state = json.loads(STATE.read_text()) if STATE.exists() else {
        "waves": [], "cancelled": [], "build": None, "mirrored": [], "coords": [],
    }  # fmt: skip
    while True:
        try:
            fs = gcsfs.GCSFileSystem(skip_instance_cache=True)
            finished = round_once(state, fs)
            STATE.write_text(json.dumps(state, indent=1))
            if finished:
                log(f"ALL COORDINATORS SUBMITTED; store {OB}/{STORE}")
                return
        except Exception:  # Laptop sleep / network loss: log and retry next round, never exit early.
            log("round failed:\n" + traceback.format_exc()[-1500:])
        time.sleep(ROUND)


if __name__ == "__main__":
    main()
