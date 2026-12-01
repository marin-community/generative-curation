"""Drive resiliparse_c075_10k from labelling to a running swarm, entirely in us-central2 (laptop control plane).

1. Labels (us-central2 v4-8): when shards lack a topic or quality done marker and no label job is live, submit a
   new wave. When every shard is labelled, cancel label jobs that never started.
2. Grid tokenize (us-central2 CPU on v4 hosts): runs alongside the labels; resubmitted when the last one failed (at
   most MAX_TOKENIZE attempts).
3. Build (merge -> grid_store -> verify_grid_store) once labels and tokenize are done.
4. After the build: one swarm coordinator in us-central2 (v4-8 children). No mirrors: Resiliparse stays in
   us-central2.
State: .cache/gc_rerun/rslp_state.json. Never stops or relaunches a live job.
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
STATE = ROOT / ".cache/gc_rerun/rslp_state.json"
DS = "resiliparse_c075_10k"
SHORT = DS.replace("_", "-")
REGION = "us-central2"
OB = f"gs://marin-{REGION}"
DOCS = (
    "marin-us-central2/documents/baseline_resiliparse_10k_deduped/10364warcs_random/"
    "deduped_c075_decon-full-val-pooldf1000-codedf100"
)
NUM_SHARDS = 9126
TOPIC_DONE = f"marin-{REGION}/datakit/cluster_assign/{DS}_gridv1/_done"
QUALITY_DONE = f"marin-{REGION}/datakit/quality/{DS}_gridv1/_done"
STORE = f"datakit/store/{DS}_gridv1"
QUALITY_MODEL = f"{OB}/datakit/quality_model/pooled_junkgate2"  # md5-identical to the us-central1 copy
LABEL_TPU = "v4-8"
FIRST_WAVE = "v4a"  # launched by hand 2026-11-14 (512 tasks, fresh topic labels)
# Topic labels of docs whose (id, url) the paper's resiliparse_10k grid already labelled are reused
# (grid_topic_reuse; user OK 2026-11-14, validated before use); quality always runs fresh.
TOPIC_PREFILL = f"{OB}/datakit/topic_prefill/{DS}_from_resiliparse_10k"
ROUND = 900
SHARDS_PER_TASK = 72  # with the prefill the topic model only scores misses
MAX_TASKS = 128
MAX_TOKENIZE = 3
STORE_WORKERS = 128
PAUSED_NATURAL = [
    ("10k-natural-resiliparse-c075-10k-r1", "resiliparse_c075_10k",
     ["9e+20-d1536-L16-B1024", "9e+20-d2432-L24-B256", "3e+20-d2432-L24-B64", "2e+20-d2432-L24-B64",
      "9e+19-d2432-L24-B32", "3e+20-d1536-L16-B256", "2e+20-d1536-L16-B128", "3e+20-d512-L6-B2048",
      "2e+20-d512-L6-B1024"]),
    ("10k-natural-gc-cascade-c075-10k-r3", "gc_cascade_c075_10k",
     ["9e+20-d2432-L24-B256", "3e+20-d2432-L24-B64", "2e+20-d2432-L24-B64", "9e+19-d2432-L24-B32",
      "3e+20-d1536-L16-B256"]),
]  # fmt: skip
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
        ["zsh", "-c", f"set -a; source .env; set +a; export IRIS_REVISION_DATE=$(date -u +%F); {line}"], cwd=ROOT, capture_output=True, text=True,
        timeout=timeout,
    )  # fmt: skip
    return out.stdout + out.stderr


def quote(args: list[str]) -> str:
    return " ".join("'" + a.replace("'", "'\\''") + "'" for a in args)


def excludes() -> list[str]:
    return [x for e in EXCL for x in ("--exclude", e)]


def iris_run(name: str, flags: list[str], command: list[str]) -> bool:
    line = (
        "uv run --no-sync iris --cluster marin job run --no-wait "
        + quote(["--region", REGION, "--enable-extra-resources", "--job-name", name, *flags, *excludes()])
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
    if len(shards) != NUM_SHARDS:
        raise RuntimeError(f"expected {NUM_SHARDS} shards, listed {len(shards)}")
    done = []
    for d in (TOPIC_DONE, QUALITY_DONE):
        done.append({p.rsplit("/", 1)[1] for p in fs.ls(d)} if fs.exists(d) else set())
    return sorted(shards - (done[0] & done[1]))


def coordinator() -> list[str]:
    chain = (
        "set -euxo pipefail\n"
        f"python -m experiments.data_mixing.validate_grid_domains --corpus {DS} --region {REGION} "
        f"--output {OB}/metadata/olmix/{DS}/cells.json\n"
        f"exec python -m experiments.data_mixing.launch_olmix_swarm --corpus {DS} --region {REGION} --launch "
        "--index-start 0 --index-end 363 --child-priority interactive --tpu-variant v4-8"
    )
    return ["bash", "-c", chain]


def round_once(state: dict, fs: gcsfs.GCSFileSystem) -> bool:
    """One pass; True when the coordinator is submitted."""
    # 1. Labels. The smoke job (grid-resiliparse-c075-10k-smoke-v4) shares the prefix; it is long finished.
    pending = label_pending(fs)
    labels = job_states(f"/michaelryan/grid-{SHORT}-")
    live = [j for j, (st, _) in labels.items() if st in LIVE]
    started = sum(1 for st, start in labels.values() if st in LIVE and start != "0")
    if pending and not live:
        wave = f"v4{chr(ord('b') + len(state['waves']))}"
        tasks = max(8, min(MAX_TASKS, math.ceil(len(pending) / SHARDS_PER_TASK)))
        out = shell(
            "uv run --no-sync python -m experiments.baseline_collection.launch_grid label "
            + quote(["--dataset", DS, "--stages", "topic,quality", "--tasks", str(tasks), "--source", "native",
                     "--quality-model", QUALITY_MODEL, "--tpu", LABEL_TPU, "--region", REGION,
                     "--output-base", OB, "--submit-parallelism", "1", "--wave", wave,
                     "--topic-prefill", TOPIC_PREFILL, *excludes()]),
            timeout=6 * 3600,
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

    # 1b. Natural cells paused 2026-11-15 ~07:00Z (user OK) so the labels get the us-central2 v4 reservation.
    # Relaunch them once no label job is still waiting for a TPU (children outrank root jobs in the queue, so
    # earlier the pending cells would take every freed slice). Same run names -> they resume from checkpoints.
    if not state.get("relaunched") and (not pending or (live and started == len(live))):
        for coord, method, cells in PAUSED_NATURAL:
            line = (
                "uv run --no-sync iris --cluster marin job run "
                + quote([*excludes(), "--region", REGION, "--no-preemptible", "--priority", "interactive", "--cpu", "4",
                         "--memory", "2GB", "--no-wait", "--job-name", coord])
                + ' -e WANDB_API_KEY "$WANDB_API_KEY" -e HF_TOKEN "$HF_TOKEN" -- '
                + quote(["python", "experiments/scaling_law_sweeps/launch_10k_natural.py", "--methods", method,
                         "--widths", "512", "1536", "2432", "--max-budget", "9e20", "--allowed-regions", REGION,
                         "--child-priority", "interactive", "--only", *cells])
            )  # fmt: skip
            ok = f"/michaelryan/{coord}" in shell(line, timeout=600)
            log(f"{'relaunched' if ok else 'RELAUNCH FAILED'} paused natural cells: {coord} ({len(cells)} cells)")
        state["relaunched"] = True

    # 2. Grid tokenize (default 16g workers: these shards are ~50 MB, far below the size that OOMs).
    toks = job_states(f"/michaelryan/grid-tokenize-{SHORT}-t")
    tok_done = any(st == 4 for st, _ in toks.values())
    tok_live = any(st in LIVE for st, _ in toks.values())
    if not tok_done and not tok_live:
        if len(toks) >= MAX_TOKENIZE:
            log(f"TOKENIZE FAILED {len(toks)} times; not resubmitting: {sorted(toks)}")
        else:
            iris_run(f"grid-tokenize-{SHORT}-t{len(toks) + 1}",
                     ["--priority", "batch", "--max-retries", "3", "--cpu", "1", "--memory", "4GB"],
                     ["python", "-m", "experiments.baseline_collection.grid_tokenize", "--dataset", DS, "--source",
                      "native", "--compute-region", REGION, "--output-base", OB, "--max-workers", "64"])  # fmt: skip

    # 3. Build.
    # r2: the first build OOM-killed reducers at reduce_shards=512 (1151 planned keys, up to 11 GB per
    # reduce shard). With --resume only the ~150 unfinished keys reshuffle; 4096 shards keep each alone.
    build_name = f"grid-build-{SHORT}-r2"
    if not pending and tok_done and not state["build"]:
        build = (
            "set -euxo pipefail\n"
            f"python -m experiments.baseline_collection.grid_label merge --dataset {DS} --output-base {OB}\n"
            f"python -m experiments.baseline_collection.grid_store --dataset {DS} --source native --compute-region "
            f"{REGION} --output-base {OB} --max-workers {STORE_WORKERS} --reduce-shards 4096 --resume\n"
            f"python -m experiments.baseline_collection.verify_grid_store --dataset {DS} --output-base {OB}"
        )
        if iris_run(build_name, ["--priority", "batch", "--max-retries", "3", "--cpu", "4", "--memory", "24GB"],
                    ["bash", "-c", build]):  # fmt: skip
            state["build"] = f"/michaelryan/{build_name}"
    build_state = job_states(state["build"]).get(state["build"], (None, ""))[0] if state["build"] else None
    if build_state in FAILED:
        log(f"BUILD FAILED: {state['build']} state {build_state}; not resubmitting")

    # 4. Coordinator.
    if build_state == 4 and not state["coord"]:
        name = f"olmix-coord-{DS}-{REGION}"
        if iris_run(name, ["--priority", "interactive", "--no-preemptible", "--extra", "cpu", "--cpu", "2",
                           "--memory", "6GB"], coordinator()):  # fmt: skip
            state["coord"] = f"/michaelryan/{name}"

    log(
        f"labels: {NUM_SHARDS - len(pending)}/{NUM_SHARDS} shards done, {len(live)} jobs live ({started} started), "
        f"waves {[FIRST_WAVE, *state['waves']]}; tokenize "
        f"{sorted((j.rsplit('-', 1)[1], s) for j, (s, _) in toks.items())}; build {state['build']} state "
        f"{build_state}; coord {state['coord']}"
    )
    return bool(state["coord"])


def main() -> None:
    state = json.loads(STATE.read_text()) if STATE.exists() else {
        "waves": [], "cancelled": [], "build": None, "coord": None,
    }  # fmt: skip
    while True:
        try:
            fs = gcsfs.GCSFileSystem(skip_instance_cache=True, requests_timeout=120)  # a hung read once stalled the driver 20 h
            finished = round_once(state, fs)
            STATE.write_text(json.dumps(state, indent=1))
            if finished:
                log(f"COORDINATOR SUBMITTED; store {OB}/{STORE}")
                return
        except Exception:  # Laptop sleep / network loss: log and retry next round, never exit early.
            log("round failed:\n" + traceback.format_exc()[-1500:])
        time.sleep(ROUND)


if __name__ == "__main__":
    main()
