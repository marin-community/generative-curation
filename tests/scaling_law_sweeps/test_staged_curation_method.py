# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import jax
import pytest
from levanter.data.dataset import ListAsyncDataset
from levanter.data.mixture import MixtureDataset

from experiments.scaling_law_sweeps.build_sysprompt30b_dataset import S_PREFIX, S_SUFFIX, split_ab_rows
from experiments.scaling_law_sweeps.data_curation_math import (
    MIXTURE_BLOCK_SIZE,
    CacheStage,
    StagedCurationMethod,
)

BATCH = 32
SEQ_LEN = 4


def _three_stage(stage_seqs: tuple[int, int, int]) -> StagedCurationMethod:
    head, mid, tail = (n * SEQ_LEN for n in stage_seqs)
    return StagedCurationMethod(
        name="sched_bsb",
        tokenized_rel_path="tokenized/u1/",
        d_obs_tokens=head + mid + tail,
        head_tokens=head,
        later_stages=(CacheStage("tokenized/p/", mid), CacheStage("tokenized/u2/", tail)),
        pin_region="us-central1",
    )


@pytest.mark.asyncio
async def test_three_stage_schedule_serves_each_cache_once_in_order():
    """Run the method's schedule through Levanter's mixture: every sequence comes from the
    stage that owns its step, nothing repeats before the run's final partial mixture block,
    and each cache loses less than a block."""
    stage_seqs = (2 * MIXTURE_BLOCK_SIZE + 100, 3 * MIXTURE_BLOCK_SIZE + 7, 2 * MIXTURE_BLOCK_SIZE + 50)
    method = _three_stage(stage_seqs)
    names = ("u1", "p", "u2")
    datasets = {name: ListAsyncDataset([(name, i) for i in range(n)]) for name, n in zip(names, stage_seqs, strict=True)}
    starts = method.stage_start_steps(BATCH, SEQ_LEN)
    stages = [(s * BATCH, {n: float(n == name) for n in names}) for s, name in zip(starts, names, strict=True)]
    mixture = MixtureDataset(datasets, stages, block_size=MIXTURE_BLOCK_SIZE, key=jax.random.PRNGKey(0))

    total = method.train_steps_for(BATCH, SEQ_LEN) * BATCH
    served = await mixture.get_batch(list(range(total)))

    stage_ends = [s * BATCH for s in starts[1:]] + [total]
    for name, start, end in zip(names, (s * BATCH for s in starts), stage_ends, strict=True):
        assert {src for src, _ in served[start:end]} == {name}
    # The final partial block samples random slots of a whole block, so it may wrap.
    full_blocks = total // MIXTURE_BLOCK_SIZE * MIXTURE_BLOCK_SIZE
    assert len(set(served[:full_blocks])) == full_blocks
    for name, n in zip(names, stage_seqs, strict=True):
        distinct = len({item for item in served if item[0] == name})
        assert n - MIXTURE_BLOCK_SIZE < distinct <= n


def test_mixture_config_switches_caches_at_stage_starts():
    method = _three_stage((2 * MIXTURE_BLOCK_SIZE, 3 * MIXTURE_BLOCK_SIZE, MIXTURE_BLOCK_SIZE))
    config = method.as_lm_mixture_config("us-central1", batch_size=BATCH, seq_len=SEQ_LEN)

    steps_per_block = MIXTURE_BLOCK_SIZE // BATCH
    assert [step for step, _ in config.train_weights] == [0, 2 * steps_per_block, 5 * steps_per_block]
    active = [[k for k, w in weights.items() if w > 0] for _, weights in config.train_weights]
    assert active == [["sched_bsb"], ["sched_bsb__stage1"], ["sched_bsb__stage2"]]
    caches = [config.components[k[0]].cache_dir for k in active]
    assert caches == [
        "gs://marin-us-central1/tokenized/u1/",
        "gs://marin-us-central1/tokenized/p/",
        "gs://marin-us-central1/tokenized/u2/",
    ]


def _ab_row(doc_id: str, text: str, prompted: bool) -> str:
    conditioned = f"{S_PREFIX}prompt for {doc_id}{S_SUFFIX}{text}"
    return json.dumps(
        {
            "doc_id": doc_id,
            "text": text,
            "conditioned_text": conditioned,
            "mix_conditioned": prompted,
            "mixed_text": conditioned if prompted else text,
        }
    )


def test_schedule_split_partitions_mix50_documents():
    rows = [_ab_row(f"doc{i}", f"body {i}", prompted=i % 3 == 0) for i in range(60)]
    out = split_ab_rows(rows)

    docs = {name: [json.loads(r) for r in out[name]] for name in out}
    ids = [d["doc_id"] for split in docs.values() for d in split]
    assert sorted(ids) == sorted(f"doc{i}" for i in range(60))
    assert {d["doc_id"] for d in docs["P"]} == {f"doc{i}" for i in range(0, 60, 3)}
    assert all(d["text"].startswith(S_PREFIX) for d in docs["P"])
    assert not any(d["text"].startswith(S_PREFIX) for d in docs["U1"] + docs["U2"])
    assert docs["U1"] and docs["U2"]


def test_schedule_split_rejects_text_that_differs_from_mix50():
    row = json.loads(_ab_row("doc0", "body", prompted=True))
    row["mixed_text"] = row["text"]
    with pytest.raises(ValueError, match="mixed_text"):
        split_ab_rows([json.dumps(row)])
