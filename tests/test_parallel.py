"""Tests that the sharded parallel decomposition matches the serial reference."""

import pytest

from parallel.workload import (
    WorkloadConfig,
    build_index,
    even_shards,
    make_corpus,
    make_queries,
    merge_topk,
    score_shard,
    serial_topk,
)


@pytest.fixture(scope="module")
def small_cfg() -> WorkloadConfig:
    return WorkloadConfig(num_docs=800, vocab_size=400, num_queries=8, seed=7)


def _ids(rankings):
    return [[doc_id for _, doc_id in row] for row in rankings]


def test_even_shards_partition_exactly():
    shards = even_shards(1000, 7)
    assert shards[0][0] == 0
    assert shards[-1][1] == 1000
    covered = sum(hi - lo for lo, hi in shards)
    assert covered == 1000
    # Contiguous, non-overlapping.
    for (_, hi), (lo, _) in zip(shards, shards[1:]):
        assert hi == lo


@pytest.mark.parametrize("num_shards", [1, 2, 3, 5, 8])
def test_sharded_scoring_matches_serial(small_cfg, num_shards):
    index = build_index(make_corpus(small_cfg))
    queries = make_queries(small_cfg)
    top_k = 10

    serial = merge_topk([serial_topk(index, queries, top_k)], top_k)

    shards = even_shards(small_cfg.num_docs, num_shards)
    partials = [score_shard(index, queries, lo, hi, top_k) for lo, hi in shards]
    merged = merge_topk(partials, top_k)

    assert _ids(merged) == _ids(serial)


def test_corpus_is_deterministic(small_cfg):
    a = make_corpus(small_cfg)
    b = make_corpus(small_cfg)
    assert all((x == y).all() for x, y in zip(a, b))
