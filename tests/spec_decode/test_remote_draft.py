# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu.spec_decode import remote_draft
from vllm_torchtpu.spec_decode.draft_server import DraftCache


class FakeEngine:
    def __init__(self):
        self.kv = {}
        self.steps = 0
        self.batches = []

    def collective_rpc(self, fn, args=()):
        if fn == "ssd_draft_cache_shape":
            return [(64, 4)]
        rows, copies, steps, top_count = args
        self.steps += steps
        for src, dst in copies:
            self.kv[dst] = self.kv[src].copy()
        output = {str(i): [] for i in range(len(rows))}
        for _ in range(steps):
            self.batches.append([tokens.copy() for tokens, _, _ in rows])
            next_rows = []
            for i, (tokens, computed, blocks) in enumerate(rows):
                for offset in range(computed):
                    assert self.kv[blocks[offset // 4]][offset % 4] == tokens[offset]
                for offset in range(computed, len(tokens)):
                    block = self.kv.setdefault(blocks[offset // 4], {})
                    block[offset % 4] = tokens[offset]
                best = tokens[-1] + 1
                alternatives = [tokens[-1] + 9 + j for j in range(top_count - 1)]
                output[str(i)].append([best, *alternatives])
                next_rows.append((tokens + [best], len(tokens), blocks))
            rows = next_rows
        return [output]


def test_draft_fork_hit_miss_and_release():
    engine = FakeEngine()
    cache = DraftCache(engine, 16, 32, 1)
    requests = cache.begin([("req", 0, 0, 3, [1, 2, 3])], [], 3)
    while cache.advance():
        pass
    tokens = cache.reply(requests)
    assert tokens == {"req": [4, 5, 6]}
    cache.prepare(requests["req"])
    while cache.advance():
        pass
    assert set(cache.requests["req"].branches) == {(0, 12), (1, 13), (2, 14), (3, 7)}

    steps = engine.steps
    requests = cache.begin([("req", 1, 2, 14, None)], [], 3)
    tokens = cache.reply(requests)
    assert tokens == {"req": [15, 16, 17]}
    assert engine.steps == steps
    assert cache.hits == 1

    cache.prepare(requests["req"])
    requests = cache.begin([("req", 2, 1, 19, None)], [], 3)
    while cache.advance():
        pass
    tokens = cache.reply(requests)
    assert tokens == {"req": [20, 21, 22]}
    assert cache.misses == 1
    assert cache.bonus_misses == 1
    cache.free("req")
    assert not cache.references
    assert len(set(cache.free_blocks)) == 63


def test_matching_partial_branch_is_promoted_ahead_of_other_lookahead():
    engine = FakeEngine()
    cache = DraftCache(engine, 8, 32, 1)
    requests = cache.begin([("a", 0, 0, 3, [1, 2, 3]), ("b", 0, 0, 9, [8, 9])], [], 3)
    for _ in range(3):
        assert cache.advance()
    for request in requests.values():
        cache.prepare(request)
    assert cache.advance()
    branch = requests["a"].branches[2, 14]
    computed = branch.computed

    verified = cache.begin([("a", 1, 2, 14, None)], [], 3)
    assert verified["a"].active is branch
    assert cache.unready_hits == 1
    assert cache.reply(verified) is None
    assert cache.reply(requests) == {"b": [10, 11, 12]}
    assert cache.advance()
    assert branch.computed == computed + 1
    assert engine.batches[-1][0] == [1, 2, 3, 4, 5, 14, 15]
    assert cache.advance()
    assert cache.reply(verified) == {"a": [15, 16, 17]}
    cache.begin([], ["a", "b"], 0)
    assert not cache.advance()
    assert not cache.references


def test_draft_replies_before_predicting_all_accepted_bonus():
    engine = FakeEngine()
    cache = DraftCache(engine, 16, 32, 1)
    requests = cache.begin([("req", 0, 0, 3, [1, 2, 3])], [], 3)
    for _ in range(2):
        assert cache.advance()
        assert cache.reply(requests) is None
    assert cache.advance()
    assert cache.reply(requests) == {"req": [4, 5, 6]}
    cache.prepare(requests["req"])
    assert all(accepted < 3 for accepted, _ in requests["req"].branches)

    verified = cache.begin([("req", 1, 3, 10, None)], [], 3)
    assert cache.bonus_pending_misses == 1
    assert verified["req"].active.computed == 5
    while cache.advance():
        pass
    assert cache.reply(verified) == {"req": [11, 12, 13]}
    assert len(engine.batches) == 6
    cache.free("req")
    assert not cache.references


def test_batched_draft_steps_preserve_kv_across_block_boundary():
    engine = FakeEngine()
    cache = DraftCache(engine, 16, 32, 0, batch_draft_steps=True)
    requests = cache.begin([("req", 0, 0, 3, [1, 2, 3])], [], 3)
    assert cache.advance()
    assert cache.reply(requests) == {"req": [4, 5, 6]}
    assert requests["req"].active.computed == 5
    assert len(requests["req"].active.blocks) == 2
    assert not cache.advance()

    verified = cache.begin([("req", 1, 3, 10, None)], [], 3)
    assert cache.advance()
    assert cache.reply(verified) == {"req": [11, 12, 13]}
    assert verified["req"].active.computed == 9
    assert len(verified["req"].active.blocks) == 3
    cache.free("req")
    assert not cache.references


def test_batched_foreground_resumes_one_lookahead_branch():
    engine = FakeEngine()
    cache = DraftCache(engine, 16, 32, 1, batch_draft_steps=True)
    requests = cache.begin([("a", 0, 0, 3, [1, 2, 3])], [], 3)
    assert cache.advance()
    assert cache.reply(requests) == {"a": [4, 5, 6]}
    requests = cache.begin([("a", 1, 2, 10, None)], [], 3)
    assert cache.advance()
    assert cache.reply(requests) == {"a": [11, 12, 13]}
    cache.prepare(requests["a"])
    assert set(requests["a"].branches) == {(2, 21)}
    assert cache.advance()
    assert cache.lookahead_tokens == 1
    branch = requests["a"].branches[2, 21]

    other = cache.begin([("b", 0, 0, 3, [1, 2, 3])], [], 3)
    assert cache.advance()
    assert cache.reply(other) == {"b": [4, 5, 6]}
    assert cache.lookahead_tokens == 1

    verified = cache.begin([("a", 2, 2, 21, None)], [], 3)
    assert verified["a"].active is branch
    assert cache.reused == 1
    assert cache.advance()
    assert cache.reply(verified) == {"a": [22, 23, 24]}
    cache.begin([], ["a", "b"], 0)
    assert not cache.references


def test_full_acceptance_bonus_from_committed_history_skips_extra_forward():
    cache = DraftCache(
        FakeEngine(), 8, 64, 1, batch_draft_steps=True, lookup_bonus=True
    )
    prompt = [10, 11, 12, 13, 14, 15, 42, 9, 10, 11, 12]
    requests = cache.begin([("r", 0, 0, 12, prompt)], [], 3)
    assert cache.advance()
    assert cache.reply(requests) == {"r": [13, 14, 15]}
    cache.prepare(requests["r"])
    assert set(requests["r"].branches) == {(3, 42)}
    assert not requests["r"].bonus_count
    assert cache.lookup_branches == 1
    cache.free("r")
    assert not cache.references


def test_missed_bonus_reuses_candidates_and_repairs_the_real_prefix():
    engine = FakeEngine()
    cache = DraftCache(
        engine, 8, 32, 4, batch_draft_steps=True, reuse_missed_branch=True
    )
    first = cache.begin([("r", 0, 0, 3, [1, 2, 3])], [], 3)
    assert cache.advance()
    assert cache.reply(first) == {"r": [4, 5, 6]}
    cache.prepare(first["r"])
    while cache.advance():
        pass
    assert len(first["r"].branches) == 4

    # Full acceptance with an unexpected bonus borrows only the token IDs.
    second = cache.begin([("r", 1, 3, 17, None)], [], 3)
    assert cache.reply(second) == {"r": [8, 9, 10]}
    assert second["r"].active.computed == 6
    assert cache.missed_branch_replies == 1
    assert cache.bonus_misses == 1
    cache.prepare(second["r"])
    assert cache.advance()
    assert engine.batches[-1] == [[1, 2, 3, 4, 5, 6, 17, 8, 9, 10]]
    assert set(second["r"].branches) == {(3, 11)}
    cache.free("r")
    assert not cache.references


@pytest.mark.parametrize(
    ("last_accepted", "expected"),
    [
        (None, {(3, 7), (3, 15), (2, 14), (1, 13)}),
        (2, {(2, 14), (2, 15), (3, 7), (1, 13)}),
    ],
)
def test_geometric_fanout_can_hit_an_alternate_bonus(last_accepted, expected):
    cache = DraftCache(
        FakeEngine(), 8, 32, 4, batch_draft_steps=True, geometric_fanout=True
    )
    requests = cache.begin([("r", 0, 0, 3, [1, 2, 3])], [], 3)
    assert cache.advance()
    assert cache.reply(requests) == {"r": [4, 5, 6]}
    request = requests["r"]
    request.last_accepted = last_accepted
    cache.prepare(request)
    while cache.advance():
        pass
    assert set(request.branches) == expected

    accepted = 3 if last_accepted is None else last_accepted
    verified = cache.begin([("r", 1, accepted, 15, None)], [], 3)
    assert cache.hits == 1
    assert cache.reply(verified) == {"r": [16, 17, 18]}
    cache.free("r")
    assert not cache.references
    assert sorted(cache.free_blocks) == list(range(1, 64))


def test_partial_branch_reply_keeps_full_next_round_budget():
    cache = DraftCache(
        FakeEngine(), 8, 32, 1, batch_draft_steps=True, reply_partial_branch=True
    )
    first = cache.begin([("r", 0, 0, 3, [1, 2, 3])], [], 3)
    assert cache.advance()
    cache.prepare(first["r"])
    assert cache.advance()  # Predict bonus 7 after accepting [4, 5, 6].
    assert cache.advance()  # Predict the first token 8 of the next draft.
    second = cache.begin([("r", 1, 3, 7, None)], [], 3)
    assert cache.reply(second) == {"r": [8]}
    assert cache.partial_branch_replies == 1
    cache.prepare(second["r"])
    while cache.advance():
        pass
    third = cache.begin([("r", 2, 1, 9, None)], [], 3)
    assert cache.reply(third) == {"r": [10, 11, 12]}
    cache.free("r")
    assert not cache.references


def test_partial_reply_releases_ready_request_first():
    cache = DraftCache(FakeEngine(), 1, 32, 0, batch_draft_steps=True)
    requests = cache.begin([("a", 0, 0, 1, [1]), ("b", 0, 0, 9, [9])], [], 3)
    assert cache.advance()
    assert cache.reply(requests) is None
    assert cache.reply(requests, partial=True) == {"a": [2, 3, 4]}
    assert set(requests) == {"b"}
    assert cache.advance()
    assert cache.reply(requests, partial=True) == {"b": [10, 11, 12]}
    assert not requests


def test_target_schedules_ready_draft_and_releases_expired_request(monkeypatch):
    import zmq
    from vllm.v1.request import RequestStatus

    from vllm_torchtpu.core import remote_draft_scheduler as scheduling

    class Socket:
        replies = iter([(8, {"b": [4, 5, 6]}), (9, {"a": [4, 5, 6]})])
        freed = []

        def recv_json(self, flags):
            reply = next(self.replies, None)
            if reply is None:
                raise zmq.Again()
            return reply

        def send_json(self, message, flags):
            self.freed.extend(message["free"])

    scheduler = scheduling.RemoteDraftScheduler.__new__(scheduling.RemoteDraftScheduler)
    scheduler._draft_socket = Socket()
    scheduler._draft_vocab = 32
    scheduler.current_step = 0
    scheduler.running = [
        SimpleNamespace(
            request_id=key,
            num_tokens=2,
            next_decode_eligible_step=0,
            status=RequestStatus.RUNNING,
            spec_token_ids=[],
        )
        for key in ("a", "b")
    ]
    scheduler.requests = {r.request_id: r for r in scheduler.running}
    scheduler._pending_drafts = {
        key: scheduling.PendingDraft(9, 0, 2, 3, 100) for key in ("a", "b")
    }
    scheduler._draft_history = {}
    clock = iter((99, 101))
    monkeypatch.setattr(scheduling, "monotonic", lambda: next(clock))

    def update(self, drafts):
        for key, tokens in zip(drafts.req_ids, drafts.draft_token_ids, strict=True):
            self.requests[key].spec_token_ids = tokens

    def schedule(self, throttle_prefills):
        self.current_step += 1
        ready = {
            r.request_id: r.spec_token_ids
            for r in self.running
            if self.current_step >= r.next_decode_eligible_step
        }
        return SimpleNamespace(
            ready=ready, finished_req_ids=set(), preempted_req_ids=set()
        )

    monkeypatch.setattr(scheduling.Scheduler, "update_draft_token_ids", update)
    monkeypatch.setattr(scheduling.Scheduler, "schedule", schedule)
    assert scheduler.schedule().ready == {"a": [4, 5, 6]}
    assert scheduler.requests["b"].next_decode_eligible_step == 0
    assert scheduler.schedule().ready == {"a": [4, 5, 6], "b": []}
    assert scheduler._draft_socket.freed == ["b"]


def test_target_sends_prompt_once_then_the_verified_outcome(monkeypatch):
    monkeypatch.setattr(
        remote_draft,
        "get_tp_group",
        lambda: SimpleNamespace(is_first_rank=True, broadcast_object=lambda rows: rows),
    )
    proposer = remote_draft.RemoteDraftProposer("ipc:///tmp/draft-test", 32, 32)
    calls = []

    def call(updates, finished, k):
        calls.append((updates, finished, k))
        return {"r": [4, 5, 6]}

    monkeypatch.setattr(proposer, "_call", call)
    proposer.propose(3, [[3]], np.array([3]), np.array([[1, 2, 3]]), ["r"])
    proposer.propose(
        3, [[4, 5, 10]], np.array([6]), np.array([[1, 2, 3, 4, 5, 10]]), ["r"]
    )
    proposer.forget({"r"})
    assert calls == [
        ([("r", 0, 0, 3, [1, 2, 3])], [], 3),
        ([("r", 1, 2, 10, None)], [], 3),
        ([], ["r"], 0),
    ]
