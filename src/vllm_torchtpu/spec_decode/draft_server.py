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

"""Run a stateful standalone draft engine over same-host ZeroMQ IPC."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from itertools import chain
from time import monotonic

import torch
import zmq

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

logger = init_logger(__name__)


def _lookup_bonus(tokens: list[int], prefix: int, committed: int) -> int | None:
    ngram = 6
    if prefix < ngram or committed <= ngram:
        return None
    suffix = tokens[prefix - ngram : prefix]
    for end in range(min(prefix - 1, committed - 1), ngram - 1, -1):
        if tokens[end - 1] == suffix[-1] and tokens[end - ngram : end] == suffix:
            return tokens[end]
    return None


def _geometric_branch_counts(fanout: int, num_lengths: int) -> list[int]:
    # Integer weights in the ratio 1, 1/2, 1/4, ... with largest-remainder
    # rounding so the allocated counts sum to fanout.
    total_weight = (1 << num_lengths) - 1
    quotas = [
        divmod(fanout << shift, total_weight)
        for shift in range(num_lengths - 1, -1, -1)
    ]
    counts = [count for count, _ in quotas]
    remainder_order = sorted(range(num_lengths), key=lambda i: -quotas[i][1])
    for index in remainder_order[: fanout - sum(counts)]:
        counts[index] += 1
    return counts


def draft_cache_shape(worker):
    config = worker.model_runner.kv_cache_config
    if len(config.kv_cache_groups) != 1 or config.has_mamba_layers:
        raise ValueError("The draft server requires one attention KV group")
    return config.num_blocks, config.kv_cache_groups[0].kv_cache_spec.block_size


@torch.compile(backend="tpu", fullgraph=True, dynamic=False)
def _top_tokens(logits, count: int):
    return logits.topk(min(count, logits.shape[-1]), dim=-1).indices.to(torch.int32)


def draft_forward(worker, rows, copies, steps, top_count: int):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput

    runner = worker.model_runner
    sampling = SamplingParams(temperature=0.0, logprobs=1, ignore_eos=True)
    if copies:
        runner._apply_dense_kv_cache_block_copies(
            [KVCacheBlockCopy(*row) for row in copies]
        )
    selected, request_orders = [], []
    seed = None
    for step in range(steps):
        scheduler = SchedulerOutput.make_empty()
        scheduler.finished_req_ids = set(runner.requests)
        for index, (tokens, computed, blocks) in enumerate(rows):
            req_id = str(index)
            scheduler.scheduled_new_reqs.append(
                NewRequestData(
                    req_id, tokens, [], sampling, None, (blocks,), computed, None
                )
            )
            scheduler.num_scheduled_tokens[req_id] = len(tokens) - computed
        scheduler.total_num_scheduled_tokens = sum(
            scheduler.num_scheduled_tokens.values()
        )
        runner.execute_model(scheduler, draft_seed=seed)
        state = runner.execute_model_state
        assert state is not None and not state.top_tokens
        runner.execute_model_state = None
        order = list(runner.input_batch.req_ids)
        if steps == 1:
            pairs = [
                pair
                for logits, size in zip(
                    state.logits_list, state.num_reqs_list, strict=True
                )
                for pair in _top_tokens(logits, top_count).cpu().tolist()[:size]
            ]
            return {req_id: [pair] for req_id, pair in zip(order, pairs, strict=True)}
        predictions = [
            _top_tokens(logits, top_count)[:size]
            for logits, size in zip(state.logits_list, state.num_reqs_list, strict=True)
        ]
        tokens = predictions[0] if len(predictions) == 1 else torch.cat(predictions)
        # Enqueue the forward and KV writes before staging the next step.
        synchronize_tensors(tokens, wait=False)
        selected.append(tokens)
        request_orders.append(order)
        if step + 1 < steps:
            seed = tokens, {req_id: index for index, req_id in enumerate(order)}
            rows = [(ids + [0], len(ids), blocks) for ids, _, blocks in rows]

    output: dict[str, list[list[int]]] = {key: [] for key in request_orders[0]}
    for order, pairs in zip(
        request_orders, torch.stack(selected).cpu().tolist(), strict=True
    ):
        for req_id, pair in zip(order, pairs, strict=True):
            output[req_id].append(pair)
    return output


@dataclass
class Candidate:
    tokens: list[int]
    computed: int = 0
    blocks: list[int] = field(default_factory=list)
    outcome_tokens: list[list[int]] = field(default_factory=list)


@dataclass
class Request:
    round_id: int
    prefix_length: int
    k: int
    active: Candidate
    branches: dict[tuple[int, int], Candidate] = field(default_factory=dict)
    touched: float = field(default_factory=monotonic)
    bonus_count: int = 0
    last_accepted: int | None = None
    lookahead_k: int = 0

    def ready(self) -> bool:
        return len(self.active.tokens) >= self.prefix_length + self.k

    def proposals(self) -> list[int]:
        return self.active.tokens[self.prefix_length : self.prefix_length + self.k]


@dataclass
class PendingReply:
    envelope: list[bytes]
    requests: dict[str, Request]
    message_id: int | None = None


class DraftCache:
    def __init__(
        self,
        engine,
        batch_size: int,
        max_batch_tokens: int,
        fanout: int,
        max_model_len: int = 2048,
        *,
        batch_draft_steps: bool = False,
        reuse_missed_branch: bool = False,
        reply_partial_branch: bool = False,
        lookup_bonus: bool = False,
        geometric_fanout: bool = False,
    ):
        self.engine = engine
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.fanout = fanout
        self.batch_draft_steps = batch_draft_steps
        self.reuse_missed_branch = reuse_missed_branch
        self.reply_partial_branch = reply_partial_branch
        self.lookup_bonus = lookup_bonus
        self.geometric_fanout = geometric_fanout
        self.max_model_len = max_model_len
        shapes = engine.collective_rpc("ssd_draft_cache_shape")
        num_blocks, self.block_size = shapes[0]
        self.free_blocks = list(range(num_blocks - 1, 0, -1))
        self.references: Counter[int] = Counter()
        self.requests: dict[str, Request] = {}
        self.hits = 0
        self.misses = 0
        self.built = 0
        self.reused = 0
        self.lookahead_tokens = 0
        self.bonus_steps = 0
        self.missed_branch_replies = 0
        self.partial_branch_replies = 0
        self.lookup_branches = 0
        self.acceptance_misses = 0
        self.bonus_misses = 0
        self.bonus_pending_misses = 0
        self.unready_hits = 0

    def _allocate(self) -> int:
        block = self.free_blocks.pop()
        self.references[block] = 1
        return block

    def _release(self, candidate: Candidate) -> None:
        for block in candidate.blocks:
            self.references[block] -= 1
            if not self.references[block]:
                del self.references[block]
                self.free_blocks.append(block)

    def free(self, key: str) -> None:
        request = self.requests.pop(key, None)
        if request is not None:
            self._release(request.active)
            for candidate in request.branches.values():
                self._release(candidate)

    def _fork(self, source: Candidate, prefix: int, token: int) -> Candidate:
        computed = min(prefix, source.computed)
        num_blocks = (computed + self.block_size - 1) // self.block_size
        blocks = source.blocks[:num_blocks]
        self.references.update(blocks)
        return Candidate(source.tokens[:prefix] + [token], computed, blocks)

    def _step(self, candidates: list[Candidate], steps: int) -> list[list[list[int]]]:
        rows, copies = [], []
        for candidate in candidates:
            end = len(candidate.tokens) + steps - 1
            for offset in range(candidate.computed, end):
                index = offset // self.block_size
                if index == len(candidate.blocks):
                    candidate.blocks.append(self._allocate())
                elif self.references[candidate.blocks[index]] > 1:
                    previous = candidate.blocks[index]
                    candidate.blocks[index] = self._allocate()
                    self.references[previous] -= 1
                    if offset % self.block_size:
                        copies.append((previous, candidate.blocks[index]))
            rows.append((candidate.tokens, candidate.computed, candidate.blocks))
        tokens = self.engine.collective_rpc(
            "ssd_draft_forward",
            args=(
                rows,
                copies,
                steps,
                self.fanout + 1 if self.geometric_fanout and self.fanout else 2,
            ),
        )[0]
        for candidate in candidates:
            candidate.computed = len(candidate.tokens) + steps - 1
        return [tokens[str(i)] for i in range(len(candidates))]

    def begin(self, updates, finished, k: int) -> dict[str, Request]:
        for key in finished:
            self.free(key)
        requests = {}
        for key, round_id, accepted, bonus, prompt in updates:
            proposal_count = k
            request = self.requests.get(key)
            if prompt is not None:
                if (
                    not 0
                    < len(prompt)
                    <= min(self.max_batch_tokens, self.max_model_len - k)
                ):
                    continue
                self.free(key)
                seed = Candidate(prompt)
                prefix_length = len(prompt)
            elif (
                request is None
                or round_id != request.round_id + 1
                or not 0 <= accepted <= request.k
                or not request.ready()
            ):
                continue
            else:
                prefix = request.prefix_length + accepted
                prefix_length = prefix + 1
                if prefix_length + k > self.max_model_len:
                    continue
                branch = request.branches.pop((accepted, bonus), None)
                if branch is not None:
                    self.reused += min(k, len(branch.tokens) - prefix_length)
                if branch is not None and len(branch.tokens) >= prefix_length + k:
                    self.hits += 1
                else:
                    self.misses += 1
                    if branch is not None:
                        self.unready_hits += 1
                    elif accepted == request.k and request.bonus_count:
                        self.bonus_pending_misses += 1
                    elif any(count == accepted for count, _ in request.branches):
                        self.bonus_misses += 1
                    else:
                        self.acceptance_misses += 1
                    if self.reply_partial_branch and branch is not None:
                        prepared = len(branch.tokens) - prefix_length
                        if prepared > 0:
                            proposal_count = prepared
                            self.partial_branch_replies += 1
                # A matching unfinished branch already owns the KV it computed.
                seed = (
                    branch
                    if branch is not None
                    else self._fork(request.active, prefix, bonus)
                )
                if self.reuse_missed_branch and branch is None:
                    for (count, _), donor in request.branches.items():
                        if count == accepted and len(donor.tokens) >= prefix_length + k:
                            # Borrow proposals and keep KV from the true prefix.
                            seed.tokens.extend(
                                donor.tokens[prefix_length : prefix_length + k]
                            )
                            self.missed_branch_replies += 1
                            break
                self.free(key)
            requests[key] = self.requests[key] = Request(
                round_id,
                prefix_length,
                proposal_count,
                seed,
                last_accepted=accepted if prompt is None else None,
                lookahead_k=k,
            )
        return requests

    def prepare(self, request: Request) -> None:
        k = request.k
        if (
            not self.fanout
            or request.prefix_length + k + request.lookahead_k + 2 > self.max_model_len
        ):
            return
        active = request.active
        if len(active.outcome_tokens) < k and self.reuse_missed_branch:
            # The borrowed tokens lack scores on this prefix. Replay the true
            # sequence and seed the full-acceptance branch from its logits.
            request.bonus_count = 1
            return
        lengths = list(range(k + 1))
        if self.batch_draft_steps or self.geometric_fanout:
            accepted = (
                k if request.last_accepted is None else min(k, request.last_accepted)
            )
            lengths.sort(key=lambda count: (abs(count - accepted), -count))
        if self.geometric_fanout:
            counts = _geometric_branch_counts(self.fanout, len(lengths))
        else:
            if self.batch_draft_steps:
                lengths = lengths[: self.fanout]
            counts = [1] * len(lengths)
        for accepted, count in zip(lengths, counts, strict=True):
            if count == 0:
                continue
            prefix = request.prefix_length + accepted
            if self.lookup_bonus:
                bonus = _lookup_bonus(active.tokens, prefix, request.prefix_length)
                if bonus is not None and (
                    accepted == k or bonus != active.tokens[prefix]
                ):
                    request.branches[accepted, bonus] = self._fork(
                        active, prefix, bonus
                    )
                    self.lookup_branches += 1
                    count -= 1
            if accepted == k:
                # Predict the all-accepted bonus in a separate background step.
                request.bonus_count = count
                continue
            self._add_branches(
                request, accepted, active.outcome_tokens[accepted], count
            )

    def _add_branches(
        self, request: Request, accepted: int, bonuses: list[int], count: int
    ) -> None:
        prefix = request.prefix_length + accepted
        for bonus in bonuses:
            if count == 0:
                break
            key = (accepted, bonus)
            if key not in request.branches:
                request.branches[key] = self._fork(request.active, prefix, bonus)
                count -= 1

    def advance(self) -> bool:
        """Advance foreground requests and use spare slots for lookahead."""
        foreground = [
            (key, request.active, 0)
            for key, request in self.requests.items()
            if not request.ready()
        ]
        bonuses = (
            (key, request.active, 0)
            for key, request in self.requests.items()
            if request.bonus_count
        )
        background = (
            (key, branch, branch_end)
            for key, request in self.requests.items()
            for (accepted, _), branch in request.branches.items()
            for branch_end in (
                request.prefix_length + accepted + request.lookahead_k + 1,
            )
            if len(branch.tokens) < branch_end
        )
        batch = []
        scheduled_tokens = 0
        batch_foreground = self.batch_draft_steps and bool(foreground)
        work = (
            foreground if batch_foreground else chain(foreground, bonuses, background)
        )
        for item in work:
            _, candidate, _ = item
            todo = len(candidate.tokens) - candidate.computed
            if (
                len(batch) == self.batch_size
                or scheduled_tokens + todo > self.max_batch_tokens
            ):
                break
            batch.append(item)
            scheduled_tokens += todo
        if not batch:
            return False

        steps = 1
        if batch_foreground:
            steps = min(
                self.requests[key].prefix_length
                + self.requests[key].k
                - len(candidate.tokens)
                for key, candidate, _ in batch
            )
        elif (
            self.batch_draft_steps
            and self.fanout > 1
            and all(length for _, _, length in batch)
        ):
            steps = min(
                length - len(candidate.tokens) for _, candidate, length in batch
            )
        try:
            predictions = self._step([candidate for _, candidate, _ in batch], steps)
        except (IndexError, ValueError) as exc:
            for key, _, _ in batch:
                self.free(key)
            logger.warning("Draft batch failed: %s", exc)
        else:
            for (key, candidate, length), token_rows in zip(
                batch, predictions, strict=True
            ):
                request = self.requests[key]
                if candidate is request.active and request.bonus_count:
                    (bonuses,) = token_rows
                    self._add_branches(request, request.k, bonuses, request.bonus_count)
                    request.bonus_count = 0
                    self.bonus_steps += 1
                    continue
                for best, *alternatives in token_rows:
                    candidate.tokens.append(best)
                    candidate.outcome_tokens.append(alternatives)
                if length:
                    self.lookahead_tokens += len(token_rows)
                self.built += int(len(candidate.tokens) == length)
        return True

    def reply(
        self, requests: dict[str, Request], *, partial: bool = False
    ) -> dict[str, list[int]] | None:
        live = {
            key: request
            for key, request in requests.items()
            if self.requests.get(key) is request
        }
        ready = {
            key: request.proposals() for key, request in live.items() if request.ready()
        }
        if partial:
            requests.clear()
            requests.update(
                {key: request for key, request in live.items() if key not in ready}
            )
        elif len(ready) != len(live):
            return None
        return ready

    def expire(self) -> None:
        cutoff = monotonic() - 120
        for key in list(self.requests):
            if self.requests[key].touched < cutoff:
                self.free(key)


def main() -> None:
    from vllm import LLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ipc", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--load-format", default="auto")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--no-lookahead", action="store_true")
    parser.add_argument("--lookahead-fanout", type=int, default=1)
    parser.add_argument("--geometric-fanout", action="store_true")
    parser.add_argument("--reuse-missed-branch", action="store_true")
    parser.add_argument("--reply-partial-branch", action="store_true")
    parser.add_argument("--lookup-bonus", action="store_true")
    parser.add_argument("--batch-draft-steps", action="store_true")
    args = parser.parse_args()
    if args.lookahead_fanout < 0:
        parser.error("--lookahead-fanout must be nonnegative")
    engine = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=0.5,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        load_format=args.load_format,
        enforce_eager=args.enforce_eager,
        async_scheduling=False,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
    )
    cache = DraftCache(
        engine,
        args.max_num_seqs,
        args.max_num_batched_tokens,
        0 if args.no_lookahead else args.lookahead_fanout,
        args.max_model_len,
        batch_draft_steps=args.batch_draft_steps,
        reuse_missed_branch=args.reuse_missed_branch,
        reply_partial_branch=args.reply_partial_branch,
        lookup_bonus=args.lookup_bonus,
        geometric_fanout=args.geometric_fanout,
    )
    pending: list[PendingReply] = []
    next_expiry = monotonic()
    with zmq.Context() as context, context.socket(zmq.ROUTER) as socket:
        socket.bind(args.ipc)
        logger.info("Draft server is ready at %s", args.ipc)
        timeout = 0
        while True:
            if monotonic() >= next_expiry:
                cache.expire()
                next_expiry = monotonic() + 1
            # Each REQ keeps its routing envelope while the draft is in flight.
            for _ in range(args.max_num_seqs):
                if not socket.poll(timeout):
                    break
                timeout = 0
                *envelope, payload = socket.recv_multipart()
                try:
                    message = json.loads(payload)
                    if message.get("health"):
                        response = {
                            "ready": True,
                            "hits": cache.hits,
                            "misses": cache.misses,
                            "built": cache.built,
                            "reused": cache.reused,
                            "lookahead_tokens": cache.lookahead_tokens,
                            "bonus_steps": cache.bonus_steps,
                            "missed_branch_replies": cache.missed_branch_replies,
                            "partial_branch_replies": cache.partial_branch_replies,
                            "lookup_branches": cache.lookup_branches,
                            "acceptance_misses": cache.acceptance_misses,
                            "bonus_misses": cache.bonus_misses,
                            "bonus_pending_misses": cache.bonus_pending_misses,
                            "unready_hits": cache.unready_hits,
                            "active": len(cache.requests),
                        }
                    else:
                        requests = cache.begin(
                            message["updates"], message["free"], message["k"]
                        )
                        pending.append(
                            PendingReply(envelope, requests, message.get("message_id"))
                        )
                        continue
                except (AttributeError, KeyError, TypeError, ValueError):
                    response = {}
                socket.send_multipart([*envelope, json.dumps(response).encode()])

            waiting = []
            for reply in pending:
                partial = reply.message_id is not None
                proposals = cache.reply(reply.requests, partial=partial)
                if proposals is None:
                    waiting.append(reply)
                    continue
                if partial and reply.requests:
                    waiting.append(reply)
                if partial and not proposals:
                    continue
                response = [reply.message_id, proposals] if partial else proposals
                socket.send_multipart([*reply.envelope, json.dumps(response).encode()])
                for key in proposals:
                    cache.prepare(cache.requests[key])
            pending = waiting
            timeout = 0 if cache.advance() else 1000


if __name__ == "__main__":
    main()
