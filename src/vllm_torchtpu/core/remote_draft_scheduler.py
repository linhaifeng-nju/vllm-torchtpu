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

from contextlib import suppress
from dataclasses import dataclass
from time import monotonic
from typing import Any

import zmq
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import RequestStatus


@dataclass
class PendingDraft:
    message_id: int
    round_id: int
    length: int
    k: int
    deadline: float


class RemoteDraftScheduler(Scheduler):
    """Admit requests to verification as their draft candidates arrive."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        additional = self.vllm_config.additional_config
        assert isinstance(additional, dict)
        config = additional["remote_draft"]
        self._draft_socket = zmq.Context.instance().socket(zmq.DEALER)
        self._draft_socket.setsockopt(zmq.LINGER, 0)
        self._draft_socket.setsockopt(zmq.IMMEDIATE, 1)
        self._draft_socket.connect(config["endpoint"])
        self._draft_timeout = config.get("wait_ms", 40) / 1000
        self._draft_vocab = self.vllm_config.model_config.get_vocab_size()
        self._draft_message_id = 0
        self._pending_drafts: dict[str, PendingDraft] = {}
        self._draft_history: dict[str, tuple[int, int, list[int]]] = {}

    def _forget_drafts(self, req_ids: set[str]) -> None:
        stale = req_ids & (self._pending_drafts.keys() | self._draft_history.keys())
        if not stale:
            return
        for req_id in stale:
            self._pending_drafts.pop(req_id, None)
            self._draft_history.pop(req_id, None)
        with suppress(zmq.Again):
            self._draft_socket.send_json(
                dict(updates=[], free=list(stale), k=0, message_id=0), zmq.DONTWAIT
            )

    def _receive_drafts(self) -> None:
        while True:
            try:
                message_id, proposals = self._draft_socket.recv_json(zmq.DONTWAIT)
            except zmq.Again:
                break
            ready_ids, ready_tokens = [], []
            for req_id, tokens in proposals.items():
                pending = self._pending_drafts.get(req_id)
                request = self.requests.get(req_id)
                if (
                    pending is None
                    or pending.message_id != message_id
                    or request is None
                    or request.status != RequestStatus.RUNNING
                    or request.num_tokens != pending.length
                    or not 0 < len(tokens) <= pending.k
                    or not all(
                        type(t) is int and 0 <= t < self._draft_vocab for t in tokens
                    )
                ):
                    continue
                del self._pending_drafts[req_id]
                self._draft_history[req_id] = pending.round_id, pending.length, tokens
                ready_ids.append(req_id)
                ready_tokens.append(tokens)
            if ready_ids:
                self.update_draft_token_ids(DraftTokenIds(ready_ids, ready_tokens))

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._receive_drafts()
        if (
            self._pending_drafts
            and len(self._pending_drafts) == len(self.running)
            and not self.waiting
            and not getattr(self, "skipped_waiting", None)
            and all(p.deadline > monotonic() for p in self._pending_drafts.values())
        ):
            # The first ready reply wakes an otherwise idle scheduler.
            self._draft_socket.poll(1)
            self._receive_drafts()
        now = monotonic()
        self._forget_drafts(
            {req_id for req_id, p in self._pending_drafts.items() if p.deadline <= now}
        )
        held = []
        for request in self.running:
            if request.request_id in self._pending_drafts:
                held.append((request, request.next_decode_eligible_step))
                request.next_decode_eligible_step = max(
                    request.next_decode_eligible_step, self.current_step + 2
                )
        try:
            output = super().schedule(throttle_prefills)
        finally:
            for request, previous_step in held:
                request.next_decode_eligible_step = previous_step
        self._forget_drafts(
            output.finished_req_ids | (output.preempted_req_ids or set())
        )
        return output

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> Any:
        output = super().update_from_output(scheduler_output, model_runner_output)
        k = scheduler_output.num_spec_tokens_to_schedule
        self._draft_message_id += 1
        deadline = monotonic() + self._draft_timeout
        updates = []
        pending = {}
        finished = set()
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(req_id)
            if request is None or request.status != RequestStatus.RUNNING:
                finished.add(req_id)
                continue
            sampling = request.sampling_params
            if (
                k <= 0
                or sampling is None
                or sampling.temperature != 0
                or request.is_prefill_chunk
                or request.num_tokens + k >= self.max_model_len
            ):
                continue
            row = model_runner_output.req_id_to_index.get(req_id)
            if row is None or not model_runner_output.sampled_token_ids:
                continue
            tokens = model_runner_output.sampled_token_ids[row]
            if not tokens:
                continue
            length = request.num_tokens
            previous = self._draft_history.get(req_id)
            accepted = len(tokens) - 1
            if (
                previous is not None
                and previous[1] + len(tokens) == length
                and tokens[:-1] == previous[2][:accepted]
            ):
                round_id, prompt = previous[0] + 1, None
            else:
                round_id, accepted, prompt = 0, 0, list(request.all_token_ids)
            updates.append((req_id, round_id, accepted, tokens[-1], prompt))
            pending[req_id] = PendingDraft(
                self._draft_message_id, round_id, length, k, deadline
            )
        self._forget_drafts(finished)
        if updates:
            try:
                self._draft_socket.send_json(
                    dict(
                        updates=updates, free=[], k=k, message_id=self._draft_message_id
                    ),
                    zmq.DONTWAIT,
                )
            except zmq.Again:
                self._forget_drafts(set(pending))
            else:
                self._pending_drafts.update(pending)
        return output

    def shutdown(self) -> None:
        self._draft_socket.close()
        super().shutdown()
