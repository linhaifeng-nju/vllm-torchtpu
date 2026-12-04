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

"""Target-side client for a standalone stateful draft service."""

from typing import cast

import numpy as np
import zmq
from vllm.distributed.parallel_state import get_tp_group

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class RemoteDraftProposer:
    def __init__(self, endpoint: str, max_model_len: int, vocab_size: int):
        self.endpoint = endpoint
        self.max_model_len = max_model_len
        self.vocab_size = vocab_size
        self.tp_group = get_tp_group()
        self.socket = None
        self.states: dict[str, tuple[int, int, list[int]]] = {}

    def _call(self, updates, finished, k):
        if self.socket is None:
            self.socket = zmq.Context.instance().socket(zmq.REQ)
            self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.setsockopt(zmq.SNDTIMEO, 1000)
            self.socket.setsockopt(zmq.RCVTIMEO, 15000)
            self.socket.connect(self.endpoint)
        try:
            self.socket.send_json({"updates": updates, "free": finished, "k": k})
            response = self.socket.recv_json()
            return response if isinstance(response, dict) else {}
        except (ValueError, zmq.ZMQError) as exc:
            self.socket.close()
            self.socket = None
            logger.warning_once("Remote draft IPC failed: %s", exc)
            return {}

    def forget(self, finished: set[str]) -> None:
        if self.tp_group.is_first_rank:
            expired = [key for key in finished if self.states.pop(key, None)]
            if expired:
                self._call([], expired, 0)

    def propose(
        self,
        k: int,
        sampled_token_ids: list[list[int]],
        lengths: np.ndarray,
        token_ids: np.ndarray,
        req_ids: list[str],
    ) -> list[list[int]]:
        drafts: list[list[int]] = [[] for _ in sampled_token_ids]
        if k <= 0:
            return drafts
        if self.tp_group.is_first_rank:
            updates = []
            rows = {}
            for row, (key, tokens) in enumerate(
                zip(req_ids, sampled_token_ids, strict=True)
            ):
                length = int(lengths[row])
                if not tokens or not 0 < length <= self.max_model_len - k - 1:
                    continue
                previous = self.states.pop(key, None)
                accepted = len(tokens) - 1
                if (
                    previous is not None
                    and length == previous[1] + len(tokens)
                    and tokens[:-1] == previous[2][:accepted]
                ):
                    round_id = previous[0] + 1
                    prompt = None
                else:
                    round_id = 0
                    accepted = 0
                    prompt = token_ids[row, :length].tolist()
                updates.append((key, round_id, accepted, tokens[-1], prompt))
                rows[key] = row, round_id, length
            if updates:
                proposals = self._call(updates, [], k)
                for key, (row, round_id, length) in rows.items():
                    tokens = proposals.get(key)
                    if (
                        isinstance(tokens, list)
                        and len(tokens) == k
                        and all(
                            type(token) is int and 0 <= token < self.vocab_size
                            for token in tokens
                        )
                    ):
                        drafts[row] = tokens
                        self.states[key] = (round_id, length, tokens)
        return cast("list[list[int]]", self.tp_group.broadcast_object(drafts))
