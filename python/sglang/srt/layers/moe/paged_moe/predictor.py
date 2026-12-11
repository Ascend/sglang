# Copyright 2024-2026 SGLang Team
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
# ==============================================================================
"""Pluggable next-layer expert predictors.

:class:`RouterLookaheadPredictor` scores the next layer's router on the
current hidden state. When that router weight or the activation is missing,
it falls back to per-layer frequency and to transitions observed via
:meth:`ExpertPredictor.update`. Router scores are not blended with history:
if the weight and the activation are both present, the ranking is the router's.
"""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from sglang.srt.layers.moe.paged_moe.page_table import ExpertKey


@dataclass
class PredictionContext:
    """Inputs available when predicting the next layer's experts."""

    current_layer_id: int
    next_layer_id: int | None = None
    hidden_states: torch.Tensor | None = None
    router_weights_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    top_k: int = 1
    recent_history: dict[int, list[int]] = field(default_factory=dict)
    request_id: str | None = None

    def __post_init__(self) -> None:
        if self.router_weights_by_layer is None:
            self.router_weights_by_layer = {}
        if self.recent_history is None:
            self.recent_history = {}
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 0
        ):
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")


@dataclass
class PredictedExpert:
    """One predicted expert and the confidence in ``[0, 1]``."""

    key: ExpertKey
    confidence: float
    estimated_bytes: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.key, ExpertKey):
            layer_id, expert_id = self.key
            self.key = ExpertKey(int(layer_id), int(expert_id))
        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"confidence must be finite and in [0, 1], got {self.confidence}"
            )
        self.confidence = confidence
        # Reject bool, float, and str. ``int(1.5)`` and ``int("4")`` would
        # silently coerce a bad estimate into a real budget input.
        estimated = self.estimated_bytes
        if isinstance(estimated, bool) or not isinstance(estimated, int):
            raise ValueError(  # noqa: TRY004
                f"estimated_bytes must be an int >= 0, got {estimated!r}"
            )
        if estimated < 0:
            raise ValueError(f"estimated_bytes must be >= 0, got {estimated}")


class ExpertPredictor(ABC):
    """Predict experts the next layer is likely to use."""

    @abstractmethod
    def predict(self, ctx: PredictionContext) -> list[PredictedExpert]:
        """Return predictions sorted by descending confidence."""

    def update(self, layer_id: int, actual_experts: Sequence[int]) -> None:
        """Optional feedback after a layer's real routing is known."""
        del layer_id, actual_experts


class NullPredictor(ExpertPredictor):
    """On-demand baseline. Never prefetches."""

    def predict(self, ctx: PredictionContext) -> list[PredictedExpert]:
        del ctx
        return []


class RouterLookaheadPredictor(ExpertPredictor):
    """Predict ``next_layer = current + 1`` from that layer's router.

    Rank-2 ``[T, H]`` and rank-3 ``[B, T, H]`` activations are scored per
    token. The prediction is the union of each token's top-k experts, ranked
    by the maximum confidence, filtered by ``min_confidence``, and capped by
    ``max_prefetches``. Rank 1 is a single vector. Router weight ``[E, H]`` is
    the supported layout; ``[H, E]`` is accepted when the hidden size matches.
    The weight is moved onto the activation device and to ``float32`` before
    the matmul.

    ``update(..., request_id=None)`` keeps ``_last_layer`` and ``_last_experts``
    on a per-request timeline. The default ``request_id`` is its own timeline,
    so a two-argument ``ExpertPredictor.update`` override stays valid.
    """

    def __init__(
        self,
        min_confidence: float = 0.15,
        max_prefetches: int = 2,
    ) -> None:
        if not 0.0 <= float(min_confidence) <= 1.0:
            raise ValueError(f"min_confidence must be in [0, 1], got {min_confidence}")
        if isinstance(max_prefetches, bool) or not isinstance(max_prefetches, int):
            raise TypeError("max_prefetches must be an int")
        if max_prefetches < 0:
            raise ValueError(f"max_prefetches must be >= 0, got {max_prefetches}")
        self.min_confidence = float(min_confidence)
        self.max_prefetches = int(max_prefetches)
        self._lock = threading.RLock()
        self._seen: dict[str | None, dict[int, list[int]]] = {}
        self._transitions: dict[str | None, dict[tuple[int, int], list[int]]] = {}
        self._last_layer: dict[str | None, int] = {}
        self._last_experts: dict[str | None, list[int]] = {}

    def update(
        self,
        layer_id: int,
        actual_experts: Sequence[int],
        request_id: str | None = None,
    ) -> None:
        experts = [
            int(expert_id) for expert_id in actual_experts if int(expert_id) >= 0
        ]
        with self._lock:
            last_layer = self._last_layer.get(request_id)
            last_experts = self._last_experts.get(request_id, [])
            if last_layer is not None and last_layer == layer_id - 1 and last_experts:
                transitions = self._transitions.setdefault(request_id, {})
                for source in last_experts:
                    bucket = transitions.setdefault((last_layer, source), [])
                    bucket.extend(experts)
            seen = self._seen.setdefault(request_id, {})
            seen[layer_id] = list(experts)
            self._last_layer[request_id] = layer_id
            self._last_experts[request_id] = list(experts)

    def predict(self, ctx: PredictionContext) -> list[PredictedExpert]:
        with self._lock:
            if self.max_prefetches == 0 or ctx.top_k == 0:
                return []
            next_layer = (
                ctx.next_layer_id
                if ctx.next_layer_id is not None
                else ctx.current_layer_id + 1
            )
            weight = ctx.router_weights_by_layer.get(next_layer)
            if ctx.hidden_states is not None and weight is not None:
                tokens = _token_rows(ctx.hidden_states)
                if tokens is None:
                    return self._from_history(next_layer, ctx)
                return self._from_router(next_layer, tokens, weight, ctx.top_k)
            return self._from_history(next_layer, ctx)

    def _from_router(
        self,
        layer_id: int,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        top_k: int,
    ) -> list[PredictedExpert]:
        probabilities = _router_probabilities(hidden, weight)
        if probabilities.ndim == 1:
            probabilities = probabilities.unsqueeze(0)
        expert_count = int(probabilities.shape[-1])
        limit = min(int(top_k), expert_count)
        if limit <= 0:
            return []
        values, indices = torch.topk(probabilities, limit, dim=-1)
        best: dict[int, float] = {}
        for confidence_row, index_row in zip(values.tolist(), indices.tolist()):
            for confidence, expert_id in zip(confidence_row, index_row):
                expert = int(expert_id)
                score = float(confidence)
                previous = best.get(expert)
                if previous is None or score > previous:
                    best[expert] = score
        ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))
        predictions: list[PredictedExpert] = []
        for expert_id, confidence in ranked:
            if confidence < self.min_confidence:
                continue
            predictions.append(
                PredictedExpert(
                    key=ExpertKey(layer_id, expert_id),
                    confidence=confidence,
                )
            )
            if len(predictions) >= self.max_prefetches:
                break
        return predictions

    def _from_history(
        self, next_layer: int, ctx: PredictionContext
    ) -> list[PredictedExpert]:
        request_id = ctx.request_id
        seen = self._seen.get(request_id, {})
        transitions = self._transitions.get(request_id, {})
        last_experts = self._last_experts.get(request_id, [])
        counts: Counter[int] = Counter()
        history = ctx.recent_history.get(next_layer) or seen.get(next_layer) or []
        counts.update(int(expert_id) for expert_id in history if int(expert_id) >= 0)
        current_ids = ctx.recent_history.get(ctx.current_layer_id) or last_experts
        if ctx.current_layer_id == next_layer - 1:
            for expert_id in current_ids:
                transition = transitions.get((ctx.current_layer_id, int(expert_id)))
                if transition:
                    counts.update(transition)
        if not counts:
            return []
        total = sum(counts.values())
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        predictions: list[PredictedExpert] = []
        for expert_id, count in ranked:
            confidence = count / total
            if confidence < self.min_confidence:
                continue
            predictions.append(
                PredictedExpert(
                    key=ExpertKey(next_layer, int(expert_id)),
                    confidence=float(confidence),
                )
            )
            if len(predictions) >= self.max_prefetches:
                break
        return predictions


def _token_rows(hidden_states: torch.Tensor) -> torch.Tensor | None:
    """Return ``[N, H]`` rows. Empty input returns ``None``.

    Rank 2 and rank 3 keep every token. Higher ranks keep the last row, which
    matches the previous single-vector fallback.
    """
    if hidden_states.numel() == 0:
        return None
    if hidden_states.ndim == 1:
        return hidden_states.detach().unsqueeze(0)
    if hidden_states.ndim == 2:
        return hidden_states.detach()
    if hidden_states.ndim == 3:
        return hidden_states.detach().reshape(-1, hidden_states.shape[-1])
    flat = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
    if flat.shape[0] == 0:
        return None
    return flat[-1:]


def _router_probabilities(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Softmax over experts for one vector or a ``[N, H]`` token matrix.

    ``weight`` is aligned to ``hidden.device`` and ``float32`` before the
    matmul. Layout ``[E, H]`` is native. ``[H, E]`` is accepted when the
    hidden size matches. A vector input returns ``[E]``; a matrix returns
    ``[N, E]``.
    """
    if weight.ndim != 2:
        raise ValueError(f"router weight must be 2D, got shape {tuple(weight.shape)}")
    squeeze = hidden.ndim == 1
    activation = hidden.detach()
    if squeeze:
        activation = activation.unsqueeze(0)
    if activation.ndim != 2:
        raise ValueError(
            f"hidden states must be [H] or [N, H], got shape {tuple(hidden.shape)}"
        )
    activation = activation.to(dtype=torch.float32)
    matrix = weight.detach().to(device=activation.device, dtype=torch.float32)
    hidden_size = int(activation.shape[-1])
    if matrix.shape[1] == hidden_size:
        logits = activation @ matrix.transpose(0, 1)
    elif matrix.shape[0] == hidden_size:
        logits = activation @ matrix
    else:
        raise ValueError(
            f"router weight shape {tuple(weight.shape)} does not match "
            f"hidden size {hidden_size}"
        )
    probabilities = torch.softmax(logits, dim=-1)
    if squeeze:
        return probabilities.squeeze(0)
    return probabilities
