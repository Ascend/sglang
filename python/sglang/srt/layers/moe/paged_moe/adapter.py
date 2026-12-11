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
"""Wrap dense MoE modules in an :class:`ExpertOffloadManager`.

Experts are registered from per-expert views, then the module attributes are
dropped. Contiguous CPU weights are adopted in place, so the host store does
not allocate a second full copy when pinning is unavailable.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Self

import torch
import torch.nn.functional as F
from sglang.srt.layers.moe.paged_moe.config import PagedMoEConfig
from sglang.srt.layers.moe.paged_moe.device_ops import PagedMoEError
from sglang.srt.layers.moe.paged_moe.manager import ExpertOffloadManager
from sglang.srt.layers.moe.paged_moe.predictor import (
    ExpertPredictor,
    RouterLookaheadPredictor,
)

RouterFn = Callable[[int, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
NonExpertFn = Callable[[int, torch.Tensor], torch.Tensor]

_EXPERT_ATTRS = (
    "w13_weight",
    "w2_weight",
    "w13_scale",
    "w2_scale",
    "w13_weight_scale",
    "w2_weight_scale",
)
_SCALE_ATTRS = (
    "w13_scale",
    "w2_scale",
    "w13_weight_scale",
    "w2_weight_scale",
)


class AscendPagedMoEAdapter:
    """Stream MoE layers into a paged manager and run them layer by layer.

    ``router_fn(layer_id, hidden_states)`` returns ``(topk_ids, topk_weights)``.
    ``non_expert_fn(layer_id, hidden_states)`` is the attention and residual
    path between MoE layers. When ``router_fn`` is omitted, the layer ``gate``
    weight is used.
    """

    def __init__(
        self,
        layers: Sequence[torch.nn.Module],
        config: PagedMoEConfig,
        free_source_weights: bool = True,
        top_k: int = 2,
        predictor: ExpertPredictor | None = None,
    ) -> None:
        if predictor is None:
            predictor = RouterLookaheadPredictor(
                min_confidence=config.min_prefetch_confidence,
                max_prefetches=config.max_prefetches_per_layer,
            )
        self.config = config
        self.manager = ExpertOffloadManager(config, predictor=predictor)
        self.layers = _normalize_layers(layers)
        self.top_k = int(top_k)
        self.router_weights: dict[int, torch.Tensor] = {}
        self.top_ks: list[int] = []
        for layer_id, layer in enumerate(self.layers):
            self.manager.register_layer(layer_id, _iter_layer_experts(layer))
            router = _extract_router(layer, self.config.normalized_device)
            if router is not None:
                self.router_weights[layer_id] = router
            layer_top_k = getattr(layer, "top_k", None)
            self.top_ks.append(
                int(layer_top_k) if layer_top_k is not None else self.top_k
            )
            if free_source_weights:
                _release_expert_weights(layer)
        self.manager.finalize_loading()

    def forward_model(
        self,
        hidden_states: torch.Tensor,
        router_fn: RouterFn | None,
        non_expert_fn: NonExpertFn | None,
        request_id: str,
        simulate_overlap_work_ms: float = 0.0,
    ) -> torch.Tensor:
        """Run every wrapped layer for one request."""
        with self.manager.request_scope(request_id):
            hidden = hidden_states
            last = len(self.layers) - 1
            for layer_id in range(len(self.layers)):
                if non_expert_fn is not None:
                    hidden = non_expert_fn(layer_id, hidden)
                if router_fn is not None:
                    topk_ids, topk_weights = router_fn(layer_id, hidden)
                else:
                    topk_ids, topk_weights = self._route(layer_id, hidden)
                next_layer_id = layer_id + 1 if layer_id < last else None
                hidden = self.manager.execute_moe_layer(
                    layer_id,
                    hidden,
                    topk_ids,
                    topk_weights,
                    request_id,
                    router_weight=self.router_weights.get(layer_id),
                    next_layer_id=next_layer_id,
                    next_router_weight=(
                        self.router_weights.get(next_layer_id)
                        if next_layer_id is not None
                        else None
                    ),
                    top_k=self.top_ks[layer_id],
                    simulate_overlap_work_ms=simulate_overlap_work_ms,
                )
            return hidden

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        config: PagedMoEConfig,
        *,
        free_source_weights: bool = True,
        top_k: int = 2,
        predictor: ExpertPredictor | None = None,
    ) -> Self:
        """Wrap every MoE layer discovered in ``model``.

        Raises :class:`PagedMoEError` when ``model`` has no MoE layer.
        """
        layers = discover_moe_layers(model)
        if not layers:
            raise PagedMoEError("discover_moe_layers found no MoE layers")
        return cls(
            layers,
            config,
            free_source_weights=free_source_weights,
            top_k=top_k,
            predictor=predictor,
        )

    def close(self) -> None:
        self.manager.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.close()
        return False

    def _route(
        self, layer_id: int, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight = self.router_weights.get(layer_id)
        if weight is None:
            raise PagedMoEError(
                "router_fn is required when the layer has no gate weight"
            )
        return _route_tokens(hidden_states, weight, self.top_ks[layer_id])


def discover_moe_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Return MoE layer modules in forward order.

    A module matches when it stores ``w13_weight`` and ``w2_weight``, or when
    it exposes ``experts`` whose members (or the container itself) store that
    pair. Children of a match are not visited, so expert submodules are not
    reported again.
    """
    found: list[torch.nn.Module] = []

    def walk(module: torch.nn.Module) -> None:
        if _is_moe_layer(module):
            found.append(module)
            return
        for child in module.children():
            walk(child)

    walk(model)
    return found


def _has_expert_weight_pair(module: object) -> bool:
    weight_13 = getattr(module, "w13_weight", None)
    weight_2 = getattr(module, "w2_weight", None)
    return isinstance(weight_13, torch.Tensor) and isinstance(weight_2, torch.Tensor)


def _per_expert_members(experts: object) -> list[object] | None:
    """Return members of a per-expert container, not a fused weight pack."""
    if experts is None or _has_expert_weight_pair(experts):
        return None
    if isinstance(experts, torch.nn.Module):
        members = list(experts.children())
    elif isinstance(experts, Sequence) and not isinstance(experts, (str, bytes)):
        members = list(experts)
    else:
        return None
    if not members or any(not _has_expert_weight_pair(member) for member in members):
        return None
    return members


def _is_moe_layer(module: torch.nn.Module) -> bool:
    if _has_expert_weight_pair(module):
        return True
    experts = getattr(module, "experts", None)
    if _per_expert_members(experts) is not None:
        return True
    # Fused pack stored on ``experts``: the parent is the layer, not the pack.
    return _has_expert_weight_pair(experts)


def _normalize_layers(layers: object) -> list[torch.nn.Module]:
    if isinstance(layers, torch.nn.ModuleList):
        return list(layers)
    if isinstance(layers, torch.nn.Module) and (
        _has_tensor(layers, "w13_weight") or hasattr(layers, "experts")
    ):
        return [layers]
    if isinstance(layers, Sequence):
        return list(layers)
    raise TypeError("layers must be a sequence of MoE modules or a ModuleList")


def _iter_layer_experts(
    layer: torch.nn.Module,
) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    if isinstance(w13, torch.Tensor) and isinstance(w2, torch.Tensor):
        if w13.ndim >= 3:
            count = int(w13.shape[0])
            for expert_id in range(count):
                tensors: dict[str, torch.Tensor] = {
                    "w13_weight": w13[expert_id],
                    "w2_weight": w2[expert_id],
                }
                _slice_scales(layer, expert_id, count, tensors)
                yield expert_id, tensors
            return
        yield 0, {"w13_weight": w13, "w2_weight": w2}
        return
    experts = getattr(layer, "experts", None)
    if _has_expert_weight_pair(experts):
        yield from _iter_layer_experts(experts)
        return
    if experts is not None:
        for expert_id, expert in enumerate(experts):
            yield (
                expert_id,
                {
                    "w13_weight": expert.w13_weight,
                    "w2_weight": expert.w2_weight,
                },
            )
        return
    raise PagedMoEError("MoE layer does not expose w13_weight and w2_weight")


def _slice_scales(
    layer: torch.nn.Module,
    expert_id: int,
    count: int,
    tensors: dict[str, torch.Tensor],
) -> None:
    for name in _SCALE_ATTRS:
        scale = getattr(layer, name, None)
        if not isinstance(scale, torch.Tensor):
            continue
        if scale.ndim >= 1 and int(scale.shape[0]) == count:
            tensors[name] = scale[expert_id]
        elif scale.ndim == 0 or scale.numel() == 1:
            tensors[name] = scale


def _extract_router(
    layer: torch.nn.Module, device: torch.device
) -> torch.Tensor | None:
    """Return a detached gate weight on ``device``.

    The module may still hold the parameter on CPU. Routing then sees the
    same device as the activations.
    """
    gate = getattr(layer, "gate", None)
    weight = getattr(gate, "weight", None) if gate is not None else None
    if not isinstance(weight, torch.Tensor):
        weight = None
        for name in ("router_weight", "gate_weight"):
            candidate = getattr(layer, name, None)
            if isinstance(candidate, torch.Tensor):
                weight = candidate
                break
    if not isinstance(weight, torch.Tensor):
        return None
    return weight.detach().to(device=device)


def _release_expert_weights(layer: torch.nn.Module) -> None:
    for name in _EXPERT_ATTRS:
        _drop_attribute(layer, name)
    experts = getattr(layer, "experts", None)
    if experts is None:
        return
    for expert in experts:
        for name in _EXPERT_ATTRS:
            _drop_attribute(expert, name)


def _drop_attribute(module: object, name: str) -> None:
    if not hasattr(module, name):
        return
    parameters = getattr(module, "_parameters", None)
    if isinstance(parameters, dict) and name in parameters:
        del parameters[name]
    buffers = getattr(module, "_buffers", None)
    if isinstance(buffers, dict) and name in buffers:
        del buffers[name]
    try:
        setattr(module, name, None)
    except (AttributeError, TypeError):
        return


def _has_tensor(module: torch.nn.Module, name: str) -> bool:
    return isinstance(getattr(module, name, None), torch.Tensor)


def _route_tokens(
    hidden_states: torch.Tensor, weight: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    squeeze = hidden_states.ndim == 1
    hidden = hidden_states.unsqueeze(0) if squeeze else hidden_states
    if hidden.ndim == 3:
        hidden = hidden.reshape(-1, hidden.shape[-1])
    if hidden.ndim != 2:
        raise PagedMoEError(
            f"hidden_states must be [T, H], got {tuple(hidden_states.shape)}"
        )
    activation = hidden.detach().to(dtype=torch.float32)
    # Align a CPU-resident gate onto the activation device before the matmul.
    matrix = weight.detach().to(device=activation.device, dtype=torch.float32)
    if matrix.shape[-1] == activation.shape[-1]:
        logits = F.linear(activation, matrix)
    elif matrix.shape[0] == activation.shape[-1]:
        logits = activation @ matrix
    else:
        raise PagedMoEError(
            f"gate weight shape {tuple(weight.shape)} does not match "
            f"hidden {activation.shape[-1]}"
        )
    probabilities = torch.softmax(logits, dim=-1)
    k = min(int(top_k), int(probabilities.shape[-1]))
    if k <= 0:
        empty_ids = torch.empty(
            activation.shape[0], 0, dtype=torch.long, device=activation.device
        )
        empty_w = torch.empty(
            activation.shape[0], 0, dtype=probabilities.dtype, device=activation.device
        )
        return empty_ids, empty_w
    values, indices = torch.topk(probabilities, k, dim=-1)
    if squeeze:
        return indices.squeeze(0), values.squeeze(0)
    return indices, values
