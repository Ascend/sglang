# Copyright 2023-2026 SGLang Team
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
"""Breakable NPU graph backend: one torch.npu.NPUGraph per segment,
attention (and other host-input ops) eager between segments.

The parent capture context, capture loop and replay path are used
unchanged; only the per-segment graph class is device-specific
(_device_graph_cls in breakable_cuda_graph.py). Segment graphs are
captured with bare capture_begin/capture_end — the graph.update channel
is not used because every op that consumes host-side values runs at
the eager break points, outside the captured segments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe.config import get_moe_ascend_ops_config
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.runtime_context import get_flags

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )


def _can_replay_idle_rank(attn) -> bool:
    # Only the low-ratio eager breaks skip *all* queries and cache writes
    # when global_num_token_non_padded_cpu == 0. Tail replay and captured
    # compressor state tables cannot be used with a fabricated request.
    return (
        getattr(attn, "_a3_dspark_glue", False)
        and attn._dsv4_has_low_ratio
        and not attn.use_captured_forward_metadata_for_breakable_cuda_graph
        and not attn.enable_decoder_swa_bounded_replay
        and not attn.enable_encoder_swa_bounded_replay
    )


def _supports_fused_prefill(runner, config) -> bool:
    """Single-chunk A3 MegaMoE with the same capacity as target verify."""
    if (
        config.prefill != "fused_op"
        or not envs.SGLANG_OPT_DSV41_A3_FUSED_PREFILL_GRAPH.get()
        or config.decode != "fused_op"
    ):
        return False
    from sglang.srt.hardware_backend.npu.utils import is_dsv41_a3
    from sglang.srt.runtime_context import get_parallel

    model = runner.model_runner
    if not is_dsv41_a3(model.model_config.hf_text_config):
        return False
    parallel = get_parallel()
    capacity = config.fused_op_max_tokens_per_rank
    return (
        not model.is_draft_worker
        and model.spec_algorithm.is_dspark()
        and not runner.enable_lora
        and not runner.is_multimodal
        and capacity is not None
        and 0 < runner.max_num_tokens <= capacity
        and runner.buffer_registry.has_slot("num_token_non_padded")
        and parallel.nnodes == 1
        and parallel.attn_dp_size == parallel.tp_size == parallel.moe_ep_size
        and parallel.tp_size > 1
        and (
            envs.SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER.get()
            or _can_replay_idle_rank(model.attn_backend)
        )
    )


class BreakableNPUGraphBackend(BreakableCudaGraphBackend):
    """NPU prefill graphs split at eager_on_graph break points."""

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
        debug_eager: bool = False,
    ) -> None:
        super().__init__(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
            debug_eager=debug_eager,
        )
        # torch.compile cannot contain the eager break points this backend
        # depends on (NPU decode still compiles through NPUGraphRunner).
        assert not get_flags().capture.enable_torch_compile, (
            "breakable NPU prefill graph does not support torch.compile; "
            "disable --enable-torch-compile or prefill graph"
        )
        # AllToAllV sizes its buffers from live per-expert counts read on the
        # host, which a captured segment cannot do.  Reject at construction so
        # the failure lands at startup, before any capture.
        if get_moe_a2a_backend().is_ascend_ops():
            config = get_moe_ascend_ops_config(
                is_draft=getattr(
                    cuda_graph_runner.model_runner, "is_draft_worker", False
                )
            )
            a3_fused_prefill = _supports_fused_prefill(cuda_graph_runner, config)
            if (
                a3_fused_prefill
                and not envs.SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER.get()
            ):
                # MLP sync supplies a MAX_LEN dummy request with zero live
                # rows. Use the standard graph slot for the MegaMoE mask.
                # The metadata builder must never read the dummy KV mapping.
                attn = cuda_graph_runner.model_runner.attn_backend
                attn.skips_prefill_metadata_on_idle_dp_rank = True
            if config.prefill != "allgather" and not a3_fused_prefill:
                raise ValueError(
                    "breakable NPU prefill graph requires ascend_ops prefill=allgather "
                    "or a supported single-chunk A3 DSpark fused_op configuration; "
                    "alltoallv reads live expert counts from the host, which capture "
                    "cannot do"
                )
