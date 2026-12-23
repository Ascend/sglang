"""Row layout at the NPU GLM Zigzag prefill MoE boundary."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.moe.utils import (
    get_deepep_mode,
    get_moe_a2a_backend,
    get_moe_ascend_ops_config,
)
from sglang.srt.runtime_context import get_forward, get_parallel


class ZigzagMoERows(NamedTuple):
    """CPU slicing bounds and the optional device prefix bound for TopK."""

    local: int
    maximum: int
    physical: int
    routed: int
    num_token_non_padded: Optional[torch.Tensor]

    @classmethod
    def for_batch(cls, meta, query_ends: torch.Tensor) -> Optional[ZigzagMoERows]:
        parallel = get_parallel()
        # Only here does one EP rank consume exactly one local CP shard.
        # In particular, the no-A2A path gathers multiple padded shards.
        if not (parallel.attn_cp_size == parallel.tp_size == parallel.moe_ep_size):
            return None

        backend = get_moe_a2a_backend()
        if backend.is_deepep():
            mode = get_deepep_mode().resolve(get_forward().is_extend_in_batch)
            if not mode.is_normal() or envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.get() > 0:
                return None
            variable_rows = True
        elif backend.is_ascend_ops():
            if get_moe_ascend_ops_config().prefill != "fused_op":
                return None
            # A2/A3 need equal physical rows. A5 accepts unequal lengths
            # and does not accept an active mask.
            variable_rows = is_npu_arch35()
        elif backend.is_ascend_fuseep():
            variable_rows = False
        else:
            return None

        rank = parallel.attn_cp_rank
        lengths = meta.per_rank_logical_token or meta.per_rank_actual_token
        local, maximum = lengths[rank], max(lengths)
        physical = meta.per_rank_actual_token[rank]
        routed = local if variable_rows else maximum
        assert 0 < local <= routed <= physical
        # The final cumulative Q end already holds local on device. Reuse
        # it for every layer without a separate host-to-device transfer.
        bound = query_ends[-1] if local < routed else None
        return cls(local, maximum, physical, routed, bound)

    def run(self, moe_forward, hidden_states, forward_batch, input_ids_global):
        assert hidden_states.shape[0] == self.physical
        if self.routed < self.physical:
            hidden_states = hidden_states[: self.routed]
            if input_ids_global is not None:
                input_ids_global = input_ids_global[: self.routed]
        output = moe_forward(
            hidden_states, forward_batch, input_ids_global=input_ids_global
        )
        if self.local == self.physical:
            return output
        # The shared expert can produce nonzero values on inactive rows.
        return F.pad(output[: self.local], (0, 0, 0, self.physical - self.local))
