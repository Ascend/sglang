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
"""Generic paged expert offload: cache, prefetch, and multi-device budgets.

This package does not import quantization, the KV memory pool, or GGUF.
Accelerator support goes through ``torch.get_device_module``.
"""

from sglang.srt.layers.moe.paged_moe.adapter import (
    AscendPagedMoEAdapter,
    discover_moe_layers,
)
from sglang.srt.layers.moe.paged_moe.cache import HierarchicalLRUCache
from sglang.srt.layers.moe.paged_moe.config import PagedMoEConfig
from sglang.srt.layers.moe.paged_moe.coordinator import (
    DeviceBudgetPlan,
    DeviceLoadSnapshot,
    HeatLoadBudgetCoordinator,
    MigrationRecommendation,
    MultiDeviceCacheCoordinator,
)
from sglang.srt.layers.moe.paged_moe.device_ops import (
    AllPagesPinnedError,
    CacheBudgetExceededError,
    CPUDeviceBackend,
    CPUEventHandle,
    CPUStreamHandle,
    DeviceBackend,
    EventHandle,
    EventPool,
    EventPoolExhaustedError,
    PagedMoEError,
    RuntimeDiskReadError,
    StreamHandle,
    StreamPool,
    TorchAcceleratorBackend,
    TorchAcceleratorEventHandle,
    TorchAcceleratorStreamHandle,
    VirtualClock,
    allocate_host_tensor_like,
    async_copy_tensor,
    get_device_backend,
    host_pin_memory_available,
    is_npu_device,
)
from sglang.srt.layers.moe.paged_moe.manager import ExpertOffloadManager, swiglu_moe
from sglang.srt.layers.moe.paged_moe.page_table import (
    ExpertKey,
    ExpertPayload,
    HostExpertRegistry,
    LayerPageTable,
    PageEntry,
    PageState,
    RequestState,
)
from sglang.srt.layers.moe.paged_moe.predictor import (
    ExpertPredictor,
    NullPredictor,
    PredictedExpert,
    PredictionContext,
    RouterLookaheadPredictor,
)
from sglang.srt.layers.moe.paged_moe.telemetry import (
    PagedMoEMetrics,
    TelemetryCollector,
)

__all__ = [
    "AllPagesPinnedError",
    "AscendPagedMoEAdapter",
    "CPUDeviceBackend",
    "CPUEventHandle",
    "CPUStreamHandle",
    "CacheBudgetExceededError",
    "DeviceBackend",
    "DeviceBudgetPlan",
    "DeviceLoadSnapshot",
    "EventHandle",
    "EventPool",
    "EventPoolExhaustedError",
    "ExpertKey",
    "ExpertOffloadManager",
    "ExpertPayload",
    "ExpertPredictor",
    "HeatLoadBudgetCoordinator",
    "HierarchicalLRUCache",
    "HostExpertRegistry",
    "LayerPageTable",
    "MigrationRecommendation",
    "MultiDeviceCacheCoordinator",
    "NullPredictor",
    "PageEntry",
    "PageState",
    "PagedMoEConfig",
    "PagedMoEError",
    "PagedMoEMetrics",
    "PredictedExpert",
    "PredictionContext",
    "RequestState",
    "RouterLookaheadPredictor",
    "RuntimeDiskReadError",
    "StreamHandle",
    "StreamPool",
    "TelemetryCollector",
    "TorchAcceleratorBackend",
    "TorchAcceleratorEventHandle",
    "TorchAcceleratorStreamHandle",
    "VirtualClock",
    "allocate_host_tensor_like",
    "async_copy_tensor",
    "discover_moe_layers",
    "get_device_backend",
    "host_pin_memory_available",
    "is_npu_device",
    "swiglu_moe",
]
