"""CPU checks for the Inkling NPU fallback. No Ascend device was measured."""

from __future__ import annotations

import os

import pytest
import torch
from sglang.srt.hardware_backend.npu.inkling.dispatch import use_inkling_npu_path
from sglang.srt.hardware_backend.npu.inkling.moe import grouped_gemm, silu_and_mul
from sglang.srt.hardware_backend.npu.inkling.prologue import (
    prologue_decode,
    prologue_extend,
    prologue_verify,
)
from sglang.srt.hardware_backend.npu.inkling.residual import (
    fused_add_rmsnorm,
    npu_ar_scattered_sconv,
)
from sglang.srt.hardware_backend.npu.inkling.sconv import (
    causal_conv1d,
    fused_causal_conv1d_update_decode,
    fused_draft_extend_sconv_cache,
    fused_gather_scatter_to_sconv_cache,
    update_sconv_cache,
)


def _conv_inputs():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    weight = torch.ones(2, 3)
    cache = torch.tensor([[[10.0, 20.0], [30.0, 40.0]]])
    mask = torch.ones(1, 1, 1, dtype=torch.bool)
    safe = torch.tensor([0], dtype=torch.int64)
    cu = torch.tensor([0, 3], dtype=torch.int64)
    si = torch.zeros(3, dtype=torch.int32)
    return x, weight, cache, mask, safe, cu, si


def test_causal_conv_reads_cache_prefix_then_in_sequence_history():
    x, weight, cache, mask, safe, cu, si = _conv_inputs()
    out = causal_conv1d(
        x, weight, cache, mask, safe, cu, si, use_residual=False, is_decode=False
    )
    expect = torch.tensor([[41.0, 62.0], [34.0, 46.0], [9.0, 12.0]])
    assert torch.equal(out, expect)


def test_causal_conv_mask_drops_prefix_and_decode_keeps_it():
    x, weight, cache, _mask, safe, cu, si = _conv_inputs()
    masked = causal_conv1d(
        x,
        weight,
        cache,
        torch.zeros(1, 1, 1, dtype=torch.bool),
        safe,
        cu,
        si,
        use_residual=False,
        is_decode=False,
    )
    assert torch.equal(masked[0], torch.tensor([1.0, 2.0]))
    decoded = causal_conv1d(
        x,
        weight,
        cache,
        torch.zeros(1, 1, 1, dtype=torch.bool),
        safe,
        cu,
        si,
        use_residual=False,
        is_decode=True,
    )
    assert torch.equal(decoded[0], torch.tensor([41.0, 62.0]))


def test_causal_conv_silu_residual_and_empty():
    x, weight, cache, mask, safe, cu, si = _conv_inputs()
    raw = causal_conv1d(
        x, weight, cache, mask, safe, cu, si, use_residual=False, is_decode=False
    )
    fused = causal_conv1d(
        x,
        weight,
        cache,
        mask,
        safe,
        cu,
        si,
        activation="silu",
        use_residual=True,
        is_decode=False,
    )
    manual = raw.sigmoid() * raw + x
    assert torch.allclose(fused, manual)
    empty = causal_conv1d(
        x[:0],
        weight,
        cache,
        mask,
        safe,
        torch.tensor([0, 0]),
        si[:0],
        use_residual=False,
    )
    assert empty.shape == (0, 2)


def test_causal_conv_does_not_leak_across_sequences_or_pad_slots():
    x = torch.tensor([[4.0, 0.0], [5.0, 0.0]])
    weight = torch.ones(2, 2)
    cache = torch.tensor([[[9.0, 0.0]], [[3.0, 0.0]]])
    mask = torch.ones(2, 1, 1, dtype=torch.bool)
    safe = torch.tensor([-1, 1], dtype=torch.int64)
    cu = torch.tensor([0, 1, 2], dtype=torch.int64)
    si = torch.tensor([0, 1], dtype=torch.int32)
    out = causal_conv1d(
        x, weight, cache, mask, safe, cu, si, use_residual=False, is_decode=False
    )
    # Sequence 0 has a PAD slot, so its prefix is 0 and only the current tap remains.
    assert torch.equal(out[0], torch.tensor([4.0, 0.0]))
    # Sequence 1 reads slot 1, not slot 0's 9.
    assert torch.equal(out[1], torch.tensor([3.0 + 5.0, 0.0]))


def test_update_sconv_cache_long_short_and_pad():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    cache = torch.tensor([[[9.0, 9.0], [8.0, 8.0]], [[7.0, 7.0], [6.0, 6.0]]])
    indices = torch.tensor([0, -1], dtype=torch.int32)
    has_state = torch.tensor([True, True])
    update_sconv_cache(
        x, cache, indices, has_state, torch.tensor([0, 3, 3], dtype=torch.int32)
    )
    assert torch.equal(cache[0], torch.tensor([[3.0, 4.0], [5.0, 6.0]]))
    assert torch.equal(cache[1], torch.tensor([[7.0, 7.0], [6.0, 6.0]]))

    short_x = torch.tensor([[1.0, 1.0]])
    short_cache = torch.tensor([[[4.0, 0.0], [5.0, 0.0]]])
    update_sconv_cache(
        short_x,
        short_cache,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([True]),
        torch.tensor([0, 1], dtype=torch.int32),
    )
    assert torch.equal(short_cache[0], torch.tensor([[5.0, 0.0], [1.0, 1.0]]))

    cold = torch.tensor([[[4.0, 0.0], [5.0, 0.0]]])
    update_sconv_cache(
        short_x,
        cold,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([False]),
        torch.tensor([0, 1], dtype=torch.int32),
    )
    assert torch.equal(cold[0], torch.tensor([[0.0, 0.0], [1.0, 1.0]]))


def test_decode_shifts_cache_and_scales_history():
    x = torch.tensor([[3.0, 0.0]])
    weight = torch.ones(2, 3)
    cache = torch.tensor([[[1.0, 0.0], [2.0, 0.0]]])
    indices = torch.tensor([0], dtype=torch.int32)
    out = fused_causal_conv1d_update_decode(
        x, weight, cache, indices, torch.ones(1, dtype=torch.bool), use_residual=False
    )
    assert torch.equal(out, torch.tensor([[6.0, 0.0]]))
    assert torch.equal(cache[0], torch.tensor([[2.0, 0.0], [3.0, 0.0]]))

    masked_cache = torch.tensor([[[1.0, 0.0], [2.0, 0.0]]])
    masked = fused_causal_conv1d_update_decode(
        x,
        weight,
        masked_cache,
        indices,
        torch.zeros(1, dtype=torch.bool),
        use_residual=False,
    )
    assert torch.equal(masked, torch.tensor([[3.0, 0.0]]))
    assert torch.equal(masked_cache[0], torch.tensor([[0.0, 0.0], [3.0, 0.0]]))


def test_decode_pad_does_not_write_and_track_copies_window():
    x = torch.tensor([[3.0, 1.0], [4.0, 1.0]])
    weight = torch.ones(2, 2)
    cache = torch.zeros(3, 1, 2)
    cache[0, 0] = torch.tensor([8.0, 8.0])
    out = fused_causal_conv1d_update_decode(
        x,
        weight,
        cache,
        torch.tensor([-1, 0], dtype=torch.int32),
        torch.ones(2, dtype=torch.bool),
        use_residual=False,
        track_mask=torch.tensor([False, True]),
        track_indices=torch.tensor([0, 2], dtype=torch.int64),
    )
    assert torch.equal(out[0], x[0])
    assert torch.equal(cache[0, 0], torch.tensor([4.0, 1.0]))
    assert torch.equal(cache[2, 0], cache[0, 0])
    assert torch.equal(cache[1], torch.zeros(1, 2))


def test_gather_and_draft_extend_are_bit_exact_copies():
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    cache = torch.zeros(2, 2, 2)
    fused_gather_scatter_to_sconv_cache(
        hidden,
        cache,
        torch.tensor([[0, 2], [1, 3]], dtype=torch.int32),
        torch.tensor([True, False]),
        torch.tensor([1, 0], dtype=torch.int64),
    )
    assert torch.equal(cache[1], hidden[[0, 2]])
    assert torch.equal(cache[0], torch.zeros(2, 2))

    draft_cache = torch.tensor([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    drafts = torch.tensor([[4.0, 0.0], [5.0, 0.0]])
    fused_draft_extend_sconv_cache(
        drafts,
        draft_cache,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        draft_token_num=2,
    )
    # virtual = [1, 2, 3, 4, 5], window at accepted=2 is [3, 4, 5]
    assert torch.equal(draft_cache[0, :, 0], torch.tensor([3.0, 4.0, 5.0]))

    untouched = draft_cache.clone()
    fused_draft_extend_sconv_cache(
        drafts,
        untouched,
        torch.tensor([-1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        draft_token_num=2,
    )
    assert torch.equal(untouched, draft_cache)


def test_residual_fusion_rereads_rounded_sum_and_rejects_sharded_world():
    contribution = torch.tensor([[3.0, 0.0]])
    residual = torch.tensor([[1.0, 0.0]])
    gamma = torch.tensor([1.0, 2.0])
    updated, norm = fused_add_rmsnorm(contribution, residual, gamma, eps=0.0)
    assert updated.data_ptr() == residual.data_ptr()
    assert torch.equal(residual, torch.tensor([[4.0, 0.0]]))
    # mean square is 8, rsqrt is 1/sqrt(8), times gamma.
    expect = torch.tensor([[4.0 / (8.0**0.5), 0.0]])
    assert torch.allclose(norm, expect)

    hidden = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    weight = torch.zeros(2, 2)
    weight[:, 1] = 1
    cache = torch.zeros(1, 1, 2)
    conv = npu_ar_scattered_sconv(
        hidden,
        cache,
        torch.tensor([0], dtype=torch.int64),
        torch.ones(1, 1, 1, dtype=torch.bool),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([False]),
        torch.tensor([0, 2], dtype=torch.int64),
        torch.zeros(2, dtype=torch.int32),
        weight,
        activation=None,
        use_residual=False,
        world_size=1,
        out_local=None,
        norm_gamma=None,
        norm_residual=None,
        norm_out=None,
        norm_eps=0.0,
        full_update=True,
        cache_col0=0,
    )
    assert torch.equal(conv, hidden)
    with pytest.raises(NotImplementedError):
        npu_ar_scattered_sconv(
            hidden,
            cache,
            torch.tensor([0], dtype=torch.int64),
            torch.ones(1, 1, 1, dtype=torch.bool),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([False]),
            torch.tensor([0, 2], dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            weight,
            activation=None,
            use_residual=False,
            world_size=2,
            out_local=None,
            norm_gamma=None,
            norm_residual=None,
            norm_out=None,
            norm_eps=0.0,
            full_update=True,
            cache_col0=0,
        )
    with pytest.raises(NotImplementedError):
        npu_ar_scattered_sconv(
            hidden,
            cache,
            torch.tensor([0], dtype=torch.int64),
            torch.ones(1, 1, 1, dtype=torch.bool),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([False]),
            torch.tensor([0, 2], dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            weight[:1],
            activation=None,
            use_residual=False,
            world_size=1,
            out_local=None,
            norm_gamma=None,
            norm_residual=None,
            norm_out=None,
            norm_eps=0.0,
            full_update=False,
            cache_col0=1,
        )


def test_silu_and_mul_layouts_weights_and_rejections():
    interleaved = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    packed = torch.tensor([[1.0, 3.0, 2.0, 4.0]])
    left = silu_and_mul(interleaved, use_interleaved=True)
    right = silu_and_mul(packed, use_interleaved=False)
    manual = torch.tensor(
        [
            [
                torch.nn.functional.silu(torch.tensor(1.0)) * 2,
                torch.nn.functional.silu(torch.tensor(3.0)) * 4,
            ]
        ]
    )
    assert torch.allclose(left, manual)
    assert torch.allclose(right, manual)
    scaled = silu_and_mul(interleaved, topk_weights=torch.tensor([0.5]))
    assert torch.allclose(scaled, manual * 0.5)
    empty = silu_and_mul(torch.empty(0, 4))
    assert empty.shape == (0, 2)
    with pytest.raises(ValueError):
        silu_and_mul(torch.empty(0, 4), topk_weights=torch.ones(1))
    with pytest.raises(ValueError):
        silu_and_mul(torch.ones(1, 3))
    with pytest.raises(ValueError):
        silu_and_mul(interleaved, topk_weights=torch.ones(2))


def test_grouped_gemm_matches_per_expert_matmul_and_rejects_bad_offs():
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = torch.tensor([[[1.0, 0.0]], [[0.0, 2.0]]])
    offs = torch.tensor([0, 2, 3], dtype=torch.int32)
    counts = torch.tensor([2, 1], dtype=torch.int32)
    out = grouped_gemm(a, b, 2, counts, offs)
    assert torch.equal(out, torch.tensor([[1.0], [0.0], [2.0]]))
    with pytest.raises(ValueError):
        grouped_gemm(a, b, 2, torch.tensor([1, 1]), offs)
    assert grouped_gemm(
        a[:0], b, 2, torch.zeros(2, dtype=torch.int32), torch.tensor([0, 0, 0])
    ).shape == (
        0,
        1,
    )
    with pytest.raises(ValueError):
        grouped_gemm(
            a[:0],
            b,
            2,
            torch.tensor([1, 0], dtype=torch.int32),
            torch.tensor([0, 1, 1]),
        )


def _prologue_buffers(tokens: int = 1):
    head = 128
    qkvr = torch.ones(tokens, head * 3) * 2
    k_cache = torch.zeros(1, 1, head)
    v_cache = torch.zeros(1, 1, head)
    weight = torch.zeros(head, 2)
    weight[:, 1] = 1
    gamma = torch.ones(head)
    k_buf = torch.zeros(2, head)
    v_buf = torch.zeros(2, head)
    return qkvr, k_cache, v_cache, weight, gamma, k_buf, v_buf


def test_decode_prologue_norms_and_stores_kv():
    qkvr, k_cache, v_cache, weight, gamma, k_buf, v_buf = _prologue_buffers()
    q_norm, k_norm, v_conv, scale = prologue_decode(
        qkvr,
        k_cache,
        v_cache,
        torch.tensor([0], dtype=torch.int32),
        torch.ones(1, dtype=torch.bool),
        weight,
        weight.clone(),
        gamma,
        gamma.clone(),
        0.0,
        torch.tensor([1], dtype=torch.int64),
        k_buf,
        v_buf,
        0,
        128,
        256,
        128,
        128,
        use_residual=False,
    )
    assert scale is None
    assert torch.allclose(q_norm, torch.ones_like(q_norm))
    assert torch.allclose(k_norm, torch.ones_like(k_norm))
    assert torch.equal(v_conv, qkvr[:, 256:])
    assert torch.allclose(k_buf[1], k_norm[0])
    assert torch.equal(v_buf[1], v_conv[0])
    assert torch.equal(k_buf[0], torch.zeros(128))


def test_extend_prologue_keeps_sequences_apart():
    qkvr, k_cache, v_cache, weight, gamma, k_buf, v_buf = _prologue_buffers(tokens=2)
    k_cache = torch.zeros(2, 1, 128)
    k_cache[1, 0] = 4
    v_cache = torch.zeros(2, 1, 128)
    q_norm, k_norm, _v_conv, _scale = prologue_extend(
        qkvr,
        k_cache,
        v_cache,
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([[[True]], [[False]]]),
        torch.tensor([True, True]),
        torch.tensor([0, 1, 2], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int32),
        weight,
        weight.clone(),
        gamma,
        gamma.clone(),
        0.0,
        torch.tensor([0, 1]),
        k_buf,
        v_buf,
        0,
        128,
        256,
        128,
        128,
        use_residual=False,
        do_cache_update=True,
    )
    assert q_norm.shape == (2, 128)
    # Masked sequence 1 must not absorb slot 1's prefix of 4 (that tap weight is 0).
    assert torch.allclose(k_norm[1], torch.ones(128), atol=1e-5)
    assert torch.equal(k_cache[0, 0], qkvr[0, 128:256])


def test_prologue_refuses_mxfp8_tau_bad_heads_and_windows():
    qkvr, k_cache, v_cache, weight, gamma, k_buf, v_buf = _prologue_buffers()
    common = {
        "q_off": 0,
        "k_off": 128,
        "v_off": 256,
        "dq": 128,
        "dkv": 128,
        "activation": None,
        "use_residual": False,
    }
    with pytest.raises(NotImplementedError):
        prologue_decode(
            qkvr,
            k_cache,
            v_cache,
            torch.tensor([0], dtype=torch.int32),
            torch.ones(1, dtype=torch.bool),
            weight,
            weight,
            gamma,
            gamma,
            0.0,
            torch.tensor([0]),
            k_buf,
            v_buf,
            mxfp8_quant=True,
            **common,
        )
    with pytest.raises(NotImplementedError):
        prologue_decode(
            qkvr,
            k_cache,
            v_cache,
            torch.tensor([0], dtype=torch.int32),
            torch.ones(1, dtype=torch.bool),
            weight,
            weight,
            gamma,
            gamma,
            0.0,
            torch.tensor([0]),
            k_buf,
            v_buf,
            log_scaling_tau=torch.ones(1),
            **common,
        )
    with pytest.raises(NotImplementedError):
        prologue_decode(
            qkvr,
            k_cache,
            v_cache,
            torch.tensor([0], dtype=torch.int32),
            torch.ones(1, dtype=torch.bool),
            weight,
            weight,
            gamma,
            gamma,
            0.0,
            torch.tensor([0]),
            k_buf,
            v_buf,
            log_scaling_tau=torch.empty(0),
            **common,
        )
    with pytest.raises(ValueError):
        prologue_decode(
            qkvr[:, :192],
            k_cache,
            v_cache,
            torch.tensor([0], dtype=torch.int32),
            torch.ones(1, dtype=torch.bool),
            weight[:64],
            weight[:64],
            gamma[:64],
            gamma[:64],
            0.0,
            torch.tensor([0]),
            k_buf,
            v_buf,
            q_off=0,
            k_off=64,
            v_off=128,
            dq=64,
            dkv=64,
        )
    with pytest.raises(NotImplementedError):
        prologue_verify(
            qkvr,
            k_cache,
            v_cache,
            torch.tensor([0], dtype=torch.int32),
            torch.ones(1, 1, 1, dtype=torch.bool),
            weight,
            weight,
            torch.ones(1),
            torch.empty(0),
            gamma,
            gamma,
            0.0,
            torch.tensor([0]),
            k_buf,
            v_buf,
            draft_token_num=1,
            **common,
        )


def test_dispatch_follows_device_and_env(monkeypatch):
    cpu = torch.zeros(1)

    class _Npu:
        class device:
            type = "npu"

    monkeypatch.delenv("SGLANG_INKLING_NPU_FALLBACK", raising=False)
    assert use_inkling_npu_path(cpu) is False
    assert use_inkling_npu_path(_Npu()) is True
    monkeypatch.setenv("SGLANG_INKLING_NPU_FALLBACK", "1")
    assert use_inkling_npu_path(cpu) is True
    assert os.environ["SGLANG_INKLING_NPU_FALLBACK"] == "1"


def test_public_wrappers_take_the_fallback_and_leave_cuda_unloaded(monkeypatch):
    monkeypatch.setenv("SGLANG_INKLING_NPU_FALLBACK", "1")

    def _boom(*_args, **_kwargs):
        raise AssertionError("CUDA JIT must stay unloaded on the NPU fallback")

    import sglang.kernels.jit.utils as jit_utils
    import sglang.kernels.ops.mamba.inkling_sconv as sconv_mod
    import sglang.kernels.ops.moe.inkling_moe as moe_mod

    monkeypatch.setattr(jit_utils, "load_jit", _boom)
    monkeypatch.setattr(sconv_mod, "load_jit", _boom)
    monkeypatch.setattr(moe_mod, "load_jit", _boom, raising=False)

    x, weight, cache, mask, safe, cu, si = _conv_inputs()
    out = sconv_mod.causal_conv1d(
        x, weight, cache, mask, safe, cu, si, use_residual=False
    )
    assert torch.equal(out[2], torch.tensor([9.0, 12.0]))
    down = moe_mod.silu_and_mul(torch.tensor([[0.0, 1.0, 0.0, 1.0]]))
    assert down.shape == (1, 2)

    monkeypatch.delenv("SGLANG_INKLING_NPU_FALLBACK", raising=False)
    with pytest.raises(AssertionError, match="CUDA JIT"):
        sconv_mod.causal_conv1d(x, weight, cache, mask, safe, cu, si)
