# DeepSeek V4.1 optimizations on Ascend A3

These options are off by default. The runtime checks for model type
`deepseek_v41` and Ascend 910C (arch22 and the 910_93 SoC family). Arch22
by itself also matches A2. Set the same options on every worker before
initializing the model and capturing graphs.

## DSpark and attention

| Environment variable | Scope |
| --- | --- |
| `SGLANG_OPT_DSV41_A3_DSPARK_MC2` | Reduce draft MC2 padding by one row per request when the explicit dispatch capacity covers every decode graph and matches the scheduler limit. |
| `SGLANG_OPT_DSV41_A3_VERIFY_PAGES` | Compact candidate pages and unpack the selected IDs for supported paged indexer layouts. Build the draft sliding window in a single launch. |
| `SGLANG_OPT_DSV41_A3_METADATA_GRAPH` | Include AICPU tiling in the DSpark metadata graph. Enable only after verifying that your runtime recomputes tiling for changed sequence lengths on replay. Leave it off for eager tiling after replay. |
| `SGLANG_OPT_DSV41_A3_VERIFY_FUSION` | Specialize fixed-width Engram hashes and reuse the DSpark greedy acceptance kernel. The latter requires `SGLANG_DSPARK_FUSED_ACCEPT_TAIL`, no acceptance synchronization, and a uniform greedy batch. Sampling and ragged batches retain their original acceptance paths. |
| `SGLANG_OPT_DSV41_A3_ENGRAM_PREFETCH` | With verify fusion and multiple streams, prefetch mapped Engram rows for target verification. Requires one pipeline stage and no scheduler-staged rows. |
| `SGLANG_OPT_DSV41_A3_FUSED_PREFILL_GRAPH` | Allow breakable prefill graphs with `ascend_ops` and `fused_op` for both phases. Requires single-node TP = attention DP = EP, a valid active-row count and a graph size within a single dispatch. Unsupported configurations still fail at setup. |

To overlap target metadata with the draft, enable the existing
`SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE` and
`SGLANG_OPT_DSV41_TARGET_METADATA_EARLY` switches along with metadata graph
capture. The target checks the graph key, batch size, and tensor views
before reusing staged work. A mismatch waits for the side stream and
rebuilds the metadata on the main stream.

## Routing and scheduling

| Environment variable | Scope |
| --- | --- |
| `SGLANG_OPT_DSV41_A3_EPLB_BOOTSTRAP` | Use online per-step expert counts for an early placement after 64 steps and for subsequent periodic placements. Requires dynamic dispatch, a single non-elastic EP group, and at least 64 recorder entries. |
| `SGLANG_OPT_DSV41_A3_EPLB_SHARD` | Divide online planning by layer across the existing EP group. |
| `SGLANG_OPT_DSV41_A3_EPLB_LOAD_WINDOW` | With sharded online planning, select representative steps from the globally reduced recorder. The first placement may wait up to three additional windows. |
| `SGLANG_OPT_DSV41_A3_EPLB_BULK_COPY` | Refresh captured W4A8 scale and bias storage in place when experts migrate. |
| `SGLANG_OPT_DSV41_A3_PACKED_GATE` | Pack dynamic replica maps for six-way routing over 384 logical experts. Preserve the order of replicas and refresh maps after online placement. |
| `SGLANG_OPT_DSV41_A3_VERIFY_MASK` | Share the active-row mask within a single target verification pass. |
| `SGLANG_OPT_DSV41_A3_GATE_DRAW_OVERLAP` | With packed maps, a shared verify mask and an available side stream, overlap the usual dynamic replica draw with Top-K. Rank-invariant routing bypasses this path. |
| `SGLANG_OPT_DSV41_A3_MHC_GATE_OVERLAP` | Start the owning FFN's deferred mHC computation after its gate projection. |
| `SGLANG_OPT_DSV41_A3_MHC_Q_OVERLAP` | Delay the next attention mHC computation until after the Q slice for eligible W8A8 target verification layers. |
| `SGLANG_OPT_DSV41_A3_DP_INFLIGHT` | Account for requests in transit when using `total_requests` with single-node, non-elastic attention DP. |
| `SGLANG_OPT_DSV41_A3_DP_FEEDBACK` | With in-flight accounting, one pipeline stage and no disaggregation, use scheduler acknowledgements and live request counts after retirement. Feedback stays out of the public load metrics. |

The expert planner changes where replicas live. The model still chooses
logical experts and the dynamic dispatcher selects their physical replicas.
Request admission uses the current scheduler load. Neither mechanism needs
a precomputed assignment or a particular prompt.

## Validation

Use the A3 tests in `test/registered/unit/npu/test_dsv41_a3_*.py` and
the breakable graph tests in `test/registered/unit/npu/graph_runner/`.
When comparing throughput, keep the workload and draft width fixed and
record accepted length alongside TPOT. Check greedy outputs and dynamic
routing before interpreting changes in throughput.
