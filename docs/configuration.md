# Configuration

Settings are environment variables read by the launch chain
(`start-dsv4-default.sh` → `launch-dsv4.sh` → `node-launch.sh`). Put them **on the same
line** as the start command, for example:

```bash
DSV4_PRESET=dspark-1 ./start-dsv4-default.sh
```

Model settings are passed to both ranks; the start aborts if the two ranks report
different settings. Watcher and gate settings apply on the leader.

## Presets

| Preset | What it sets |
|---|---|
| unset (default) | DSpark off, async scheduling on, prefix caching on, 8,192-token prefill chunks, KV cache 11,274,289,152 bytes |
| `dspark-1` | `DSV4_SPEC=on DSV4_PATCH=m1 DSV4_ASYNC=0 DSV4_PREFIX_CACHE=0 DSV4_MAX_BATCH=8192 DSV4_KV_CACHE_BYTES=7784628224 DSV4_CG_SIZES=1,2,3,4,5,6` |

A preset only fills in variables you have not set, so explicit variables override it.
Presets are never changed in place; a new set of values gets a new name.

## Variables

| Variable | Default | Values | Effect |
|---|---|---|---|
| `DSV4_PRESET` | unset | unset, `dspark-1` | Named setting set (above) |
| `DSV4_MAX_BATCH` | `8192` | `4096`, `8192`, `12288`, `16384` | Prefill chunk (`--max-num-batched-tokens`). 12288 and 16384 need `DSV4_KV_CACHE_BYTES` |
| `DSV4_KV_CACHE_BYTES` | derived from the chunk | bytes | KV cache size per node (`--kv-cache-memory-bytes`) |
| `DSV4_SPEC` | `off` | `off`, `on` | DSpark speculative decoding (5 draft tokens). Needs `DSV4_DIAG=1` |
| `DSV4_CG_SIZES` | unset | comma-separated sizes | `--cudagraph-capture-sizes`. With DSpark use `1,2,3,4,5,6`, so the 6-token verify step runs as a CUDA graph. The largest size must equal the capture size |
| `DSV4_ASYNC` | on when DSpark is off | `0`, `1` | `--async-scheduling` |
| `DSV4_PREFIX_CACHE` | `1` | `0`, `1` | `--enable-prefix-caching` |
| `DSV4_IDX_MODE` | `split` | `split`, `rowshard`, `off` | Lightning Indexer prefill: key split (ours), row sharding (vLLM #54951 + #61647, backported) or stock |
| `DSV4_ROWSHARD_MIN_ROWS` | `8192` | integer | `indexer_tp_shard_min_rows` for `rowshard` |
| `DSV4_PATCH` | `1` | `0`, `1`, `m1` | Chunked compressor GEMV patch; `m1` chunks only at one token per step (use with DSpark) |
| `DSV4_FI4732` | `1` | `0`, `1` | FlashInfer #4732 sparse-MLA module |
| `DSV4_DSPARK_LOADFIX` | `0` | `0`, `1` | DSpark draft-loader guard (vLLM #53984); only with `DSV4_SPEC=on` |
| `DSV4_DIAG` | `1` | `0`, `1` | NCCL and Torch diagnostic logging |
| `DSV4_PROFILE` | `0` | `0`, `1` | Torch profiler configuration |
| `DSV4_PEERWATCH` | `1` | `0`, `1` | Leader-side watch of the worker |
| `DSV4_LEADERWATCH` | `1` | `0`, `1` | Worker-side watch of the leader |
| `DSV4_BOOT_COMPACT` | `1` | `0`, `1` | Memory compaction during boot (`tools/boot-compact.sh`). Tunables `DSV4_BOOT_COMPACT_{PSI,FOR_S,MAX_RECLAIMS,GAP_S,MAX_S}` |
| `DSV4_MIN_FREE_GIB` | `100` | GiB | Minimum `MemFree` per node before the model loads |
| `DSV4_READINESS_TIMEOUT` | `900` | seconds | Time allowed to reach a healthy API |
| `DSV4_HF_CACHE` | see `node-launch.sh` | path | Hugging Face cache with the model weights |

## KV cache size for a 1M-token request

vLLM reserves KV cache for the tokens in flight. With async scheduling the number of
tokens in flight doubles. Measured need for one 1,048,576-token request:

| Async | Prefill chunk | Tokens in flight | KV cache needed |
|---|---|---|---|
| off | 4,096 | 4,096 | 5.401 GiB |
| on | 4,096 | 8,192 | 6.954 GiB |
| off | 8,192 | 8,192 | 6.954 GiB |
| on | 8,192 | 16,384 | 10.060 GiB |

That is 3.848 GiB plus 1.553 GiB per 4,096 tokens in flight. vLLM refuses to start if the
cache is smaller than the need.

## Fixed settings

Set in the launcher and not configurable: image `local/vllm-openai:46638857-fi0618`,
tensor parallelism 2, KV dtype `fp8_ds_mla`, attention backend
`FLASHINFER_MLA_SPARSE_DSV4`, MoE backend `deep_gemm`, `--gpu-memory-utilization 0.72`,
`--no-enable-flashinfer-autotune`, max model length 1,048,576, one request at a time.
