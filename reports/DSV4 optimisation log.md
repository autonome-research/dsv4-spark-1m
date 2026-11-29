# DSV4 optimisation log

Engineering log for serving DeepSeek-V4-Flash-0731 (NVFP4) on two GB10 nodes. This is a running record of what we changed, why, how we measured it, and what happened. It is append-only. Corrections are added as new dated notes and never silently edited away.

- **Owner:** the user account. Entries are written by Claude from measurements taken in the session.
- **Background research:** `reports/DSV4 on two GB10 optimisation.md`, which holds the hypotheses and estimates; this log holds what was measured.
- **Started:** 2026-10-12.

## How to read this log

| Field | Meaning |
|---|---|
| Status | `RUNNING`, `SUCCESS`, `FAILED`, `PARTIAL`, `INCONCLUSIVE`, `SUPERSEDED` |
| Evidence tags | **[measured]** comes from a log, benchmark or counter. **[inferred]** follows from measured facts but was not directly observed. **[hypothesis]** is not tested yet. |
| Times | Local time is UTC-7. Container logs use UTC, and each entry says which one it uses. |

Each experiment records the question, its first-principles reasoning, the change, the method, the result, a verdict with analysis, and the next step. Decisions with lasting effect also go in the decision record at the end.

## Goal and success criteria

| # | Criterion | Target | Status |
|---|---|---|---|
| G1 | One request at 1M context on 2×GB10, TP=2 | completes with no OOM, wedge or crash | **Met** 2026-10-12 (E06) |
| G2 | Boot is repeatable without manual recovery | clean boot with guards on | **Met** (E05) |
| G3 | Decode speed at long context | near the bandwidth ceiling; the report estimates 29–33 tok/s with DSpark off | **Open**: 26.93 tok/s at 4K (E07.8); 26.29 at 64K and 24.76 at 1M (E07.6, before the patch); was 23.56 / 21.08 (E07.0 / E06) |
| G4 | Prefill speed | improve 1M TTFT (currently 18.5 min) | **Improving**: 1M TTFT 13.6 min (1,274 tok/s) with the split indexer (E12b, −19.5 % against the same-client baseline of 1,010.3 s); 16.8 min / 64K 29.8 s with 8192 chunks (E10); was 17.7 min / 46.1 s (E07.6) |
| G5 | Latency after idle | first request after idle ≈ warm latency | **Met** (E09): 0.16–0.27 s after 30–60 min idle. A live WiFi roam has not been observed yet |

## Scoreboard: best known numbers

Config C1 (see below), DSpark off. Measured 2026-10-12, single request, 256 output tokens, `ignore_eos`, thinking off. Tool: `scratchpad/ctxbench.py`.

| Context | Prompt tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) |
|---|---|---|---|---|
| 4K | 3,827 | 1.8 | 2,163 | 22.79 |
| 32K | 32,711 | 16.2 | 2,018 | 22.25 |
| 128K (warm) | 131,627 | 69.9 | 1,884 | 21.74 |
| 512K | 526,689 | 396.1 | 1,330 | 21.62 |
| 1M | 1,045,933 | 1,113.3 | 939 | 21.08 |

Memory headroom during the 512K and 1M runs [measured]: leader MemAvailable about 8–9 GiB, worker about 16 GiB, memory PSI 0. The guard's floor is 6 GiB.

## Environment (fixed unless an entry says otherwise)

| Item | Value |
|---|---|
| Nodes | spark-61dd (leader, 192.168.200.10) and gx10-6d0c (worker, 192.168.200.11). GB10, 121.7 GiB unified memory each |
| OS / driver | kernel 6.17.0-1032-nvidia, driver 610.57.04, CUDA UMD 13.3 |
| Interconnect | ConnectX-7 RoCE, two devices (rocep1s0f1, roceP2p1s0f1). NCCL over IB verbs, GDR 0 |
| Image | `local/vllm-openai:46638857-fi0618`: vLLM 0.26.1rc1.dev1219+g46638857f, FlashInfer 0.6.18.dev20260819 |
| Model | deepseek-v4-flash-0731, NVFP4 weights, 73.85 GiB per rank after load [measured] |

### Config C1: current known-good

- Launch scripts are in `/srv/dsv4/run/`, a modified copy of Velvet's `/srv/dsv4/live/`. The launcher is `start-dsv4-default.sh`.
- Parallelism and kernels: TP=2 across both nodes, KV dtype `fp8_ds_mla`, attention `FLASHINFER_MLA_SPARSE_DSV4`, MoE `deep_gemm`, DSpark off.
- KV cache: `--kv-cache-memory-bytes 9663676416` (9 GiB). This gives 1,747,385 KV tokens, or 1.67× of 1M [measured].
- Flags: `--enable-prefix-caching --no-async-scheduling --enable-chunked-prefill --no-enable-flashinfer-autotune`.
- Environment variables: `UCX_MEM_MMAP_HOOK_MODE=none`, `UCX_RCACHE_MAX_UNRELEASED=1024`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`.
- Host settings: `vm.compaction_proactiveness=20` (kernel default) and `nvidia-smi -lgc 0,2100` on both nodes.
- Diagnostics left on: `NCCL_DEBUG=INFO` with `NCCL_DEBUG_SUBSYS=INIT,NET,COLL`, which writes one log line per collective, plus `TORCH_NCCL_DESYNC_DEBUG=1`. E07 asks whether these cost decode speed.
- Runtime compile cache: `/srv/dsv4/runtime-cache/46638857-fi0618-sm121`. It started empty on 2026-10-12.

---

## Experiment log

### E01: Run Velvet's launcher from a second account (2026-10-12) · SUCCESS

- **Question:** Can the attended T2 launch framework run from the user account without changing Velvet's live files?
- **Change:** Copied the scripts to `/srv/dsv4/run/`. HERE, the guard, observer, cache and diagnostics paths now point at that copy or at `$HOME`. scp targets `"$PEER:"`. The worker IPs were added to the `gx10` ssh Host entry. Scripts were made executable. The weights mount stays Velvet's HF cache, mounted by the docker daemon.
- **Result:** The launcher reached the admission, guard and launch stages [measured].
- **Failures fixed along the way** [measured]:
  1. Raw-IP ssh to the worker failed with a publickey error.
  2. The observer script was not executable.
  3. "another attended T2 admission is active": a leftover guard process had inherited the flock file descriptor. The guard now starts with `{LOCK_FD}>&-`, and `stop_guards()` is called on abort.
  4. The container name clashed with an exited container. `park_stale()` now renames exited `dsv4-leader`/`dsv4-worker` containers to `*-<run>-parked`.

### E02: Guard alert at weight reservation, caused by page cache (2026-10-12) · SUCCESS

- **Observation** [measured]: The guard aborted the boot with `residual_growth>8GiB/10s+psi_stall` while each rank reserved about 78 GiB for weights. About 59 GiB of page cache was resident when the launch began.
- **First principles:** On GB10, GPU allocations come out of the same physical memory as page cache. A large allocation while free memory is full of cache forces direct reclaim and compaction inside the allocation path, which shows up as PSI and D-state.
- **Change:** Before launch, the script runs `sudo -n gb10-reclaim` (drop_caches plus compact_memory) on both nodes. It then requires MemFree ≥ `DSV4_MIN_FREE_GIB=100` on both, and reclaims again after "Loading weights took".
- **Result:** The weight-reservation alert did not recur on later boots [measured]. The weight load itself took 150.3 s [measured, 2026-10-12 18:12 UTC boot].

### E03: `vm.compaction_proactiveness=0` (2026-10-12) · FAILED, no benefit shown

- **Reason for trying it:** The research report recommended 0, so that background compaction would not compete with the model.
- **Result** [measured]:
  - With 0 set on both nodes, the boot still aborted at KV allocation. The 18:13 UTC alert was `D-state>10s` on the leader with PSI 33.3 and MemAvailable 21 GiB. The D-state processes included Velvet's `nvtop` (pid 394774).
  - The setting was restored to 20 at 18:17 UTC.
  - The next boot, at 19:31 UTC, still alerted at KV allocation: `residual_growth+psi_stall`, leader PSI 7.7, worker PSI 8.3.
- **Verdict:** Neither value prevented the KV-allocation stall, so 0 had no benefit. 20 is the kernel default, and we keep it because there is no evidence for changing it.
- **Correction (2026-10-12, local evening):** An earlier chat summary said 0 "made the stalls worse". The measurements above do not support that claim. They show only that 0 did not help.
- **Pausing `nvtop`:** Velvet's `nvtop` was paused with SIGSTOP on both nodes because it appeared in D-state. The stall continued after the pause [measured]. The pause is still in place, and `sudo pkill -CONT nvtop` resumes it.

### E04: KV cache size pinned instead of profiled (2026-10-12) · SUCCESS

- **First principles:** Profiling sizes KV from whatever memory is free at that moment, so the size varies between boots. Earlier boots gave 3.08×–3.29× of 1M, up to 3,450,683 tokens [measured, 03:46 UTC]. That uses memory we don't need for single-request 1M and removes headroom.
- **Change:** `--kv-cache-memory-bytes 9663676416` (9 GiB).
- **Result:** 1,747,385 tokens, which is 1.67× of 1M and the same on every boot [measured]. MemAvailable during the 1M request stayed at 8–9 GiB on the leader and 16 GiB on the worker [measured].

### E05: Boot-phase guard rules (2026-10-12) · SUCCESS. User approved: "Loosen guard at boot"

- **Observation** [measured]: Every boot shows a brief direct-reclaim stall during KV allocation, and it clears by itself. The strict serving-mode rules (residual growth over 8 GiB in 10 s with PSI above 1.0, or D-state over 10 s) aborted the boot every time.
- **Change** in `dsv4-t2-guard.py`. The strict original is kept as `.strict`.
  - Boot mode lasts until the launcher touches `runs/<id>/<role>/serving` after API readiness.
  - In boot mode, the guard alerts only when PSI some avg10 stays above 40 for 30 s, or when a process is in D-state for more than 60 s.
  - MemAvailable < 6 GiB alerts in both modes. Serving mode keeps the strict rules.
  - The rules were unit-tested against the readings that had alerted earlier.
- **Result** [measured]:
  - Run `dsv4-t2-20261012T195705Z-779454` was admitted at 19:57:05 UTC, and the API was ready at 20:02:46 UTC (5 min 41 s, including attended steps).
  - The KV-allocation stall peaked at leader PSI ≈ 9 and worker PSI ≈ 29 and cleared in about 40 s.
- **Consequence:** The server is protected less during boot. Serving-mode protection is unchanged.

### E06: Context sweep to 1M (2026-10-12) · SUCCESS. G1 met

- **Method:**
  - `ctxbench.py` builds a prompt of random filler words with a unique UUID prefix, which defeats the prefix cache. The filler length is calibrated with `/tokenize`.
  - Requests are streamed, generate 256 tokens with `ignore_eos`, and have thinking off.
  - Runs at 512K and 1M were wrapped in `run-guarded.sh`. It kills the client if MemAvailable drops below 6 GiB or PSI stays above 40 for 10 samples on either node.
- **Result:** See the scoreboard.
- **First-request effects** [measured]:
  - The first 4K request had TTFT 2.8 s; the repeat had 1.8 s.
  - The first 128K request had TTFT 164.9 s; the repeat had 69.9 s.
  - During the first 128K request, the leader log shows a TileLang JIT compile (20:07:04 UTC) and a Triton JIT warning (`BuildPrefillChunkMetadataKernel`, 20:10:59 UTC).
- **Analysis:**
  - Decode is nearly flat: −7.5% from 4K to 1M. That suggests per-token cost is dominated by weights and communication rather than by attention over the KV cache [inferred].
  - Prefill falls from about 2,000 tok/s at 4K–128K to 939 tok/s at 1M. Attention cost grows with context, which is consistent with this [inferred].
  - vLLM's logged "Avg prompt throughput" (13k–104k tok/s) is a logging artifact. Use client-side TTFT instead.

### E06a: Serving-mode guard alert during the first 128K request · INCONCLUSIVE, root cause not proven

- **Observation** [measured]: At 20:07 UTC the leader guard latched `D-state>10s` with PSI 66.4 and MemAvailable 11 GiB. The D-state process was pid 792621.
- **What the process was:**
  - `observer.err` records `timeout ... nvidia-smi --query-compute-apps` being killed. The wrapper's pid was 792620, adjacent to 792621.
  - So the D-state process was very likely the observer's `nvidia-smi` [inferred], not a vLLM process.
  - The observer stopped recording at that point.
- **Interpretation:** Memory pressure rose during the first long prefill and coincided with JIT compiles. `nvidia-smi` blocked behind it. No request failed, and the 128K repeat was clean [measured]. Which of JIT, prefill working set or `nvidia-smi` caused the PSI spike is not determined.
- **Current state:** The alert is still latched. It is passive, so the server has no automatic protection right now.

### E07: Decode gap, 23.6 vs 29–33 tok/s · RUNNING

- **Fact:** Decode is about 25–30% below the bandwidth-based estimate in the research report: about 25 ms of memory time at 205 GB/s, giving 30–35 ms per step, or 29–33 tok/s.
- **First-principles model:** Time per token = weight and KV reads ÷ bandwidth + per-layer cross-node collectives (latency-bound at batch 1) + host gaps between steps + kernel inefficiency (kernels not reaching bandwidth).

**E07.0: Baseline on C1 + E09** (2026-10-13, run 161723Z) [measured]

- **Method:** `ctxbench.py 4096 512`, run three times back-to-back on a warm server. Data is in `/srv/dsv4/run/data/E07/baseline.jsonl`.

| Run | Decode (tok/s) | TTFT (s) |
|---|---|---|
| 1 | 23.56 | 1.8 |
| 2 | 23.55 | 1.7 |
| 3 | 23.64 | 1.7 |
| **Median** | **23.56 (42.4 ms per token)** | |

- **Repeatability:** the spread is ±0.2%, so changes of about 1% are detectable.
- **Longer outputs:** a 1,200-token decode at 1K context gave 23.71 tok/s. The 10-12 figure of 22.79 used 256 tokens, which includes more ramp-up.
- **One-off first TTFT:** one 752-token prompt had a 7.8 s TTFT because of first-use JIT compiles: Triton `_gumbel_sample_kernel` and TileLang `mhc_pre_big_fuse_broadcast_with_norm_tilelang` [measured, log warnings]. This adds to E06a's list of shapes that warmup does not cover.

**E07.1: Is NCCL debug logging the cost? NO (refuted without a restart)** [measured]

- The NCCL debug log grew by 108 KiB, about one line, per generated token over 512 tokens.
- The one logged collective per step is `AllGather count 64640`, the vocabulary-sharded logits gather (129,280 ÷ 2).
- Every other collective runs inside CUDA graphs, where NCCL does not log.
- One `fprintf` per 42 ms step costs microseconds, so the expected effect is under 0.1%. This candidate is dropped.

**E07.2: GPU activity during decode** [measured, nvidia-smi at 200 ms intervals, 1,200-token decode]

| Node | Mean utilisation | Mean power |
|---|---|---|
| Leader | 90.7% | 20.7 W |
| Worker | 86.1% | 18.7 W |

- **Interpretation** [inferred]:
  - "Utilisation" counts any kernel being resident, including an NCCL kernel spin-waiting. During the E08 stall, the GPU read 96% at 12 W while doing no useful work.
  - At about 20 W, much of the "busy" time is probably waiting, either in collectives or on the peer, rather than streaming memory. This is consistent with communication and synchronisation latency being a large share of the 42.4 ms.
  - It is not proof. A per-kernel timeline is needed.
- **Configuration found running:**
  - `VLLM_USE_BREAKABLE_CUDAGRAPH=1`, auto-enabled.
  - Graphs captured as PIECEWISE plus FULL at size 1.
  - `--no-async-scheduling`.
  - `NCCL_DEBUG=INFO` and `TORCH_NCCL_ENABLE_TIMING=1`.

**E07.3: Next step, profile one restart instead of guessing** · PREPARED

- **Change:**
  - `DSV4_PROFILE=1` adds `--profiler-config` (torch profiler, no stacks, frontend ignored, skip 10 iterations, record 20).
  - The profiler is inactive until `POST /start_profile`, so serving behaviour is unchanged.
  - Traces go to `/srv/dsv4/diagnostics/<host>/prof/` on each node.
  - The config was validated against the image's `ProfilerConfig`. Backups are `*.bak-20261013-prof`.
- **Plan:**
  1. Re-run the baseline to confirm the profiler config costs nothing.
  2. Profile a 4K decode.
  3. Break the 42.4 ms step into GPU compute, NCCL time, and idle gaps between kernels or steps, on both ranks.
  4. Pick the next change from the largest component.
- **Candidate changes, ranked by what the profile shows:**
  - **Communication** [hypothesis]: `NCCL_PROTO=LL` or `LL128`, or `NCCL_ALGO` for small all-reduces.
  - **Host gaps** [hypothesis]: async scheduling, or FULL graphs without breakable graphs. Velvet measured breakable=0 as a prefill regression, so it would be checked for both decode and prefill.
  - **Kernels** [hypothesis]: MoE backend or kernel choice.

### E08: Slow first request after idle · ROOT CAUSE FOUND. The server crashed during the test; a fix is ready but not verified (E09)

- **First symptom** [measured, 2026-10-13 00:00–00:02 UTC]:
  - After about 3.5 h idle, a 2-token reply took more than 100 s. The first curl timed out at 60 s, and the retry took 46 s.
  - The EngineCore logged `shm_broadcast.py:801 No available shared memory broadcast block found` every 10 s.
  - The next two 100-token requests took 6.0 s and 4.3 s.
- **What the log message means:** It comes from `acquire_read`, so the engine was waiting for the workers' result for that step [inferred from source]. NCCL logs show no warnings.
- **Method:**
  - A 1 Hz sampler ran on each node: memory, PSI, faults, reclaim and compaction, GPU util/clock/power, TP-worker state, and RoCE bytes.
  - A probe sent one 4-token request after 15, 30, 60 and 120 min of idle. The warm baseline was the same request back-to-back.

**Probe results** [measured]:

| Idle | Result | Warm baseline |
|---|---|---|
| 15 min | 3.60 s, HTTP 200 | 0.25 s and 0.42 s |
| ~29.5 min (baseline requests at ~17:29:30 reset the clock) | **HTTP 500 after 300.0 s, engine died** | n/a |
| 60 min and 120 min | not run, because the server was down | n/a |

**What the samplers showed during the 30-minute probe** (17:59:03–18:04:03 local) [measured]:

- **Leader:**
  - GPU util 96% at about 12–13 W, with the SM clock at 2093 MHz. Low power at high util looks like a spin-wait, not compute [inferred].
  - The TP0 main thread and one helper thread were running (R).
  - RoCE receive was 0 MB/s.
- **Worker:**
  - GPU util 0%, and every TP-worker thread was sleeping.
  - The main thread was in `poll_schedule_timeout`, which means it was waiting for its next message.
  - RoCE receive was 0 MB/s.
- **Both nodes:** PSI 0, no reclaim or compaction, and a handful of major faults (11 at most in one sample).
- **Conclusion:** The worker never received the step. The leader sat waiting for its peer [inferred].

**Where the message was stuck** [measured, `ss -tin` and socket-to-process mapping inside both containers]:

- The engine-to-worker broadcast is a ZMQ connection. The EngineCore (pid 127) listens on `10.0.0.239:44029`, and the worker connects from `10.0.0.106:48510`. **Both addresses are WiFi (`wlP9s9`) addresses, not CX7.** NCCL, Gloo and the TCPStore all use the CX7 subnets (192.168.200.x and 192.168.201.x).
- On the leader during the stall, that socket showed `notsent:1390`, `backoff:9`, `pmtu:68`, `mss:36` and `lastack` about 1,977 s earlier. It had retransmitted 93,312 bytes over its life.
- The worker had not received anything on it for about 1,977 s.

**Why the WiFi path failed** [measured, NetworkManager journal]:

- From 16:19 local onward, `wlP9s9` switched DHCP leases between two networks, 10.0.0.x and 192.168.86.x, roughly every 5 minutes. Correction (2026-10-13, INV-1): the roaming dates back to at least Aug 7, and during both stalls only the leader changed subnet. Leader leases: 16:19, 16:24, 16:45, 16:51, 16:56, 17:01, 17:33, 17:38, 17:39, 17:44, 17:50, 17:55, 17:57.
- vLLM bound the connection at boot (12:57), when both nodes were on 10.0.0.x. Whenever either node was on the other network, packets could not get through. TCP then backed off exponentially, with RTO roughly doubling up to 120 s.
- **Mechanism:**
  - 15-min probe: the connection happened to be working, apart from a short retry.
  - 3.5 h stall: about 100 s, until the next retransmit landed while both nodes were on 10.0.0.x.
  - 30-min probe: longer than `VLLM` execute-model's 300 s limit, so the EngineCore raised a fatal `TimeoutError` (`multiproc_executor.py:433`) and the leader container exited [measured: exit 0, EngineCore traceback].

**Root cause:**
- `vllm.utils.network_utils.get_ip()` returns `VLLM_HOST_IP` if it is set. Otherwise it returns the source address of the default route.
- Our launcher did not set `VLLM_HOST_IP`, so the engine-to-worker control plane (`multiproc_executor.py:152`, `shm_broadcast.py:524`) used the WiFi interface, which is the default route.
- WiFi roaming then made that link drop out intermittently.

**Ruled out for this symptom** [measured]: memory pressure or paging, GPU clock drop, NCCL/RoCE problems, CPU starvation.

**Rule:** Every inter-node path must be pinned to CX7. A single unpinned path follows the default route.

**Evidence:** `/srv/dsv4/run/data/E08/`. It holds `idle-leader.log`, `idle-worker.log` and `dsv4-leader-crash.log`.

### INV-1: Why the deployment keeps failing (2026-10-13) · COMPLETE

- **Scope:** Three read-only investigations covered the network and WiFi, every launch attempt from 10-10 to 10-13, and Velvet's history from August to October. The full write-ups are in `/srv/dsv4/run/data/investigation/` (`network.md`, `timeline.md`, `history.md`). Key claims were spot-checked independently, as noted below.

**Finding 1: one recurring root cause behind most serving hangs.**

- vLLM's engine-to-worker control queues use `get_ip()`. That is the default-route address, which is WiFi `wlP9s9`. No launcher, ours or Velvet's, ever set `VLLM_HOST_IP`.
  - [measured, spot-checked] 19 saved leader logs from Aug 15–31 show `mq_connect_ip=10.0.0.239`.
  - [measured, `network.md`] The leader's broadcast queue, the worker's response queue and the cross-node broadcaster are all bound this way.
- **Why the WiFi drops out** [measured, `network.md`]:
  - Two routers broadcast the same SSID, "<home WiFi SSID>": an ISP gateway (10.0.0.x) and a mesh router behind it (192.168.86.x). Their signal levels are nearly equal (-60 vs -61 dBm).
  - wpa_supplicant roams between them within one profile, and each roam is followed by a new DHCP lease on the other subnet. There are no disconnect or beacon-loss events.
  - The journal shows this back to Aug 7 on the leader and Aug 26 on the worker, with 236 switches on Oct 9 alone. A stay on the Google network lasts about 318 s, which is longer than vLLM's 300 s execute-model timeout.
  - The two nodes roam independently. During both E08 stalls, only the leader changed subnet; the worker stayed on 10.0.0.106. This corrects E08's "both nodes".
- **Velvet's earlier <other model> hangs S10 and S12 (Oct 2–3)** [measured, spot-checked]:
  - The leader roamed to 192.168.86.215 at 22:08:45 and 22:40:30 local. The containers exited at 22:13:47 and 22:45:33, +302 s each time (300 s timeout plus teardown), and both before WiFi returned.
  - S12's recorded symptoms match E08 exactly: leader GPU spinning, worker GPU at 0%, workers waiting in `shm_broadcast.dequeue`.
  - The earlier "TP rank collective mismatch / prefix cache" explanation is not supported. **Confidence: high.**
- **Velvet's post-reboot stalls, Aug 21/25/26** [inferred, `history.md`]: Autostart launched while the leader was on 192.168.86.x. The "ping check and settle delay" fix worked because WiFi had returned by then. **Confidence: medium.** Aug 25 also had a real RoCE GID problem.
- **Still open** [`history.md`]: the DSpark first-request hang, the 660K `sample_tokens` timeout, and the Aug 15 and 151K `execute_model` timeouts.
  - Each shows the same signature: rank 0 at 96%, rank 1 idle, a 300 s timeout.
  - But the leader's WiFi was stable at those times, and the worker's journal starts only on Aug 26, so a worker-side roam cannot be checked. The 660K event also had severe memory pressure.
  - The claim that DSpark causes rank divergence rests on one run in each mode and is not proven.
- **Fix:** E09 (`VLLM_HOST_IP` set to the CX-7 IP). It matches vLLM's multi-node guidance ([troubleshooting](https://docs.vllm.ai/en/latest/usage/troubleshooting/)). Raising `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` would only delay the failure.

**Finding 2: failures that are not WiFi.**

- These are memory, driver or kernel problems: driver memory retained after exit (S1, S14); compaction and reclaim stalls (E02, E05); `ibv_reg_mr` on kernel 7.0; the 09-23 D-state hangs and freezes; the Aug 13 OOM kill.
- **96% ownerless GPU:** this is the state left after one rank exits, with the peer spinning in an all-reduce. Reclaim plus a small CUDA job clears it, as seen on 10-12. It is a symptom, not a GPU bug.
- **Our 10-12 launch failures** were all launcher or guard issues (E01, E02, E05) [measured, `timeline.md`]. WiFi did not change during them [measured, `network.md`]. The launcher's ssh always uses CX-7 (192.168.200.11).

**Finding 3: new issues found along the way** [measured, `timeline.md`, spot-checked where noted]:

1. **Orphaned worker** [spot-checked]: since the leader died at 01:04 UTC, `dsv4-worker` has sat at 96% GPU, about 155% CPU and about 106 GB used. Its log grows with "Broken pipe" lines (143 MB). The leader GPU also reads 96% with no process. Both 779454 guards are still running.
2. **Weekly `fstrim`** on Mondays around 00:55–01:23 PDT puts processes into D-state over 10 s. It latched guard alerts on 10-12. In serving mode this would latch a passive alert. It is a false positive to handle in the guard.
3. **Worker driver allocation failures:** `NV_ERR_NO_MEMORY` near the end of the worker's weight load, rising 1 → 3 → 7 across boots. About 1.6 GB of swap-out happened then. Only the worker has swap (16G, swappiness 60).
4. **Not yet explained:**
   - The 3.6 s probe at 00:29 while the network was stable.
   - The leader loads weights about 55 s slower than the worker in every run.
   - The leader ignores SIGTERM for the full 120 s on every abort.
   - The memory-pressure spike during the first 128K request (E06a).

### E09: Pin vLLM's control plane to CX7 with `VLLM_HOST_IP` · SUCCESS (structural); a live WiFi roam has not been observed yet

- **Change:**
  - `node-launch.sh` sets `VLLM_HOST_IP` to the IPv4 address of `$NCCL_SOCKET_IFNAME` (`enP2p1s0f1np1`). That is 192.168.201.10 on the leader and 192.168.201.11 on the worker.
  - The launch fails if the address cannot be resolved.
  - A backup of the old script is at `node-launch.sh.bak-20261012-hostip`.
- **Cleanup before relaunch** (2026-10-13):
  - Ran `launch-dsv4.sh down`, stopped the old guards and cleared the alerts.
  - Ran `gb10-reclaim` on both nodes.
  - Ran a small CUDA job on each node, which cleared the ownerless 96% GPU state to 0%.
- **Run:** `dsv4-t2-20261013T161723Z-1368174`.
  - Weights loaded in 153.3 s, and the KV cache was 1,747,385 tokens.
  - The API came up with no guard alert.
- **Pass criterion 1, no vLLM socket on WiFi: PASS** [measured]:
  - Both containers have `VLLM_HOST_IP` set: .201.10 and .201.11.
  - The boot log shows `mq_connect_ip=192.168.201.10`.
  - The EngineCore listens on and connects via 192.168.201.10.
  - A socket-to-process scan inside both containers found 0 sockets on 10.0.0.x or 192.168.86.x.
- **Pass criterion 2, idle probes: PASS** [measured]:

| Idle | Latency | HTTP |
|---|---|---|
| warm (just after boot) | 0.26 s | 200 |
| 30 min | 0.27 s | 200 |
| 60 min | 0.16 s | 200 |

  - The pre-fix results were 3.6 s at 15 min, and 300 s followed by the engine dying at 30 min (E08).
  - No `shm_broadcast` or timeout lines appeared in the leader log during the window.
- **Pass criterion 3, survives a WiFi roam: NOT YET OBSERVED.**
  - The worker re-leased 10.0.0.106 8 times in the first 30 min, but stayed on the same subnet.
  - Neither node changed subnet during the 60-min window.
  - The original trigger, the leader moving to 192.168.86.x, did not happen during the test.
  - The fix removes WiFi from vLLM's path entirely (criterion 1), so a roam should have no effect [inferred]. It still needs to be confirmed by a live event.
- **Evidence:** `/srv/dsv4/run/data/E09/`.

---

## Decision record

| ID | Date | Decision | Why | Consequence | Status |
|---|---|---|---|---|---|
| D1 | 2026-10-12 | Run from a modified copy (`/srv/dsv4/run`), never edit `/srv/dsv4/live` | Velvet's live setup must stay intact | We maintain two script trees | Accepted |
| D2 | 2026-10-12 | Reclaim and gate MemFree ≥ 100 GiB before launch | E02 | Launch takes about 1 min longer | Accepted |
| D3 | 2026-10-12 | Pin KV at 9 GiB | E04 | Fixed 1.67× of 1M; no headroom for concurrency above 1 at 1M | Accepted |
| D4 | 2026-10-12 | Relax guard rules during boot only | E05 (user approved) | Less protection during boot | Accepted |
| D5 | 2026-10-12 | Keep `compaction_proactiveness=20` | E03 | none | Accepted |
| D6 | 2026-10-12 | Pin `VLLM_HOST_IP` to the CX7 address on each node | E08: WiFi roaming stalled and then killed the engine | The server no longer depends on WiFi | Accepted, checked by E09 |
| D7 | 2026-10-16 | Async scheduling on by default when DSpark is off | E07.6: +7.6% decode at 4K, +17.5% at 1M vs E06; 1M and idle probes passed | Untested with DSpark on, so it stays off there; one 16 h run of evidence so far | Accepted |
| D8 | 2026-10-20 | GPUs stay uncapped (no `-lgc 0,2100`) | Velvet's reply 2026-10-20 (decision 1a), on condition that thermal throttling is watched | Thermal throttling on the leader (E13) must be monitored | Accepted |
| D9 | 2026-10-20 | Bind-mounted vLLM patches (`attention.py`, `sparse_attn_indexer.py`) may be the default | Velvet's reply 2026-10-20 (decision 3a); Velvet also asks that they be proposed to vLLM main, after reading vLLM's CONTRIBUTING.md | `apply-idxsplit-default.sh` may be applied | Accepted |
| D10 | 2026-10-20 | DSpark may go ahead | Velvet's reply 2026-10-20 (decision 2a). Velvet says the rank-divergence deadlock and large-context prefill are still open, and that the WiFi-roaming hangs are probably not the main DSpark problem; Velvet suspects TP=2 and GB10 compatibility. First review open/closed vLLM PRs that tried to fix this, and why they were not merged | No window named; plan for a possible reboot of both nodes | Accepted, not started |

## Open items and housekeeping

*Updated 2026-10-21. The earlier list (run 1368174 running, observer not restarted) was out of date: that run ended long ago and the observer was fixed on 2026-10-19.*
- **Server is running:** run `dsv4-t2-20261021T005449Z-775571` (since 2026-10-20 17:59 local) with 8192 chunks, the split indexer, the GEMV patch, the FlashInfer #4732 fix (E15) and peerwatch.
- **Staged, not applied:** `scratchpad/apply-fi4732-default.sh` (makes E15 the default).
- **Upstream:** replace our split indexer with vLLM #54951 + #61647 (`indexer_tp_shard_min_rows` 8192) and A/B it; contribute GB10/TP=2 threshold data instead of our patch. GEMV patch: needs a same-boot benchmark and an accuracy eval before any upstream proposal.
- **DSpark (D10):** survey done; first one-change experiment not started; needs a window agreed with Velvet.
- **<other model>** (glm-5.3-flash-nvfp4 variant) stability work: queued by Velvet, not started.
- **Known false alerts:** the weekly `fstrim.timer` trips the guard's D-state check; not fixed.
- **Thermal:** the leader runs hotter and slows under load (E13); Velvet asked us to keep watching it (D8). No clock logging during serving yet.
- Velvet's `nvtop` was paused on both nodes on 2026-10-13. Current state not re-checked.

## Artifacts

| Path | What it is |
|---|---|
| `/srv/dsv4/run/` | Launcher and guard in use. `dsv4-t2-guard.py.strict` is the original guard |
| `~/.cache/dsv4-t2/runs/<run-id>/` | Guard state, alerts and post-load reclaim log |
| `/srv/dsv4/diagnostics/<host>/nccl.*.log` | NCCL INIT, NET and COLL logs |
| `/srv/dsv4/run/tools/ctxbench.py`, `run-guarded.sh`, `st.sh` | Benchmark and watchdog |
| `/srv/dsv4/run/tools/idle-sampler.sh`, `idle-probe.sh`; data in `/srv/dsv4/run/data/E08/` | E08 instruments and data |

Tools are in `/srv/dsv4/run/tools/`, and experiment data is in `/srv/dsv4/run/data/<exp>/`.


#### E07.4 — Baseline after the Oct 13 reboot and recabling [measured] (2026-10-15)
- **Setup:** run dsv4-t2-20261015T235436Z-108343, with config C1 plus `DSV4_PROFILE=1` (profiler configured but not started). The NCCL HCAs are now f0 (rocep1s0f0, roceP2p1s0f0). The GPU clock lock is **absent**: the reboot cleared `nvidia-smi -lgc 0,2100`, and nothing re-applied it. Ready in 270 s (page cache warm).
- **Result:** `ctxbench.py 4096 512` ×3 after one warm-up gave 24.76, 24.80 and 24.08 tok/s, median **24.76 tok/s (40.4 ms/token), +5.1% vs E07.0**. Prefill rose from 2079–2205 to 2288–2301 tok/s. Data: `data/E07/baseline-f0-prof.jsonl`.
- **Clocks during decode:** leader 2483 MHz at 91% util and about 37 W; worker 2548 MHz at 89% util and about 36 W. In E07.0 both were 2093 MHz at about 20 W.
- **Analysis:** three variables changed (clock cap, NIC port, profiler config), so the gain cannot be attributed with certainty. The clock is the likely cause [inferred]: a different port on the same NIC should not change latency, and an idle profiler config costs nothing. If so, a 19–22% SM clock rise bought only 5% decode. That means roughly a quarter of the step scales with SM clock, and the rest is bound by memory, communication or synchronisation [inferred].
- **Correction to E07.2:** the "about 20 W at 90% util" reading was taken under the 2100 MHz cap, so it is weaker evidence of waiting than stated.
- **Open:** why was `-lgc 0,2100` set (stability, power, or Velvet's choice)? Keep the clocks uncapped or restore the cap? An A/B test with the cap restored, everything else the same, would isolate the clock effect.


#### E07.5 — Decode step profile, 4K context [measured unless tagged] (2026-10-15)
- **Method:** with run 20261015T235436Z (uncapped clocks, f0 HCAs), `POST /start_profile`, then `ctxbench.py 4096 128`, then `POST /stop_profile`. The torch profiler captured 20 decode iterations (`execute_context_0(0)_generation_1(1)`) on both ranks. Analysis covers the 18 complete inner steps per rank. Scripts are `stepbreak.py`, `excl.py` and `gaps.py` in the scratchpad. Traces are in `/srv/dsv4/diagnostics/<host>/prof/`.
- **Step:** median 41.6 ms on both ranks (CPU annotation to annotation), 2128 GPU kernels per step. GPU busy (union of kernel intervals) is 38.7 ms on the leader and 37.2 ms on the worker. Kernel time summed across streams is 47.2 ms, so about 8.5 ms of the work runs concurrently on side streams.
- **Exclusive time per step** (time shared between concurrent kernels is split evenly):

| Class | Leader ms | % | Worker ms | % |
|---|---|---|---|---|
| FP8 dense GEMMs (DeepGEMM M=1: attention projections, shared expert) | 14.92 | 35.8 | 14.89 | 35.9 |
| MoE routed experts (DeepGEMM grouped FP4) | 8.22 | 19.7 | 8.16 | 19.7 |
| BF16 cuBLAS GEMV (compressors, router gate, indexer) | 4.13 | 9.9 | 4.13 | 9.9 |
| LM head (BF16 GEMV, grid 8080) | 2.81 | 6.7 | 2.80 | 6.7 |
| NCCL (87 AllReduce bf16 RING_LL + 1 AllGather per step) | 3.15 | 7.6 | 1.98 | 4.8 |
| Attention (sparse MLA decode, top-k, indexer) | 1.89 | 4.6 | 1.85 | 4.5 |
| Other (elementwise, quantisation, hyper-connection) | 3.28 | 7.9 | 3.25 | 7.8 |
| GPU idle | 3.06 | 7.4 | 4.18 | 10.1 |

- **Idle placement:** 0.2–0.3 ms from step start to the first kernel; about 2.1–2.5 ms of small bubbles between kernels (only 0.6–1.0 ms of it in gaps over 50 µs); 0.8–1.6 ms from the last kernel to the next step (host-side step overhead with `--no-async-scheduling`).
- **NCCL:** the AllReduce median is 16–18 µs per call (p90 35–37 µs). The leader spends about 1.2 ms more per step in NCCL than the worker, consistent with waiting on the worker at sync points [inferred].
- **Hypothesis E07.2 refuted.** Decode is not mostly waiting on communication: NCCL is 5–8% of the step and the GPU is busy 90–93%. The step is dominated by weight-streaming GEMM/GEMV kernels (about 72%).
- **Roofline estimate [inferred, assumptions stated]:** weight bytes read per token per rank, assuming TP-sharded attention, shared-expert and LM-head weights, EP-split experts (on average 3 of 6 active experts per rank) and replicated BF16 compressor/gate weights. FP8 dense about 2.93 GB, routed experts about 1.73 GB, BF16 GEMVs about 0.71 GB, LM head 0.53 GB: about 6.0 GB in total. At 273 GB/s (spec) that is about 22 ms; at a practical about 230 GB/s, about 26 ms. Current 41.6 ms ≈ 62% of the practical roofline.
  - Implied bandwidth per class: LM head about 188 GB/s, routed experts about 205 GB/s, FP8 dense about 160–200 GB/s, BF16 GEMVs about 75 GB/s (worst; the router gate GEMV is 41 µs for 2 MB with 16 CTAs on a 48-SM GPU).
- **Where the remaining time goes, beyond the about 26 ms floor (about 15 ms):** idle 3–4 ms; NCCL 2–3 ms; "other" small kernels 3.3 ms; attention 1.9 ms; BF16 GEMV inefficiency about 2–3 ms; FP8 dense below roofline about 2–3 ms. No single item is above 10% of the step.
- **Candidate next changes, ranked by expected gain per unit effort:**
  1. Async scheduling (removes host overhead between steps, est. 0.8–1.6 ms, about 2–4%). Config flag only; the research report recommends it.
  2. Clock policy: keep uncapped (+5.1% measured in E07.4, not isolated) or restore `-lgc 0,2100`. Needs the reason for the cap.
  3. NCCL tuning for 87 small AllReduces (≤1 ms ceiling).
  4. Kernel work: BF16 GEMV path (router gate, compressors) and DeepGEMM M=1 efficiency. Code changes, larger effort.


#### E07.6 — Async scheduling A/B (DONE: +7.6%, 2026-10-16)
- **Hypothesis:** with `--no-async-scheduling`, the host's per-step work (scheduling, sampling output handling) runs while the GPU sits idle. E07.5 measured 0.8–1.6 ms from the last kernel to the next step. Async scheduling overlaps it with the GPU. Expected gain 2–4% decode; the change could also fail or be unstable with this multi-node mp executor and breakable graphs.
- **Change:** `DSV4_ASYNC=1` swaps `--no-async-scheduling` for `--async-scheduling` on both nodes (node-launch.sh, plus passthrough in launch-dsv4.sh; backups `*.bak-20261015-async`). The flag parses in this image. Default behaviour is unchanged.
- **Protocol:** same as E07.4 (warm-up, then `ctxbench.py 4096 512` ×3, median), plus a prefill check and a 1M-context sanity request. Compare against E07.4 (24.76 tok/s), with clocks and HCAs unchanged.
- **Result (2026-10-16, run started 00:22 UTC) [measured]:** `async_scheduling: True` confirmed in the engine config; clocks still uncapped (2411 MHz idle) and HCAs still f0.
  - `ctxbench.py 4096 512` ×3 after warm-up: 26.64, 26.48 and 26.67 tok/s. **Median 26.64 tok/s (37.5 ms/token), +7.6% vs E07.4 (24.76)**, +13.1% vs E07.0. Spread ±0.4%.
  - 64K context (65,826 prompt tokens): decode 26.29 tok/s, prefill 1428 tok/s (TTFT 46.1 s). No earlier 64K figure was measured under the same config, so there is nothing to compare against.
  - 4K prefill: 2192–2238 tok/s vs 2288–2301 in E07.4 (−2 to −4%). The change is small; whether it is caused by async scheduling or is noise is not established.
  - Correctness spot check (temperature 0): "17*23 = 391" and the first 8 primes are correct.
- **Analysis:** the gain (2.9 ms/token) exceeds the 0.8–1.6 ms host gap measured after each step in E07.5. Async scheduling therefore also hides other per-step host work, probably the step-start gap and leader/worker sync skew [inferred, not profiled]. A profile with async on would confirm it.
- **Idle stability with async on [measured]:** 4-token probe after 30 min idle → HTTP 200 in 0.25 s (18:01 PDT); after a further 60 min → HTTP 200 in 0.25 s (19:01 PDT). Data: `data/E07/async-idle.log`. Same result as E09 with async off. No WiFi roam was checked in this window.
- **1M check, first attempt:** HTTP 400. `ctxbench.py 1048576` built a 1,054,520-token prompt, over max_model_len 1,048,576. ctxbench extrapolates tokens per word from a 4,000-word sample, which gives about ±1% error at 1M; on 2026-10-12 the same target gave 1,045,933. This was a tool artifact, not caused by async. Re-run at target 1,030,000.
- **1M check, re-run [measured] (19:01–19:19 PDT):** 1,035,911 prompt tokens, under `run-guarded.sh`; the watchdog did not fire.
  - TTFT 1059.6 s (17.7 min), prefill 978 tok/s, decode **24.76 tok/s**, 256 tokens. Compared with E06 (1,045,933 tokens, async off, clock cap on, f1 HCAs): TTFT 1113.3 s, prefill 939 tok/s, decode 21.08 tok/s. That is decode **+17.5%** and prefill +4%. The prompt was 1% shorter, which accounts for part of the prefill difference.
  - Minimum MemAvailable during the run: leader 11 GiB, worker 16 GiB; memory PSI 0 throughout (E06: about 8–9 and 16 GiB).
  - The background job reported exit 1 only because `grep -c WATCHDOG` matched nothing.
- **Decision:** keep async on as the new baseline (D7). The 1M and idle checks passed. **Default changed 2026-10-16 at the user's request:** async is ON by default when DSpark is off and OFF by default when DSpark is on. `DSV4_ASYNC=0/1` overrides either default. Backups `*.bak-20261016-asyncdefault`. The selection logic was tested for all six spec/env combinations.
- *Correction 2026-10-16:* an earlier line here said the 1M and idle checks were still pending. They were done and passed (see above).

#### E07.7 — Decode step profile with async on, 4K context [measured unless tagged] (2026-10-16)
- **Method:** same as E07.5, with the run started 2026-10-16 19:10 PDT (container log 10-17 02:10 UTC) (async on by default, `DSV4_PROFILE=1`, clocks uncapped, f0 HCAs). Warm-up `ctxbench.py 4096 64` (26.3 tok/s), then `/start_profile`, `ctxbench.py 4096 128`, `/stop_profile`. Traces: leader `dp0_pp0_tp0_..._rank0.1792203234116962183.pt.trace.json.gz`, worker `..._rank1.1792203234093644506.pt.trace.json.gz` in `/srv/dsv4/diagnostics/<host>/prof/`.
- **The request measured during profiling ran at 16.54 tok/s** (`data/E07/async-prof.jsonl`). That reflects profiler overhead on a short 128-token request; it is not a regression. The step durations below are measured from inside the trace.
- **Step:** median **38.1 ms** leader, 38.2 ms worker (E07.5: 41.6 ms). 38.1 ms ≈ 26.2 tok/s, consistent with the 26.64 tok/s measured without the profiler in E07.6.
- **Exclusive time per step:**

| Class | Leader ms | % | Worker ms | % | E07.5 leader ms |
|---|---|---|---|---|---|
| FP8 dense GEMMs | 14.55 | 38.2 | 14.34 | 37.5 | 14.92 |
| MoE routed experts | 8.39 | 22.0 | 8.08 | 21.1 | 8.22 |
| BF16 cuBLAS GEMV | 4.17 | 10.9 | 4.14 | 10.8 | 4.13 |
| LM head | 2.83 | 7.4 | 2.79 | 7.3 | 2.81 |
| NCCL | 1.64 | 4.3 | 2.47 | 6.5 | 3.15 |
| Attention | 1.96 | 5.1 | 1.88 | 4.9 | 1.89 |
| Other | 3.39 | 8.9 | 3.31 | 8.6 | 3.28 |
| **GPU idle** | **1.15** | **3.0** | **1.13** | **2.9** | **3.06** (worker 4.18) |

- **Idle placement:** step start to first kernel 334 µs leader, 43 µs worker; small mid-step gaps 0.85–0.97 ms (0.3–0.5 ms in gaps over 50 µs); **tail gap (last kernel to next step) 0 µs on both ranks** (E07.5: 0.8–1.6 ms).
- **NCCL:** 86–87 AllReduce bf16 RING_LL per step, median 15.4 µs leader / 22.8 µs worker. In this run the worker, not the leader, spends more time in NCCL (2.5 vs 1.6 ms), so the waiting side has swapped compared with E07.5 [inferred: whichever rank finishes its compute first waits at the AllReduce].
- **Analysis:** this confirms the E07.6 inference. Async removed the tail gap entirely and cut GPU idle from 3–4 ms to about 1.1 ms per step; compute kernel times are unchanged within ±3%. The GPU is now busy about 97% of the step, so **further host/scheduling work has at most about 1 ms (3%) left to gain.** The remaining gap to the about 26 ms roofline estimate (E07.5) is about 12 ms, and it now lies almost entirely inside kernels: FP8 dense about 14.5 ms (largest), routed MoE 8.2–8.4, BF16 GEMV 4.1 (worst bandwidth efficiency), "other" 3.4, NCCL 1.6–2.5, attention 1.9. 38.1 ms ≈ 68% of the practical roofline [inferred, same assumptions as E07.5].
- **Next candidates, updated:** (1) clock policy (pending Velvet); (2) BF16 GEMV path, est. ≤2–3 ms if brought to about 200 GB/s; (3) DeepGEMM M=1 FP8 dense efficiency, est. ≤2–3 ms; (4) fusing "other" small kernels; (5) NCCL small-message tuning, ≤1 ms. Items 2–4 are kernel or code changes [hypothesis for all gain estimates].

### 2026-10-14 — Blocker: CX7 links have no IPv4 after reboot [measured]
- Both nodes did a clean shutdown at about 22:26–22:27 on Oct 13. The worker came back at 22:29 and the leader at 23:06. At 22:26:53 the f1 ports went `Link down`.
- After the reboot, both nodes have carrier on the **f0** ports (enp1s0f0np0, enP2p1s0f0np0). The f1 ports show NO-CARRIER. The cables were therefore moved from f1 to f0 on both nodes.
- The static IPs 192.168.200.x and 201.x are configured in netplan for the f1 ports only, so the f0 ports have only link-local IPv6. Pings to the worker's 192.168.200.11 and 201.11 fail. The worker is reachable over tailscale (<tailscale-ip>).
- `cx7-nccl-env.sh` discovers the up ports, so NCCL would pick f0. `node-launch.sh` would stop with "no IPv4 on <ifname>". No launch is possible until the f0 ports have IPs or the cables are back on f1.
- E07.3 (profiling restart) is blocked on this. The sticky `launch-dsv4 down` ALERT is still set on both nodes.

### 2026-10-15 — INV-2: why the CX7 link lost its IPs [measured, from journals on both nodes]
| Time (PDT) | Node | Event |
|---|---|---|
| Oct 13 18:42 | leader | Velvet session opened |
| 18:56:30–33 | worker | system powered off |
| 18:56:34 | leader | both f1 links `Link down` |
| 18:56:41 | leader | `Power key pressed short` → power off |
| 19:11 / 19:16 | leader / worker | boot; f1 links up at 19:16 (cables on f1) |
| 22:21–22:26 | both | new Velvet sessions |
| 22:26:49 | worker | `Power key pressed short` → power off |
| 22:26:53 | leader | f1 links down |
| 22:27:01 | leader | `Power key pressed short` → power off |
| 22:29 | worker | boot; no CX7 link |
| 23:05:57 | worker | **f0** links up (cables now on port 0) |
| 23:06 | leader | boot with f0 up, f1 NO-CARRIER |
| Oct 15 00:22:52 | worker | `Power key pressed short` → power off; boot 00:23 |

- **Cause:** someone physically present pressed the power buttons and re-cabled the nodes. They were not crashes; every shutdown is a clean `Power key pressed` poweroff. Between 22:29 and 23:06 the QSFP cables went into port 0 on both nodes. Velvet had sessions open each time. Who acted is [inferred], not proven.
- **Why the IPs are gone:** the static IPs are defined only in the netplan profiles for the f1 ports. The f0 ports are held by NetworkManager "Wired connection" DHCP profiles that stay stuck in `activating`, because there is no DHCP server on a point-to-point link.
- **Links are healthy:** IPv6 link-local ping works on both planes (enp1s0f0 ↔ enp1s0f0 at 0.7–1.4 ms, enP2p1s0f0 ↔ enP2p1s0f0 at 1.3 ms). The pairing is the same as before; only the addresses are missing.
- Velvet's own `cx7-nccl-env.sh` notes that the cable has moved between f0 and f1 before. This setup has no persistent IPv4 config for f0.

### 2026-10-15 — INV-2 follow-up: first IP fix applied to the wrong node [measured]
- The worker's nmcli commands were also run on the **leader**. Leader result: Wired connection 1 (enP2p1s0f0np0) = 192.168.201.11 (should be .10), and Wired connection 3 (bound to **enP7s7**, the 10GbE port, no carrier) = 192.168.200.11. The worker still has no CX7 IPv4.
- Effect: the leader answers for both worker IPs itself. A ping to 200.11 or 201.11 returned in 0.04 ms, and ssh to 200.11 returned the leader's own host key ("REMOTE HOST IDENTIFICATION HAS CHANGED"). This must be fixed before any launch, or NCCL and the control plane would connect to the leader itself.
- **Resolved 2026-10-15 16:45 [measured].** Static IPv4 is set via NM profiles on the f0 ports: leader "Wired connection 2" (enp1s0f0np0, 200.10) and "Wired connection 1" (enP2p1s0f0np0, 201.10); worker "Wired connection 3" (enp1s0f0np0, 200.11) and "Wired connection 1" (enP2p1s0f0np0, 201.11). The leader's enP7s7 profile is back to auto and down.
  - Ping round trip is 0.6–0.8 ms on both planes. Host key at 200.11 = worker key (TtglmiVe…), and `ssh gx10` works again.
  - ibdev2netdev shows rocep1s0f0 and roceP2p1s0f0 Up on both nodes. cx7-nccl-env.sh discovers NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0, SOCKET_IFNAME=enP2p1s0f0np0 and GID index 5. So VLLM_HOST_IP is unchanged at 192.168.201.x.
  - These profiles persist across reboots. If the cables go back to f1, the old netplan f1 profiles apply again, and the f0 profiles sit idle without carrier.
  - The relaunch has a new variable: the HCAs are now the f0 ports (until Oct 13 they were f1). The E07.3 baseline re-run will show whether decode speed changed.

### 2026-10-15 — Relaunch friction after `launch-dsv4.sh down` [measured]
- After `down`, the next `start-dsv4-default.sh` failed with "another attended T2 admission is active". The old run's guard (`dsv4-t2-guard.py run`) and `allocator-observer.sh`, plus its `journalctl -k -f` child, kept running on both nodes. They inherited the `admission.lock` file descriptor, so they held the flock. Killing them by PID freed the lock.
- Memory again held about 90 GiB per node after `down` (MemFree 30–33 GiB). `gb10-reclaim` plus a tiny CUDA job restored it to 122–124 GiB.
- Open item: `down` should stop the run's guard and observer processes. Today a manual cleanup is needed between runs.

### 2026-10-16 — Run 20261016T0022Z ended: worker rebooted by Velvet [measured]
- 10:35:44 PDT: worker journal shows `sudo[170592]: <collaborator> : ... COMMAND=/usr/sbin/reboot`. The worker's vLLM logged "Parent process exited" at 17:35:45 UTC and its container exited 137 (not OOM). The worker was back up at 10:36.
- The leader did not detect the loss. Its API stayed up and requests hung: the E07.7 profile request at 10:44 PDT got no tokens, with leader GPU 0% at 13 W. The client was killed at 10:52. The leader needs `launch-dsv4.sh down`.
- After the reboot, the worker's CX7 IPv4 came back automatically (NM profiles from 2026-10-15 persist). Leader↔worker ping is 0.3 ms. The clock cap is absent on the worker as well.
- **E07.7 (profile with async on):** not captured; needs a fresh run.
  - *Update 2026-10-16:* captured on the next run; see E07.7.
- The run was stable for 16 h, including the 1M request and both idle probes, until the external reboot.

### 2026-10-16 — Why async scheduling was off: provenance [measured from Velvet's files, read-only]
- `/srv/dsv4/live/launch-dsv4.sh:80-81`: "Async scheduling is intentionally disabled while isolating the EngineCore/shared-memory deadlock." It was an isolation step during debugging, not a finding that async is unsafe.
- Velvet's upstream bug report (`live/diagnostics/upstream-bug-report-dspark-rank-divergence.md`) describes the deadlock: first-request TP rank divergence and hang with the rank-0 GPU wedged at 96%. It was seen with **DSpark on** and vLLM 0.25.2. Velvet named DSpark as the strongest differentiator. Our E08 found a separate cause of shm-broadcast stalls (WiFi control plane), fixed in E09.
- `live/dsv4_validate.py:110` requires `--no-async-scheduling` for Velvet's approved live DSpark config. That validator applies to `live/`, not to our `run/` stack.
- Implication: with DSpark off (our config), async passed 4K, 64K and 1M runs plus the 30/60-min idle probes during one 16 h run (E07.6). With DSpark on, async is untested and touches the exact path Velvet was debugging, so it should not be combined with DSpark without a separate test.

### 2026-10-17 — Status check after about 14 h idle [measured]
- At 09:32 PDT both containers had been up 14 h (the run from E07.7, async on, `DSV4_PROFILE=1`). Health 200, no ALERT on either node, worker up 22 h 56 m (no new reboot), leader GPU 0% at 2411 MHz, leader MemAvailable 22 GiB.
- The first request after the idle period (8 tokens, temperature 0) returned the correct "391" in **7.4 s**. The next two took 0.17 s and 0.18 s. The earlier idle probes (30 and 60 min, E07.6) were 0.25 s, so a one-off delay of about 7 s on the first request after a long idle is new. The cause is not established; the E08 slow-first-request pattern after a long idle is a candidate [hypothesis].
- *Follow-up, same day [measured]:* **the cause is a one-time kernel JIT compile, not the idle period.** The E08 hypothesis above is refuted. The leader and worker logs show `jit_monitor` warnings at 16:32:30–36 UTC, exactly during the 7.4 s request: TileLang compiled `mhc_pre_big_fuse_with_norm_tilelang` (about 4 s) and Triton compiled `_count_expert_num_tokens`.
  - Every earlier request in this run had a 3.8K-token or longer prompt. This was the first very short prompt, and these kernels are specialised by shape. Startup warm-up only covered one in-inference compile (`_gumbel_sample_kernel` at 02:13).
  - Reproduced: the prompt "Hi" took 4.2 s and triggered a new compile (`mhc_pre_big_fuse_broadcast_with_norm_tilelang`). Repeats and other short or medium prompts took 0.35–0.44 s. One 26-word prompt took 1.36 s once with no JIT warning logged, then 0.41 s on repeat; that cause is not identified [an unmonitored compile or plan is a hypothesis].
  - The impact is a one-time 1–7 s on the first request of a new shape class after each boot. Decode speed and stability are not affected.
  - Possible fix (not applied): after the API reports ready, the launcher sends a few short warm-up prompts of different lengths, and optionally persists the TileLang/Triton caches across restarts.

#### E07.8 — BF16 GEMV investigation [measured unless tagged] (2026-10-17)
- **Kernel-to-weight map** (from the E07.7 leader trace, the safetensors shapes and `vllm/models/deepseek_v4/attention.py:530-557`). All are cuBLAS `gemvx`, BF16 weights replicated on both ranks (`disable_tp=True`, `ReplicatedLinear`):

| Weight | Shape | MB | Calls/step | Median µs | Effective GB/s | Overlapped with other kernels | Stream |
|---|---|---|---|---|---|---|---|
| Compressor `fused_wkv_wgate`, ratio-4 layers (grid 512) | 2048×4096 | 16.8 | 21 | 112.7 | 149 | 38% | aux 0 |
| Compressor `fused_wkv_wgate`, ratio-128 layers (grid 256) | 1024×4096 | 8.4 | 20 | 80.1 | 105 | 66% | aux 0 |
| Indexer compressor `fused_wkv_wgate` (grid 128) | 512×4096 | 4.2 | 21 | 60.1 | 70 | 100% | aux 2 |
| Indexer `weights_proj` (grid 16) | 64×4096 | 0.5 | 21 | 43.5 | 12 | 100% | aux 1 |
| MoE router gate (grid 64) | 256×4096 | 2.1 | 43 | 10.8 | 195 | 53% | mostly default |

  - The three compressor/indexer GEMMs already run on aux streams in parallel with `fused_wqa_wkv` on the default stream (`execute_in_parallel`). The low effective bandwidth of the two fully overlapped kernels is contention, not their own cost.
  - BF16 weight bytes per step per rank are about 0.68 GB.
- **Correction to E07.5:** E07.5 said "the router gate GEMV is 41 µs for 2 MB with 16 CTAs". That was wrong. The 16-CTA kernel is the indexer `weights_proj` (0.5 MB, fully hidden on an aux stream). The router gate is the 64-CTA kernel at 10.8 µs and 195 GB/s, which is efficient.
- **GB10 bandwidth ceiling, isolated, server idle, in-container torch:** 1 GiB read-reduce **257 GB/s**; 1 GiB copy 233 GB/s (read + write). E07.5 assumed 230 GB/s as the practical ceiling, so the roofline floor is lower: about 6.0 GB per token at 257 GB/s ≈ 23 ms. 38.1 ms ≈ 61% of that [inferred].
- **Isolated cuBLAS BF16 GEMV (M=1, K=4096), weights rotated over 40 copies to defeat L2:** 2048 rows 102–105 µs (160–165 GB/s); 1024 rows 53–58 µs (145–157); 512 rows 18–19 µs (218–228); 256 rows 10 µs (205). Every call form tried (`mm` with fp32 out, which is current; `linear` + float; `mv`; transposed) is within ±5%. **cuBLAS is inefficient at 1024 and 2048 rows.**
- **Splitting into 512-row chunks** (`torch.mm` per chunk, fp32 out, under CUDA graph): 2048 rows 100.7 → **76.4 µs** (220 GB/s); 1024 rows 53.6 → **38.9 µs** (216 GB/s). 256-row chunks are worse than 512.
- **Expected gain if applied to the two compressor GEMMs [hypothesis]:** kernel time saved is 21×24 + 20×15 ≈ 0.8 ms per step. Because these run overlapped with the FP8 `fused_wqa_wkv` and share bandwidth, the wall-time gain is ≤0.8 ms (≤2%, about 26.6 → ≤27.2 tok/s at 4K). The E07.5 estimate of "2–3 ms from the BF16 GEMV path" was too high.
- **Where decode time is now (E07.7 + E07.8):** weight-streaming kernels (FP8 dense, MoE, BF16 GEMV, LM head) total about 29.7 ms for about 5.9 GB ≈ 198 GB/s, which is 77% of the 257 GB/s ceiling. Non-weight work is about 8.4 ms: other 3.4, attention 1.9, NCCL 1.6–2.5, idle 1.1.
- **Patch prepared (2026-10-17), not yet applied:** `/srv/dsv4/run/patches/dsv4-attention.py` is the image's `vllm/models/deepseek_v4/attention.py` (original saved as `dsv4-attention.orig.py`, md5 af742cb3…) with a helper `_dsv4_mm_fp32` that splits the two compressor `fused_wkv_wgate` GEMMs into 512-row chunks when M ≤ 8; otherwise it is unchanged.
  - Verified in the container [measured]: identical shapes and dtype. Decode-shape outputs differ by ≤1.5e-7 relative to the max value (fp32 summation order); M=2 with 2048 rows by 4.4e-6; prefill (M=4096) is bit-exact. Under CUDA graph, 107.2 → 73.6 µs (2048 rows) and 57.2 → 37.6 µs (1024 rows).
  - Wiring into the launchers (bind mount with `DSV4_PATCH=0` to disable, copy to the worker in `launch-dsv4.sh up`) was blocked by the auto-mode permission check. It is staged as `apply-e078-patch.sh` in the session scratchpad for the user to review and run.
- **Note on the first-request JIT delay:** `node-launch.sh` already persists the TileLang and Triton caches (`$RUNTIME_CACHE_ROOT/{tilelang,triton}`). The kernels compiled on 2026-10-17 should therefore load from cache after a restart [hypothesis, not yet verified], so the warm-up-prompt fix may be unnecessary.

### 2026-10-18 — First boot with the E07.8 patch aborted by a stale worker guard [measured]
- The user applied `apply-e078-patch.sh` (backups `*.bak-20261017-patch`), ran `down`, and launched run dsv4-t2-20261018T182606Z-356448 (async on, profiler off). The patched `attention.py` was loaded: log line numbers shifted from `attention.py:798` to `:810`, as the patch predicts.
- The engine booted (API up at 18:30:49 UTC) and received SIGTERM at 18:30:56. Abort reason: "startup guard/readiness failure".
- **Root cause:** the worker's guard from the *previous* run (dsv4-t2-20261017T020853Z-243288, pid 16232, in serving mode) was still running. During the new boot's model load, it wrote the worker's top-level ALERT `residual_growth>8GiB/10s+psi_stall` at 11:30:42 PDT, and the start script then aborted the new run.
- **My error:** before the launch I checked the worker with `pgrep -af "dsv4-t2-guard|allocator-observer"`. On the worker the guard runs as `~/.cache/dsv4-t2/guard.py`, which that pattern does not match, so I reported the worker as clean when it was not. Corrected check: `pgrep -af "guard.py|allocator-observer|journalctl -k -f"` on both nodes.
- **The patch is not implicated.** No exception occurred, and the engine was killed from outside.
- Clean-up 2026-10-18: killed pid 16232 on the worker. No guard, observer or container is left on either node; reclaim done (MemFree leader 117 GiB, worker 119 GiB); admission lock free. This is the same relaunch-friction issue as 2026-10-15: `down` does not stop the guards.

### 2026-10-18 — Second relaunch aborted: worker WiFi down, so clock skew [measured]
- Run dsv4-t2-20261018T185430Z-365790 aborted at 11:54:55 PDT, about 25 s after confirmation and before any container started (reason: "startup guard/readiness failure").
- **Direct cause:** the worker's `allocator-observer.sh` refused to start, with "deadline must be in the future and no more than 3300 seconds away". `start-dsv4-default.sh` computes the deadline as leader `date +%s` + 3300 exactly, and the worker clock was **1.26 s behind** the leader, so the deadline was over 3300 s away on the worker.
- **Why the clock drifted:** the worker has had no WiFi since **2026-10-17 22:31:03 PDT**. A re-association to "<home WiFi SSID>" timed out in the 4-way handshake. NetworkManager treated this as a key problem ("asking for new key"), found no secrets agent, and marked the activation failed (`no-secrets`). After such a failure NM does not auto-retry. The PSK is stored system-wide (`psk-flags=0`), so the key itself is fine.
- Consequences: the worker has no default route and no NTP (`System clock synchronized: no`), and its Tailscale has been offline since about then. The serving path is unaffected (CX7 only, with `VLLM_HOST_IP` pinned per E09).
- **Fix (needs the user; worker sudo needs a password):** `nmcli con up "<home WiFi SSID>"` on the worker, then wait for NTP to sync before relaunching.
- **Launcher weakness [inferred]:** the observer start fails with any worker clock lag above about 0 s, because the deadline is set to exactly the maximum allowed. A margin (for example +3240 s) would make it tolerant of small skew. This is a change to the start script and has not been made.

#### E07.8 result — chunked compressor GEMV patch (2026-10-18) [measured] · SUCCESS, small
- Run dsv4-t2-20261018T192109Z-368186 (async on, profiler off, patch on). This followed the worker WiFi fix (`nmcli con up "<home WiFi SSID>"` by the user, NTP synced, skew now ≤0.3 s) and clearing the alerts. Patch confirmed mounted on both containers (`grep -c _dsv4_mm_fp32` = 3). Clocks uncapped (2489 MHz under load), f0 HCAs.
- `ctxbench.py 4096 512` ×3 after warm-up: 26.93, 26.93 and 26.85 tok/s. **Median 26.93 tok/s (37.13 ms/token) vs 26.64 (37.54 ms) in E07.6: +1.1%, −0.41 ms/token.** The two runs' ranges do not overlap (E07.6: 26.48–26.67; now 26.85–26.93). This compares two separate boots, not an A/B within one boot. The gain is inside the predicted ≤0.8 ms.
- 4K prefill 2227–2234 tok/s (E07.6: 2192–2238), so no change.
- Correctness spot checks (temperature 0): "391" for 17×23; the first 8 primes are correct; a coherent two-sentence Rayleigh-scattering answer.
- **First request after restart:** 0.29 s for the short prompt, then "Hi" 0.37 s. TileLang and Triton still log the in-inference "JIT compilation" for the two kernels from 2026-10-17, but they load from the persisted cache (`$RUNTIME_CACHE_ROOT`), so there is no multi-second delay. The 2026-10-17 hypothesis is confirmed; the warm-up-prompt fix is not needed.
- **Decision:** keep the patch on by default (`DSV4_PATCH=0` disables it). Not yet checked at 1M under the patch. Decode-shape outputs differ from unpatched only by fp32 summation order (≤1.5e-7 relative), and prefill is bit-exact.

### 2026-10-18 — Launcher hardening prepared (not yet applied) [measured where stated]
- **Problem:** relaunches after `down` failed three times: 2026-10-15 (admission lock held), 2026-10-18 18:30 (stale worker guard) and 2026-10-18 18:54 (worker clock 1.26 s behind, observer deadline). `down` (`dsv4-abort.sh`) stops the containers but not the run's guards or allocator observers. The start script sets the observer deadline at exactly the observer's 3300 s maximum, so any worker clock lag aborts the launch.
- **Change staged as `apply-launcher-hardening.sh` in the session scratchpad** (backups `*.bak-20261018-hardening`):
  1. `launch-dsv4.sh down`: after `dsv4-abort.sh`, TERM the run's guard on both nodes (`pkill -f "guard[.]py run --run-id <run> "`), the leader observer (`allocator-observer[.]sh --data <state>/runs/<run>/observer/`) and the worker observer (pid file, verified by `/proc/<pid>/cmdline`). Then print how many are left on each node. The exit code is still abort's. Matching is by exact run ID or verified pid only; the `[.]` stops the pattern matching the remote shell that carries it.
  2. `start-dsv4-default.sh`: observer deadline +3240 s instead of +3300, tolerating up to 60 s of worker clock lag.
- **Verified before applying [measured]:** the script was applied to copies in the scratchpad, where it ran cleanly and passed `bash -n`. On the live run dsv4-t2-20261018T192109Z-368186, `pgrep` with the exact patterns matched only that run's guard and observer on each node (leader guard 368212 and observer 368230; worker guard 124227 and observer 124722, pid file verified). The observer's TERM handler stops its `journalctl -k -f` child.
- It is not applied yet, because a direct launcher edit was previously blocked by the permission check; the user applies it. It takes effect at the next `down` and launch, with no relaunch needed.
- *Update 2026-10-18:* the user applied `apply-launcher-hardening.sh`. Verified: both backups exist, both changes are present, and `bash -n` passes. It takes effect at the next `down` and launch; the first `down` should print `dsv4-down: guards/observers left …: leader=0 worker=0`.

### E10: Prefill chunk size (`--max-num-batched-tokens`) 4096 → 8192 · PLANNED (2026-10-18)
- **Question:** does a larger prefill chunk cut 1M TTFT (G4)?
- **Reasoning [hypothesis]:** prefill throughput falls with depth: 2,230 tok/s at 4K, 1,428 at 64K, 978 at 1M (E07.6). With 4096-token chunks, a 1M prompt takes about 253 engine steps. Each step pays fixed costs: per-step scheduling and metadata, the TP all-reduces, weight streaming (about 6 GB per rank per step), and attention/indexer passes over the KV cache so far. Doubling the chunk halves the number of steps, so the fixed per-step costs and per-step weight reads are paid half as often. Attention FLOPs over the prefix do not change.
  - Expected gain is uncertain. If the 4096-token GEMMs are already compute-bound and attention dominates at depth, the gain will be small.
- **Risk:** activation and workspace memory grows with chunk size. The 1M run (E07.6) reached a minimum MemAvailable of 11 GiB on the leader, and the guard alerts below 6 GiB. Several buffers are sized by `max_num_batched_tokens` (topk indices, compressor scratch).
- **Change staged:** `apply-maxbatch-env.sh` (scratchpad; backup `start-dsv4-default.sh.bak-20261018-maxbatch`) makes the chunk size settable with `DSV4_MAX_BATCH` (allowed: 4096, 8192, 12288, 16384; default 4096, so a launch without it is unchanged). Validation runs before the confirmation prompt, so a typo cannot start guards or set an ALERT. Tested on a copy: applies cleanly, `bash -n` passes, unset → 4096, 8192 accepted, 5000 rejected.
- **Protocol:**
  1. Launch with `DSV4_MAX_BATCH=8192`.
  2. Measure 4K and 64K (`ctxbench.py`), plus 4K decode ×3 to check decode is unchanged (CUDA graphs are sized by `max-cudagraph-capture-size 1`, not the chunk size).
  3. Record MemAvailable during a 64K prefill.
  4. Only if headroom looks safe, run 1M under `run-guarded.sh` and compare with E07.6 (TTFT 1059.6 s, prefill 978 tok/s).
  5. Revert to 4096 if 1M MemAvailable goes below about 8 GiB or no gain is seen.
- *Update 2026-10-18 19:30 PDT:* the user applied `apply-maxbatch-env.sh` (diff as staged). **The first `down` with the hardened launcher [measured]:** printed `dsv4-abort: leader=stopped worker=stopped` and `dsv4-down: guards/observers left for dsv4-t2-20261018T192109Z-368186: leader=0 worker=0`. An independent check found no guard, observer, `journalctl -k -f` or container on either node, and the admission lock free. **No manual process clean-up was needed for the first time.** Reclaim brought MemFree to 117 GiB on the leader and 119 GiB on the worker; worker clock synced.
- **E10 attempt 1 (2026-10-18 20:15–20:19 PDT, run dsv4-t2-20261019T031459Z-423288) [measured] · FAILED at engine init (config):** `max_num_batched_tokens: 8192` was confirmed in the engine args.
  - vLLM raised `ValueError: To serve at least one request with the model's max seq len (1048576), 10.06 GiB KV cache is needed, which is larger than the available KV cache memory (9.0 GiB) … estimated maximum model length is 757504`.
  - With 4096, the same 9 GiB pin held 1,747,385 KV tokens (1.67× of 1M, E04). Doubling the chunk size therefore roughly doubled the KV memory needed for a 1M request. Part of the DSV4 KV/state layout scales with `max_num_batched_tokens` [inferred; the exact tensors were not identified].
  - The abort cleaned up properly: no guard, observer or container left on either node, and the admission lock free.
  - **Next:** relaunch with `DSV4_KV_CACHE_BYTES=11274289152` (10.5 GiB, about 0.44 GiB above the reported need). The pinned KV allocation grows by 1.5 GiB per node, so the 1M MemAvailable floor (11 GiB leader in E07.6) is expected to drop by at least that much [inferred]. The memory check during 64K comes first.
- **E10 attempt 2 (2026-10-18 about 20:22–20:26 PDT, run dsv4-t2-20261019T032206Z-430837) [measured] · FAILED, same error:** the engine args showed `'kv_cache_memory_bytes': 9663676416` (9 GiB), not the intended 10.5 GiB, so the same KV check failed.
  - The launcher passes `DSV4_KV_CACHE_BYTES` through to both nodes (node-launch.sh:45; launch-dsv4.sh worker ssh string), so the variable most likely was not in the launch command [inferred; the exact command typed was not visible].
  - Clean-up was automatic again: nothing left on either node, lock free. Reclaim done (MemFree 117 / 119 GiB).
- **E10 attempt 3 (run dsv4-t2-20261019T033602Z-445582, booted 20:40 PDT) [measured] · booted:** the variables were set with `export` on separate lines. The launcher's `/proc/<pid>/environ` showed `DSV4_MAX_BATCH=8192` and `DSV4_KV_CACHE_BYTES=11274289152`; the engine args showed the same.
  - Attempt 3 found that attempt 2's launcher environment also lacked `DSV4_KV_CACHE_BYTES`, which confirms the cause was the command line, not the scripts.
  - `GPU KV cache size: 1,094,398 tokens, max concurrency for 1,048,576: 1.04x`. Idle MemAvailable after boot: leader 20.1 GiB, worker 24.6 GiB.
- **E10 results at 4K and 64K (8192 chunks) [measured]:**

| | E07.6 / E07.8 (4096 chunks) | E10 (8192 chunks) | Change |
|---|---|---|---|
| 4K decode ×3 | 26.85–26.93, median 26.93 (E07.8) | 26.46, 26.80, 26.75; median 26.75 | −0.7%; within about 1% run-to-run spread |
| 4K prefill (single chunk) | 2192–2238 | 2208–2221 | none (expected: 3.8K fits one chunk either way) |
| **64K prefill** (65,822 tokens) | **1,428 tok/s, TTFT 46.1 s** | **2,210 tok/s, TTFT 29.8 s** | **+55%, −16.3 s** |
| 64K decode | 26.29 | 26.34 | none |
| Min MemAvailable during the tests (1 s sampling) | — | leader 17.2 GiB, worker 21.7 GiB | — |

  - **Analysis [inferred]:** the gain is far above the per-step-weight-read share a simple model predicts. With 4096-token chunks, prefill throughput fell from about 2,200 tok/s (one chunk) to 1,428 at 64K (16 chunks). With 8192-token chunks, 64K runs at the same 2,210 tok/s as a single chunk. So per-chunk overhead, not attention FLOPs, dominated multi-chunk prefill at 64K. Its source is not identified; candidates are per-chunk indexer/compressor passes over the prefix and eager-mode (breakable-graph) overhead [hypothesis]. A larger chunk (16384) may gain more, at a further KV-memory cost.
  - Data: `/srv/dsv4/run/data/E10/` (`b8192-4k.jsonl`, `b8192-64k.jsonl`, `mem-8192.log`). The 1M run under `run-guarded.sh` is in progress.
- **E10 result at 1M (8192 chunks, 2026-10-18 20:43–21:00 PDT, `run-guarded.sh 1030000`) [measured]:** 1,035,910 prompt tokens.
  - **TTFT 1010.1 s (16.8 min), prefill 1,026 tok/s, decode 25.07 tok/s**, 256 tokens. Compared with E07.6 (4096 chunks, same prompt size 1,035,911): TTFT 1059.6 s and prefill 978 tok/s. That is **prefill +4.9% (−49.5 s)**; decode +1.3% (24.76 → 25.07, which includes the E07.8 GEMV patch).
  - The watchdog did not fire. Sampled every 3 s, **min MemAvailable was leader 15 GiB and worker 21 GiB, with memory PSI 0 on both throughout.** E07.6 at 4096 had leader 11 GiB, so the larger KV pin did not reduce the floor. Why the floor is higher is not established.
- **Analysis [inferred]:** the chunk-size gain is large at mid-range context and small at 1M.
  - Per-chunk time at 64K: 4096 chunks average 2.9 s per chunk (46.1 s / 16); 8192 chunks average 3.7 s per chunk (29.8 s / 8). Doubling the chunk cost only about 28% more per chunk, so a large share of each chunk's time does not scale with the chunk's own token count. The pattern fits work proportional to the prefix length, paid once per chunk (for example, per-chunk passes over the compressed or indexer cache) [hypothesis]. With n tokens and chunk c, that term grows as n²/c, so doubling c halves it.
  - At 1M only about 5% was saved. The chunk-independent work, sparse attention and indexer scoring per token over the whole prefix, dominates there.
  - Implication: 16384-token chunks would likely give a further but smaller gain at 1M and a larger one at 64K–256K, at more KV memory (needs a measured requirement first).
- **Verdict: SUCCESS.** 8192 chunks give +55% prefill at 64K and +5% at 1M, with no decode loss and a safe memory floor. **Recommended as the new default** (`DSV4_MAX_BATCH=8192` with `DSV4_KV_CACHE_BYTES=11274289152`). That needs a launcher default change; not made yet.

### 2026-10-19 — E10 adoption: 8192 chunks as the launcher default (applied)
- Script `scratchpad/apply-default-8192.sh` (backup `start-dsv4-default.sh.bak-20261019-default8192`) changes `start-dsv4-default.sh`: `DSV4_MAX_BATCH` defaults to 8192; when `DSV4_KV_CACHE_BYTES` is unset it is set from the chunk size (4096 → 9663676416, 8192 → 11274289152) and exported to `launch-dsv4.sh`/`node-launch.sh`; 12288/16384 refuse to start without an explicit KV size (none measured). The chosen values are printed at launch.
- [measured] Tested on a copy of the script: unset → 8192 / 11274289152; 4096 → 4096 / 9663676416; 16384 without KV → refused; invalid value → refused; 16384 with explicit KV → accepted.
- [measured] Applied by the user 2026-10-19 10:56 PDT (`syntax OK`, diff as intended). Takes effect at the next `START DSV4 T2`; the running server already uses these values.

### 2026-10-19 — Overnight ALERTs on run dsv4-t2-20261019T033602Z-445582: weekly fstrim (false alarm)
- [measured] Leader ALERT `D-state>10s` at 00:58:50 PDT; `fstrim.service` started 00:58:40 and finished 01:00:26 (1.3 TiB trimmed on /).
- [measured] Worker ALERT `D-state>10s` at 00:31:43 PDT; `fstrim.service` started 00:31:33 and finished 00:32:16.
- [measured] Server unaffected: both containers up 14 h, `/health` on :8888 returns 200 at 11:0x PDT.
- [inferred] Same known false-alert class (the guard counts fstrim's D-state). Open fix: exclude fstrim from the D-state check or move the fstrim timer. Alerts still need the human clear.

## E11 — Where long-context prefill time goes (2026-10-19)
**Setup.** Run dsv4-t2-20261019T181018Z-505899: 8192 chunks, KV 11274289152, async on, GEMV patch on, `DSV4_PROFILE=1` (torch profiler, delay 10 / max 20 iterations, leader rank 0 only). `POST /start_profile`, then `tools/run-guarded.sh 262144`. Data: `data/E11/` (`p256k.result`, `p256k.mon`, `leader-trace.json.gz`, `profiler_out_0.txt`); analysis `scratchpad/e11.py`.

**Request.** [measured] 263,520 prompt tokens, TTFT 162.8 s (1,619 tok/s, with profiler capturing 20 of the steps), decode 26.0 tok/s. Lowest MemAvailable leader 14 GiB / worker 19 GiB, PSI ≤ 1, watchdog did not fire, no ALERT.

**Per-chunk breakdown.** [measured] 20 steps captured (18:15:47–18:17:17 UTC); step 0 partial, steps 1–18 are full 8192-token chunks. GPU kernel time ≈ step wall time (GPU never idle in prefill). [inferred] From timing, steps 1–18 are about chunks 11–28 (prefix about 90K–230K tokens).

| kernel class (ms per chunk) | step 1 | step 18 | change per chunk |
|---|---|---|---|
| indexer logits (`deep_gemm::sm120_fp8_mqa_logits`) | 361 | 1143 | +46 |
| indexer top-k (`topKPerRowPrefill<512>`) | 60 | 285 | +13 (increments grow 5 → 20) |
| sparse MLA prefill (`sparse_mla_prefill_mg_dual_kernel`) | 570 | 936 | +21.5 |
| MoE FP4 GEMMs + gather/scatter/silu | 1592 | 1605 | 0 |
| dense GEMM / all-reduce / mHC / zero_kv / other | 1407 | 1414 | 0 |
| **chunk total** | **3957** | **5347** | **+81** |

[measured] Totals over the 20 steps (93.4 s GPU): MoE FP4 GEMM 29.3 %, sparse MLA 16.3 %, indexer logits 16.2 %, other 8.6 %, mHC 8.2 %, all-reduce 6.4 %, dense GEMM 5.6 %, MoE other 4.8 %, indexer top-k 3.3 %, zero_kv 1.2 %.

**Model.** [inferred] Chunk time ≈ 3.09 s fixed + 9.9 ms per 1K tokens of prefix (fit to steps 1–18). Cross-check: predicts about 1,040 s for 1M against 1,010 s measured (E10), +3 %; predicts about 143 s for 256K against 162.8 s measured, −12 % (cause not established: chunk-index estimate or profiler effect). At 1M the model puts about 39 % of prefill in the fixed part (MoE etc.) and about 61 % in the prefix-dependent part: indexer logits ≈ 36 %, sparse MLA ≈ 17 %, indexer top-k ≈ 10 % (top-k grows faster than linear, so likely more).

**Code fact.** [measured, from `dsv4-attention.orig.py` lines 792, 804, 811] The Lightning Indexer uses all `index_n_heads` (64) heads with `ReplicatedLinear` `wq_b` and `weights_proj`, i.e. both TP ranks compute the full indexer logits and top-k for every chunk. [hypothesis, not tested] Splitting the indexer's prefix (KV) range between the two GPUs and merging the two top-k lists (512 candidates each, a small exchange) would roughly halve indexer logits + top-k per rank, up to about 20–25 % of 1M TTFT by the model. Needs a check of the worker trace to confirm the worker does the same work, and a code change in vLLM's indexer path.

**Verdict.** At long context, prefill is dominated by the indexer (logits + top-k), not by MoE or communication. The MoE and other fixed costs (about 3.1 s per 8192 chunk, ≈ 2,650 tok/s) bound the short-context prefill rate.

### E11b — Worker trace from the same run (2026-10-19)
- [measured] The worker recorded its own trace during E11 (`data/E11/worker-trace.json.gz`, rank 1, same 20 steps, same step wall times as the leader).
- [measured] The worker runs the same full indexer: top-k 59 → 287 ms per chunk (leader 60 → 285), logits 350 → 989 ms (leader 361 → 1143). This confirms from the trace that both GPUs compute the whole indexer for every chunk, so it is duplicated work.
- [measured] The worker's logits kernel is faster than the leader's by up to 13 % (step 18: 989 vs 1143 ms), and the worker's all-reduce time grows 340 → 509 ms while the leader's stays about 300 ms. [inferred] The worker waits at the all-reduce for the slower leader, so the leader is the critical path. [hypothesis] The cause is clock or power behaviour under load on the leader; idle clocks are equal on both (2411 MHz, max 3003). Not measured under load.
- [inferred] For the split-indexer idea in E11, the gain per rank is about half of logits + top-k, on the leader's critical path: about 0.7 s of 5.35 s per chunk at about 230K context, and about 20–25 % of 1M TTFT by the E11 model (still untested).

## E12 — Split-indexer design (2026-10-19, design only, nothing run)
**Facts from code and config.** [measured]
- Model config: 43 layers; `compress_ratios` gives 21 layers at ratio 4 (these have the Lightning Indexer), 20 at 128 and 5 at 0. `index_topk` 512, `index_n_heads` 64, `index_head_dim` 128, hidden 4096.
- E11 trace: 62 indexer logits and 62 top-k kernels per 8192 chunk (about 3 sub-chunks × 21 layers), and 88 all-reduces per chunk taking 300 ms in total. [inferred] At 64 MB each (8192 × 4096 bf16) that is about 19 GB/s effective.
- The prefill loop in `vllm/model_executor/layers/sparse_attn_indexer.py` (lines 449–530): per sub-chunk it gathers the indexer K cache (`cp_gather_indexer_k_quant_cache`), runs `fp8_fp4_mqa_logits(q, k, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=False)`, then `top_k_per_row_prefill`, then `_merge_dcp_topk_global`.
- vLLM already has an exact cross-rank top-k merge (`_merge_dcp_topk_global`, for decode context parallel, DCP). Its docstring argument: any token in the global top-K is also in its own rank's local top-K, so exchanging the local candidates is exact. But DSV4's model code (`vllm/models/deepseek_v4/`) has no DCP support, so turning DCP on is not an option without porting all DSV4 caches and attention.

**Design.** [hypothesis, not tested]
- Patch `sparse_attn_indexer.py` (bind-mounted like the GEMV patch, gated by a new `DSV4_IDX_SPLIT`, default off until validated). Prefill path only; decode unchanged.
- With TP = 2 and the indexer replicated, each sub-chunk's keys are split at a point s: rank 0 scores keys [0, s), rank 1 scores [s, L). K is sliced and ks/ke are clamped and offset per rank, so each rank's logits and top-k cover about half the keys. s is chosen to balance work (about half of the mean row end).
- Each rank: local top-512 → global ids (rank 1 adds s) → gather the scores → TP all-gather of (score, id) → top-512 of the 1,024 candidates.
- Exchange size [inferred]: 32 MB per indexer layer per 8192 chunk (fp32 score + int32 id), about 21 × 32 MB ≈ 670 MB per chunk, about 35 ms at 19 GB/s. Saving [inferred] about 0.7 s per chunk at about 230K context, growing linearly with context.

**Open points to check in the offline test.**
1. Do `top_k_per_row_prefill` indices count from the row start or from 0?
2. Does downstream sparse MLA need a particular index order?
3. Tie behaviour.
4. That time falls by about half with a half-size K slice.

**Offline test plan (E12a).** A standalone script in the same image on one GPU, at real shapes (about 2,730 rows per sub-chunk; keys 57K for 230K context and 256K for 1M), with random FP8 data:
- Compare the per-row top-512 sets of the full path against split + merge (expect identical, apart from exact ties).
- Time the full path against each half.
- Gate: each half ≤ 55 % of the full time, and sets identical.

Then E12b is a serving test: a temperature-0 output comparison with the patch on and off, plus 64K / 256K / 1M TTFT.

### E12a — Offline split-indexer test (2026-10-19): PASS
**Setup.** Server down. Throwaway container from the same image on the leader GPU. Script `scratchpad/e12a/e12a_idxsplit.py` (runner `run-e12a.sh`), output `data/E12/e12a.jsonl`. The shapes match the real indexer: FP8 path (the run logs "Using FP8 indexer cache"), 64 heads × 128, 2,731 rows per sub-chunk, keys = context / 4, a single request (ks = 0). Random data. Median of 10 timed runs.

**Findings.** [measured]
- Top-k ids count from each row's `ks`, not from 0 (checked with ks = 1000). The current top-k output is not sorted.
- The split point must be aligned: an unaligned K slice start (s = 8362) fails in DeepGEMM with `CUDA_ERROR_INVALID_VALUE`; multiples of 64 work. [inferred] TMA needs the fp32 K-scale slice 16-byte aligned (8362 × 4 B is not). Rule: s multiple of 64.

| context | keys | full logits + top-k | half 0 | half 1 | merge (torch) | worst half / full | rows identical | tie-only rows |
|---|---|---|---|---|---|---|---|---|
| 64K | 17,066 | 5.35 ms | 2.75 | 2.89 | 2.91 | 0.54 | 2731 / 2731 | 0 |
| 230K | 58,026 | 20.61 ms | 9.49 | 9.65 | 3.09 | 0.47 | 2730 / 2731 | 1 |
| 1M | 258,730 | 96.32 ms | 48.45 | 48.36 | 3.14 | 0.50 | 2730 / 2731 | 1 |

"Tie-only" means the two selections differ only by keys with exactly equal scores. The current kernel's choice between equal scores is arbitrary too.

**Gate** (identical apart from ties, and each half ≤ 0.55 × full): passed at all three lengths.

**Net effect.** [inferred]
- Per indexer sub-chunk, the saving is full − half − merge − exchange. The exchange is about 11 MB, about 0.6 ms at 19 GB/s.
  - 64K: about −0.4 ms, a small loss. The merge costs more than it saves.
  - 230K: about +7 ms.
  - 1M: about +44 ms.
- So the split should switch on only above a key-count threshold (about 32K keys ≈ 128K context, to be tuned).
- Over a full 1M prefill (62 sub-chunks per 8192 chunk, 128 chunks, average context 512K by linear interpolation): about 160 s saved of 1,010 s, about −16 % TTFT (≈ 14.2 min).
- A faster merge (the torch gather + cat + topk now takes 3 ms) would raise this towards −18 %.
- These are estimates from offline timings; the serving test (E12b) decides.

### E12b — Split-indexer patch written and checked offline (2026-10-19)
- Patch `patches/dsv4-sparse-attn-indexer.py` (md5 ffcdc4a0…), generated from the image's `vllm/model_executor/layers/sparse_attn_indexer.py` (saved as `patches/dsv4-sparse-attn-indexer.orig.py`, md5 51d96e3a…).
- It adds `_dsv4_split_ok` / `_dsv4_split_logits_topk` and one branch in the prefill loop. The split is used only when the sub-chunk has ≥ 32,768 keys, the FP8 cache is in use, DCP = 1, TP = 2, not XPU, and no CUDA graph is being captured.
- Split point s = n/2 rounded down to a multiple of 64. Merge: TP all-gather of (score, id) pairs, then torch.topk of the 1,024 candidates.
- Launcher wiring staged as `scratchpad/apply-e12b-idxsplit.sh` (gate `DSV4_IDX_SPLIT`, default 0). Dry-run on copies: syntax OK, diff as intended. Not yet applied.
- [measured] Offline check of the patched function itself (`scratchpad/e12b/check_patch.py`, `data/E12/e12b-precheck.jsonl`), both ranks simulated with a stand-in all-gather, against the original logits + top-k:
  - single request at 230K: 2730 / 2731 rows identical, 1 tie-only;
  - two sequences in one chunk (nonzero ks, rows with no keys on one rank): 2731 / 2731;
  - rows with fewer than 512 keys: 512 / 512.
  - No invalid sentinels.
- My error during the check: the first short-row case set `ke` up to 40,212 with only 40,000 keys. The original path read past the end, the patch clamped, so 212 rows "differed". The test was fixed (n = 40,448), not the patch.
- [measured] The empty-row case returns -1 from `top_k_per_row_prefill`.
- Serving test client `tools/e12b_client.py`: deterministic prompt per context length with a hidden 8-digit code at 37 % depth, temperature 0, 64 tokens, logprobs recorded.

### E12b baseline — split indexer OFF (2026-10-19, run dsv4-t2-20261019T215340Z-549769)
[measured] `tools/e12b_client.py`, greedy, 64 tokens; data `data/E12/e12b-base.jsonl`. Patch not mounted (0 sparse_attn mounts, no "split indexer" log line).

| context | prompt tokens | TTFT | prefill tok/s | decode tok/s | code found |
|---|---|---|---|---|---|
| 64K | 65,873 | 36.8 s | 1,792 | 30.58 | yes |
| 256K | 261,619 | 141.8 s | 1,845 | 27.38 | yes |

[inferred] The 64K run was the first request after boot. Its TTFT is above E10's 29.8 s, probably first-request JIT (E07 status entry); not verified. The 64-token decode rates are over short outputs and are not comparable with E07/E10 decode numbers.
- [measured] Warm 64K re-run (target 65537, different prompt, same server): 65,933 tokens, TTFT 39.4 s (1,671 tok/s), code found. So the 36.8 s was not first-request JIT; my JIT guess above is wrong. 64K TTFT with this client (37–39 s) is above E10's 29.8 s with `ctxbench.py`; the cause has not been looked into. The on/off comparison uses this client only.

### E12b — split indexer ON, first results (2026-10-19)
- [measured] First boot with `DSV4_IDX_SPLIT=1` (run dsv4-t2-20261019T220356Z-560283) was aborted by the start script at 15:08:29 PDT ("startup guard/readiness failure"), about 20 s after the post-load reclaim.
  - Patch mounted on both nodes; no Python errors in the leader log.
  - The leader allocator observer logged an `nvidia-smi` call killed after its 8 s timeout at that time.
  - [hypothesis] The observer check failed (`wait_for_api` rc = 3). The rc was not captured, so this is unconfirmed.
  - [inferred] Not the patch: it only runs during prefill, and no request had been sent.
  - Retry (run dsv4-t2-20261019T222156Z-568783) became ready in 260 s with the patch mounted on both nodes.
- [measured] "DSV4 split indexer active" logged once on the leader and once on the worker; no errors. Data in `data/E12/e12b-split.jsonl`.

| context | TTFT base (boot 549769) | TTFT split (boot 568783) | code found | tokens identical before first difference |
|---|---|---|---|---|
| 64K (65536) | 36.8 s | 29.7 s | yes | 3 of 55 |
| 64K (65537) | 39.4 s | 29.5 s | yes | 3 of 60 |
| 256K | 141.8 s | 134.0 s (−5.5 %) | yes | 3 of 52 |

- [inferred] **At 64K the split is not active** (about 16.5K keys per indexer sub-chunk, below the 32,768 threshold), yet TTFT differs by 19–25 % and the text diverges at token 3 (newline vs double newline, both low-margin whitespace choices).
  - So between boots there is both a TTFT difference not caused by the patch (the baseline boot was slow; 29.5–29.7 s matches E10's 29.8 s) and token-level nondeterminism. Cause unknown.
  - Consequences: the cross-boot token comparison cannot validate exactness (the offline checks E12a / E12b-precheck remain the exactness evidence), and the 256K −5.5 % is confounded by the slow baseline boot.
- 1M run (split on) in progress; comparison against E10's 1,010.1 s (same chunk / KV settings, split off).

### E12b — 1M with the split indexer ON (2026-10-19, run dsv4-t2-20261019T222156Z-568783)
- Two of my client errors first: target 1,048,576 and then 1,036,288 both gave HTTP 400. The prompt came out at 1,058,675 tokens, over `max_model_len`, because the filler's word counter grows longer with depth and the per-word estimate overshoots near 1M. Fixed in `tools/e12b_client.py`: it re-scales only when over target by more than 1 %, so the 64K / 256K prompts are unchanged (their overshoot ≤ 0.5 %).
- [measured] 1,036,267 prompt tokens: **TTFT 813.7 s (1,274 tok/s)**, code found, answer coherent. Lowest MemAvailable leader 16 GiB / worker 21 GiB, PSI 0, no watchdog, no ALERT. Data `data/E12/e12b-split-1M.json` / `.mon`.
- [measured] Against E10 (1,035,910 tokens, 8192 chunks, same KV, split off): 1,010.1 s → 813.7 s = **−19.4 %** (−196 s). E11 / E12a model predicted about −16 %.
- [inferred] Caveats:
  - The baseline is from a different client (`ctxbench.py`) and a different boot.
  - Today's baseline boot showed a 19–25 % slowdown at 64K that was not caused by the patch, but this split boot's 64K (29.5–29.7 s) matches E10's (29.8 s). So the comparison boot does not look slow.
  - A same-client 1M baseline with the split off would make this conclusive.

### 2026-10-19 — Boot aborts traced to the allocator observer's nvidia-smi timeout
- [measured] Boot dsv4-t2-20261020T014345Z-600020 (split OFF, for the confirmation run) aborted with "startup guard/readiness failure" at 18:48:56 PDT, 12 s after the post-load reclaim. This is the same pattern as boot 560283 (split ON), so the patch did not cause either.
- [measured] Across the last 8 boot directories: the two boots that aborted after load (560283, 600020) each have exactly one `nvidia-smi … Killed` line in `observer/observer.err`. The three boots that reached serving (505899, 549769, 568783) have none. 438368 and 430837 failed earlier for other, logged reasons.
- [measured, from code] `allocator-observer.sh` runs `set -Eeuo pipefail` and calls `nvidia-smi` (8 s timeout) every 5th sample. A timed-out call ends the script; `check_observers` in `start-dsv4-default.sh` then fails, `wait_for_api` returns 3, and the start script aborts.
- [inferred] `nvidia-smi` stalls for more than 8 s while the GPU is busy right after weight loading (KV / graph setup). The observer's death, not memory distress, ends the boot. The guards' memory rules never fired in either boot.
- Fix staged: `scratchpad/apply-observer-smi-fix.sh` (backup `allocator-observer.sh.bak-20261019-smi`) appends `|| printf 'nvidia-smi sample failed (rc=%s)\n' "$?"` to both nvidia-smi calls, so a timeout is recorded in the data and sampling continues. Tested: under `set -Eeuo pipefail` a timed-out command now prints rc 124 and the script continues. The start script copies the observer to the worker at each start, so one edit covers both nodes. Not yet applied.
- [measured] Observer fix applied by the user (2 `sample failed` handlers in `allocator-observer.sh`). The next boot, dsv4-t2-20261020T015949Z-607768 (split OFF), logged one `nvidia-smi sample failed` in the observer data, the observer stayed alive, and the boot reached ready in 160 s. This confirms the cause and the fix.

### E12b — Confirmation: same-client 1M with the split OFF (2026-10-19, run 607768) — SUCCESS
- [measured] Same client, same prompt (1,036,267 tokens, the same code 39623663): TTFT **1,010.3 s** (1,026 tok/s), code found. Lowest MemAvailable leader 16 GiB / worker 21 GiB, PSI ≤ 2, no watchdog, no ALERT. Data `data/E12/e12b-base-1M.json` / `.mon`.
- [measured] Split ON (813.7 s) vs OFF (1,010.3 s) on the identical prompt: **−19.5 % (−197 s)**. The OFF result also matches E10's 1,010.1 s with the other client, so the earlier caveat is resolved.
- **Verdict: SUCCESS.** The split indexer cuts 1M TTFT from 16.8 to 13.6 min. Exactness rests on the offline checks (E12a, E12b-precheck). Both 1M answers found the code. Recommended as the default.

## E13 — Leader vs worker GPU clocks under load (2026-10-19)
**Setup.** Run 607768 (split OFF). `nvidia-smi --query-gpu=… -lms 1000` on both nodes during one 263,915-token prompt (`tools/e12b_client.py 262145`): TTFT 143.9 s, 1,834 tok/s, code found. Data `data/E13/clk-leader.csv`, `clk-worker.csv`, `p256k.json`. Statistics are over samples with util ≥ 90 % (leader 146, worker 145).

| | leader | worker |
|---|---|---|
| graphics clock, median (min–max) | 2,418 MHz (2,268–2,476) | 2,483 MHz (2,444–2,522) |
| power, median | 74.2 W | 70.5 W |
| temperature, median (max) | 80 °C (88) | 72 °C (84) |
| temperature, first → last third | 72 → 82 °C | 63.5 → 78 °C |
| idle temperature before the run | 53 °C | 47 °C |
| throttle reasons (samples) | none 115, SW power cap 17, **SW thermal slowdown 13**, HW slowdown + HW thermal slowdown 1 | none 129, SW power cap 16 |

[measured] The leader runs 8 °C hotter, draws 3.7 W more at a 2.6 % lower median clock, and hits thermal slowdown (`0x20`, once `0x48`). The worker never does.

[inferred] The 2.6 % clock gap cannot by itself explain E11b's 13–15 % gap in the indexer logits kernel. In E11/E11b the gap is kernel-specific: logits 1143 vs 989 ms (+15.6 %), sparse MLA 936 vs 884 ms (+5.9 %), MoE FP4 GEMM 1380 vs 1388 ms (≈ 0). [hypothesis] The logits kernel writes a large fp32 [rows × keys] matrix (about 0.6 GB per call at 230K), so it may be memory-bandwidth sensitive, and the leader's unified memory is shared with the API server / EngineCore and guard processes. Not tested. A standalone kernel benchmark on each node with the server down would separate hardware from workload.

[inferred] The leader's higher idle and load temperatures point to cooling or airflow differences between the two boxes; worth a physical check.

### E13b — Standalone benchmark on both nodes, server down (2026-10-19)
**Setup.** Identical container and script on both nodes at the same time (`scratchpad/e13/e13_bench.py`, `run-e13b.sh`). Data `data/E13/e13b-leader.json`, `e13b-worker.json`.

| [measured] | leader | worker | leader vs worker |
|---|---|---|---|
| 2 GiB copy (read + write) | 246.3 GB/s | 246.7 GB/s | −0.2 % |
| write | 199.5 GB/s | 199.9 GB/s | −0.2 % |
| bf16 GEMM 8192³ | 96.5 TFLOP/s | 98.6 TFLOP/s | −2.1 % |
| indexer logits, 224K shape | 16.76 ms | 16.16 ms | +3.7 % slower |
| indexer logits, 1M shape | 75.33 ms | 72.78 ms | +3.5 % slower |
| top-k, 224K / 1M | 4.85 / 22.98 ms | 4.89 / 22.71 ms | ≈ 0 / +1.2 % |
| logits 1M, 60 s sustained (first → last) | 75.32 → 78.71 ms | 73.29 → 75.82 ms | last +3.8 % |
| end of run (clock, temp, power) | 2,112 MHz, 83 °C, 92.3 W | 2,190 MHz, 78 °C, 92.1 W | −3.6 % clock |

[measured] From the E11 traces: the logits kernel never overlaps other GPU work on either node (overlap fraction 0.000; single stream), and its median duration is 13.34 ms on the leader vs 12.82 ms on the worker (+4 %).

[inferred]
- Memory bandwidth is identical, so the "memory contention" hypothesis in E13 is not supported.
- With nothing else running, the leader is 2–4 % slower, which matches its lower clock at equal power and higher temperature.
- In serving (E11/E11b) the per-chunk logits gap grew over the run: chunk step 1 +3 %, step 9 +6 %, step 18 +15.6 %. Standalone, the gap is about 3.5 % at both the 224K and the 1M shape, so it does not grow with context size. A gap that grows with time under load fits progressive thermal throttling on the leader (E13: 72 → 82 °C, SW thermal slowdown in 9 % of busy samples). Not proven: the standalone sustained test lasted 60 s, while a prefill lasts minutes.
- Practical lever: leader cooling or airflow (physical check), or a clock cap that keeps both GPUs equal and cool (Velvet's decision 1).

## 2026-10-19 — Worker-loss detection (staged)
**Finding.** [measured, from code]
- During serving nothing watched the worker. The guards are passive: they only latch ALERTs, and `start-dsv4-default.sh` exits once the API is ready.
- vLLM's `MultiprocWorkerMonitor` (`v1/executor/multiproc_executor.py`) waits only on the sentinels of local worker processes.
- [inferred] A lost worker therefore leaves the leader blocked at its next collective, with no alert. Not reproduced: that would need a real worker failure.

**Fix.** `dsv4-peerwatch.sh` (scratchpad `peerwatch/`, installed by `scratchpad/apply-peerwatch.sh`; backups `*.bak-20261019-peerwatch`).
- Started detached by the start script once the API is ready (`DSV4_PEERWATCH=0` skips it).
- Every 10 s it runs `docker inspect` of the worker container by exact ID over the CX7 ssh path.
  - Worker container not running or absent → `dsv4-abort.sh` at once (latches the ALERT on both nodes, exact-ID stops).
  - Unreachable 6 times in a row (about 60–90 s) → the same abort.
  - It exits by itself when the leader container stops or another run becomes active.
  - It logs to `runs/<id>/peerwatch.log` (only state changes).
- `launch-dsv4.sh down` kills the run's watcher before aborting, so a deliberate down is not reported as a lost worker.

**Test.** [measured] Dry-run mode (`DSV4_PEERWATCH_DRYRUN=1`, interval 1 s, misses 3), temp state dir, against the live run 647825:
- healthy → no action;
- nonexistent worker ID → "worker container absent" → would abort;
- unreachable peer 192.0.2.1 → 3 logged misses (rc 255) → would abort;
- an exited worker container (an old parked one) → "worker container not running (false exited 0)" → would abort;
- nonexistent leader ID → exits quietly;
- another active run → exits quietly.
- The live server stayed healthy (/health 200). The apply script was dry-run on copies: syntax OK, diff as intended. Not yet applied.
- [measured] Applied by the user 2026-10-19 20:39 PDT (`syntax OK`, diff as intended; `dsv4-peerwatch.sh` installed). Takes effect at the next start.

## 2026-10-20 — Velvet's reply to the 2026-10-19 message [measured: Velvet's text]
- Clock cap: leave uncapped while thermal throttling is not a problem; keep watching it (D8).
- DSpark: the rank-divergence deadlock and prefill at large contexts are still issues. Velvet thinks the WiFi-roaming hangs are not the main DSpark problem and suspects TP=2 and GB10 compatibility. Go ahead when ready, after reviewing the PRs against vLLM main that tried to fix this and why they were not merged (D10).
- Patches: may be on by default; also see whether they can be merged into vLLM main so they are not bespoke to one model; read vLLM's CONTRIBUTING.md before opening anything (D9).
- Velvet asks that the technical details of each change be understood well enough to explain (needed for upstream PRs).
- Next project queued by Velvet: inference stability for the <other model> model (a variant of glm-5.3-flash-nvfp4). Not started.

## E14 — Re-profile at 256K with the split indexer ON (2026-10-20) · COMPLETE
**Setup.** Run dsv4-t2-20261020T225038Z-724557, started by the user with `DSV4_IDX_SPLIT=1 DSV4_PROFILE=1`. [measured] The patched `sparse_attn_indexer.py` is mounted in both containers (md5 ffcdc4a05c6e…); profiler config as E11 (torch, delay 10 / max 20 iterations). Method as E11: `POST /start_profile`, then `tools/run-guarded.sh 262144`.

**Request.** [measured] 263,521 prompt tokens, TTFT 169.7 s (1,553 tok/s, profiler capturing 20 steps), decode 25.9 tok/s. Lowest MemAvailable leader 14 GiB / worker 18 GiB, PSI ≤ 1, watchdog did not fire. Peerwatch ran live for the first time (started 15:55:47, no events). Data: `data/E14/` (`p256k.result`, `p256k.mon`, `leader-trace.json.gz`, `worker-trace.json.gz`, `profiler_out_0.txt`); analysis `scratchpad/e11.py`, `scratchpad/e14_other.py`.

**Step alignment.** [measured] Steps 1–5 match E11 within 1–2 % in every kernel class (indexer logits 365 / 506 ms at steps 1 / 5 against 361 / 505), so the 20 captured steps cover the same chunks as E11. The split engages from step 6 (first sub-chunks with ≥ 32,768 keys); from step 7 indexer logits drop to about 60 % of the step-5 level.

**Per-chunk breakdown, step 18 (about 230K prefix), leader.** [measured]

| kernel class (ms) | E11 split OFF | E14 split ON | change |
|---|---|---|---|
| indexer logits | 1143 | 545 | −598 (−52 %) |
| indexer top-k | 285 | 86 | −199 (−70 %) |
| sparse MLA | 936 | 910 | −26 |
| MoE FP4 GEMM + other | 1605 | 1564 | −41 |
| all-reduce / all-gather (NCCL) | 297 | 323 | +26 |
| other (not classified) | 405 | 545 | +140 |
| mHC, dense GEMM, zero_kv | 692 | 693 | 0 |
| **step wall** | **5347** | **4653** | **−694 (−13 %)** |

- [measured] Kernels per step at step 18: 2,334 (E11) → 6,702 (E14). The extra kernels are the torch merge in the patch: elementwise (46 ms), scatter/gather (29 ms), `radixSortKVInPlace` (10.5 ms, from `torch.topk`), `CatArrayBatchedCopy` (10.4 ms) and smaller ones. Together with the all-gather that is about 166 ms per chunk, i.e. about 2.6 ms per indexer call (63 calls per chunk), consistent with the offline merge time of about 3 ms (E12a).
- [measured] Top-k fell by more than half (−70 %): its cost per row grows faster than linearly with the number of keys (E11), so halving the keys more than halves it.
- [measured] The worker shows the same pattern (step 18: logits 989 → 484, top-k 287 → 82, wall 5347 → 4653). The leader's logits kernel is still slower than the worker's (545 vs 484 ms, +13 %), and the worker's NCCL time is higher (475 vs 323 ms). [inferred] The worker still waits for the leader at the collectives, as in E11b (E13: the leader runs hotter).
- [measured] GPU time over the 20 captured steps: 93.4 s → 86.5 s (−7.4 %). GPU busy ≈ step wall in every step, so the extra launches did not starve the GPU.
- [measured] Step 6 was 5,392 ms with every kernel class (including MoE, 1,757 against about 1,385 ms) about 27 % slower; step 7 onward normal. [hypothesis] A transient GPU slowdown (clock/thermal) or the first allocation of the merge buffers; clocks were not logged in this run.

**TTFT.** [measured] 169.7 s against 162.8 s in E11, although every captured step from 7 on is faster. [inferred] The difference is outside the captured steps (the other ~234 chunks). Not explained; this run did not log clocks, and E13 showed the leader slowing over time. Profiled TTFTs are not used for speed claims: the speed evidence stays E12b without the profiler (256K −5.5 %, 1M −19.5 % same client).

**Where 1M prefill time goes now.** [inferred, E11 model with the measured E14 indexer reduction; not profiled at 1M] Of 813.7 s: fixed per-chunk cost (MoE, mHC, dense GEMM, all-reduce, other) about 3.1 s × 128 chunks ≈ 395 s (≈ 49 %); indexer (logits + top-k, now halved) ≈ 240 s (≈ 30 %); sparse MLA ≈ 175 s (≈ 21 %); torch merge ≈ 0.17 s × about 110 split chunks ≈ 20 s (≈ 2 %). The sum (≈ 830 s) is within 2 % of the measured 813.7 s.

**Verdict.** The split indexer works as designed in serving: at about 230K context it halves indexer logits, cuts top-k by 70 % and saves about 0.7 s per chunk (−13 %), on both ranks. Remaining prefill targets at 1M, largest first: the fixed MoE FP4 cost (about 1.56 s per chunk, the largest single class), the still-dominant indexer, sparse MLA, then the merge (a fused merge kernel would recover at most about 2 % of 1M TTFT).

## 2026-10-20 — Upstream check for our two vLLM patches (research, read-only)
Notes: `reports/research_notes/vLLM upstream patches/notes.md` (every claim tagged with a URL or file:line).
- [measured: GitHub API] vLLM #54951 "[Perf][GLM-5.3-Flash] Shard long-context indexer prefill rows across TP" (zigzagcai) was merged 2026-10-11. It removes the same duplicated indexer work that our split targets, but splits **query rows** across TP ranks instead of keys. Each rank scores its rows against all keys and its final int32 top-k indices are all-gathered (`all_gatherv`), so there is no score merge and no tie question. It works for any TP and is generic to DSA indexer models.
- [measured: GitHub API] #61647 (merged 2026-10-15) gates it on **total** scheduled prefill rows through `AttentionConfig.indexer_tp_shard_min_rows`, default 65,536. [inferred] With our 8,192-token chunks it would not engage by default; it would need `indexer_tp_shard_min_rows` ≤ 8192.
- [from the notes, not re-verified by me] Our image (46638857) predates both. No CUDA key-split PR like ours exists upstream. A key-split variant for MiniMax (#57702) was closed unmerged.
- **Consequence:** our key-split patch would very likely be a duplicate under vLLM's contribution rules (`docs/contributing/README.md`, `AGENTS.md`: duplicate PRs must not be opened; AI-assisted PRs need full human review, disclosure, DCO sign-off and end-to-end benchmarks).
- **Better path** [hypothesis, untested]: use the upstream row sharding (newer image, or a backport of #54951 + #61647) with `indexer_tp_shard_min_rows: 8192`, A/B against our patch at 64K / 256K / 1M. Row sharding has no 166 ms/chunk merge (E14), so it may be equal or faster. Contribute GB10 / TP=2 measurements for the threshold upstream instead of our patch.
- GEMV compressor patch (`dsv4-attention.py`, +1.1 % decode): no upstream duplicate found; a weak case on its own (one platform, cross-boot measurement). It would need a GB10/SM12x gate and a same-boot benchmark plus accuracy eval, or could go as a cuBLAS report instead.

## 2026-10-20 — DSpark upstream survey (research, read-only) and a GB10 prefill-hang fix our image lacks
Notes: `reports/research_notes/DSpark upstream survey/notes.md`. Below, "[measured]" means checked by me in the running container or via the GitHub API; the rest is from the notes.
- [measured] vLLM #51538 "[Bugfix] Make DSV4 sparse MLA work end-to-end for plain decode, MTP, and DSpark" was merged 2026-08-15. [from notes] It is in our image (vLLM `0.26.1rc1.dev1219+g46638857f`) but not in Anemll's `dspark-vllm-gx10:0.1.1` (vLLM 0.25.2.dev0). Velvet's backport PR to Anemll (#12) is unreviewed; that repo is inactive. [measured] Our image's DSpark code is in `vllm/v1/worker/gpu/spec_decode/dspark/`.
- [from notes] PRs still open that bear on TP rank divergence: #56831 / #62769 (adaptive-verification sync), #49027 (cross-rank agreement before drafting), #50843 (out-of-vocabulary sampled token), #52499 (GB10 spec-decode shapes, waits for FlashInfer #4802), #52292 (autotune hang at multi-node start). There is no general TP consensus guard in vLLM. Clue from Velvet's 660K incident: rank 0 alone did one extra logits gather of 6 × 64,640 elements, i.e. one rank took a drafting branch the other did not.
- [measured] FlashInfer #4732 "[bug fix] Issue 3700 sparse mla sm121 hang" was merged 2026-09-01. Issue #3700 is a flaky timeout of `test_sparse_mla_sm120` on Spark. The fix changes the producer/consumer named-barrier handshake in `sparse_mla_sm120/prefill_kernel.cuh` to alternate between two barrier IDs (`bar_sync_alt` / `bar_arrive_alt` in `arch/barrier.cuh`); arriving twice in one phase desynchronised the barrier.
- [measured] Our image's FlashInfer is `0.6.18.dev20260819` and does **not** have this fix: `barrier.cuh` has no `bar_sync_alt`, and `prefill_kernel.cuh` still uses the single-ID `bar_sync_t<1>` / `bar_arrive_t<1>` (lines 157, 522, 785, 826, 1517). That file defines `sparse_mla_prefill_mg_dual_kernel`, the sparse MLA prefill kernel in all our E11 / E14 traces.
- [inferred] Our DSpark-off serving runs the kernel with the known GB10 hang bug. It has not hung in our runs so far, but a hang would show as a GPU stuck busy (the 96 % wedge class) with the other rank waiting at a collective. It is a stability fix (G1) independent of DSpark, and it may also explain part of Velvet's "prefill at large context" problem [hypothesis].

## E15 — FlashInfer #4732 backport: sparse MLA SM120/121 prefill hang fix (2026-10-20) · SUCCESS (offline test and serving check pass)
**Facts.** [measured]
- Our image's `sparse_mla_sm120/arch/barrier.cuh` and `prefill_kernel.cuh` are byte-identical to the PR's base (git blobs a06c86d / 1d2b344). The PR diff applies cleanly, and the results equal the PR's result blobs (7aaad22 / 9b0e8ac).
- FlashInfer loads the prebuilt module `flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so` whenever it exists (`jit/core.py` `try_load`), so header changes alone do nothing. The prebuilt `.so` holds sm_120 and sm_121a code. [inferred] It was built from the same 0819 sources, so it lacks the fix too; this cannot be read from the binary.
- The image has nvcc 13.0.88 and ninja. FlashInfer's JIT targets `-gencode=arch=compute_121a,code=sm_121a` on GB10.
- The bug, as read from the source (`patches/fi4732/README.md`): IO warps block on named barrier 1 per tile, while math warps only *arrive* on it and then proceed on the next tile's mbarrier. A delayed IO warp group lets the math warps arrive twice in one barrier phase. The fix alternates barrier IDs 1/5 by tile parity. Barrier ID 5 is otherwise unused in that file (used: 2, 3).

**Files.**
- `patches/fi4732/`: patched and original headers, the PR diff, FlashInfer's test at commit f1e2a5c, and a README.
- Scratchpad `fi4732/build.sh`: builds the module twice in a throwaway container with no GPU and no network (`orig` = image headers, as a control for the build pipeline; `fix` = #4732), and copies `fix` to `patches/dsv4-fi4732-sparse_mla_sm120.so`.
- Scratchpad `fi4732/test.sh`: runs `pytest -k prefill` of FlashInfer's test against three variants (`aot` = prebuilt, as served today; `orig`; `fix`) with a hard timeout, where a timeout counts as a hang. Output goes to `data/E15/`.
- `scratchpad/apply-fi4732.sh`: launcher wiring, `DSV4_FI4732=1` bind-mounts the `.so` read-only on both nodes; default 0. Dry-run on copies: syntax OK, diff as intended. Not applied.

**Plan.**
1. With the server down: build, then test.
2. Gate: `fix` passes the same tests as `aot`, with no new failures and no hang.
3. Then a serving run with `DSV4_FI4732=1`: 64K / 256K / 1M TTFT and the retrieval check, compared with E12b. Not expected to change speed (the same instructions apart from the barrier ID).
4. [hypothesis] The original hang is flaky (issue #3700: an intermittent CI timeout), so a clean A/B cannot prove the fix. It can only show that the fix does no harm. Evidence for the fix is the upstream analysis and merge.

### E15 — Build and offline test (2026-10-20, server down, leader GPU)
**Build.** [measured] Two builds, about 25 s each, both sm_121a only:
- `orig` .so md5 bb964162… (image headers);
- `fix` .so md5 23acbe9f… (#4732 headers), copied to `patches/dsv4-fi4732-sparse_mla_sm120.so`.

SASS check of the prefill kernels (`cuobjdump -sass`; arrive instructions counted):

| module | `BAR.ARV 0x1` | `BAR.ARV 0x5` | note |
|---|---|---|---|
| prebuilt (`aot`) | 120 | 0 | sm_120 + sm_121a copies |
| `orig` | 60 | 0 | |
| `fix` | 60 | 60 | the fix is in the binary |

**Test.** [measured] FlashInfer's `test_sparse_mla_sm120.py` (commit f1e2a5c), `pytest -k prefill` (163 tests), 3 rounds × 3 variants, 900 s hard timeout. Data: `data/E15/summary.tsv`, `test-*.log`.

| variant | round 1 | round 2 | round 3 | hangs |
|---|---|---|---|---|
| `aot` (prebuilt, what serving uses today) | 163 passed, 14 s | 163 passed, 13 s | **HANG** (after 131 passed; stuck in `test_sparse_mla_sm120_prefill_dsv4[True-256-128-1024]`) | 1 / 3 |
| `orig` (our build, image headers) | **HANG** (after 130; `prefill_dsv4[True-256-128-256]`) | **HANG** (after 20; `prefill_dsv3_2[True-256-64]`) | **HANG** (after 20; same test) | 3 / 3 |
| `fix` (#4732) | 163 passed, 12 s | 163 passed, 12 s | 163 passed, 13 s | 0 / 3 |

- Every hang: the GPU stayed at 96 % utilisation with the test process alive and no progress until the timeout killed the container. After each kill the GPU process was gone and the next run started normally. No reboot or reclaim was needed; at the end the GPU was at 0 % with MemAvailable 113 GiB.
- [inferred] The unfixed kernel hangs on GB10 in FlashInfer's own tests, including DSV4 prefill cases, in the prebuilt module we serve with (1 of 3 runs) and more often in our own build of the same source (3 of 3). The difference between the two unfixed builds is most likely code generation or timing (the prebuilt one has different build settings); not investigated. With the fix: 0 hangs in 3 runs and all 163 tests pass, the same results as the prebuilt module when it does not hang.
- [inferred] This is a real stability risk for DSV4 serving today. A hang in serving would show as the leader or worker GPU stuck at 96 % with the other rank waiting at a collective: the "96 % wedge" class seen before. Whether any past serving hang was this bug is not established.
- Limits: 3 runs per variant is a small sample, and "0 of 3" for the fix does not prove the hang is gone. The upstream analysis and merge are the main evidence that the fix is correct.

**Next.** The user applies `scratchpad/apply-fi4732.sh`, then starts with `DSV4_FI4732=1`. Serving check: verify the mount on both nodes (md5 23acbe9f…), then 64K / 256K / 1M TTFT and the retrieval check against E12b. If clean, make it the default (as with the split indexer).

### E15 — Serving check with the fix (2026-10-20, run dsv4-t2-20261021T005449Z-775571) — PASS
**Setup.** [measured] Started by the user with `DSV4_FI4732=1` after applying `apply-fi4732.sh` (backups `*.bak-20261020-fi4732`). `sparse_mla_sm120.so` md5 23acbe9f… in both containers; split indexer on (md5 ffcdc4a0…); profiler off; peerwatch running. Ready at 17:59:37 (boot about 4.8 min). Client `tools/e12b_client.py` with the same targets and prompts as E12b. Data: `data/E15/serve-*.json|.mon`; runner `scratchpad/fi4732/serve-check.sh`.

| context | prompt tokens | TTFT, E12b split (no fix) | TTFT, E15 split + fix | decode tok/s | code found |
|---|---|---|---|---|---|
| 64K | 65,873 | 29.7 s | 29.9 s (+0.7 %) | 30.62 | yes |
| 256K | 261,619 | 134.0 s | 134.9 s (+0.7 %) | 27.31 | yes |
| 1M | 1,036,267 | 813.7 s | 819.2 s (+0.7 %) | 30.49 | yes |

- [measured] Lowest MemAvailable: leader 16 GiB, worker 20 GiB. PSI 0 on both. No watchdog trigger, no ALERT, no peerwatch events.
- [inferred] Speed is unchanged within run-to-run noise: +0.7 % at every size, smaller than the boot-to-boot spread seen in E12b. The fix changes only which barrier ID is used on odd tiles. The answer text differs slightly from E12b in wording but the code is right at every size; cross-boot text is not comparable anyway (E12b).
- **Verdict.** The fix is safe to serve: same speed, same retrieval, and FlashInfer's own tests show it removes a hang that the prebuilt module hits (E15 offline). Recommend making `DSV4_FI4732=1` the default, staged as `apply-fi4732-default.sh` for the user to run.

## 2026-10-21 — Housekeeping: fstrim guard fix, thermal logging, nvtop
- **fstrim false alerts.** [measured] The leader's ALERT snapshot from 2026-10-19 (`runs/…445582/leader/snapshot.json`) lists one D-state PID, 489943. The journal shows `fstrim[489943]` ran 00:58:40–01:00:26. Fix staged as `scratchpad/apply-guard-fstrim.sh`: `D_STATE_IGNORE = {"fstrim"}`, matched on the exact `comm` from `/proc/PID/stat`. Tested on a fake `/proc`: fstrim in D is ignored, while a kworker in D and a process whose comm contains "fstrim)" are still reported. Not applied. Takes effect for guards started after it (the launcher copies the guard to the worker at each start).
- **Thermal logging (D8).** `tools/thermlog.sh` (nvidia-smi every 30 s: clocks, power, temperature, utilisation, `clocks_event_reasons`), one instance per host. Started 2026-10-21 21:48 on the leader (`data/thermal/`) and the worker (`~/dsv4-thermal/`). Summary: `tools/thermsum.py`.
- **nvtop.** [measured] Velvet's nvtop (PID 78955, state Sl+) is running on the leader, not paused; none on the worker.
- **Message to Velvet** drafted: `reports/Message to Velvet 2026-10-21.md`.

## E16 — Backport of upstream indexer row sharding (vLLM #54951 + #61647) · PORTED, not run (2026-10-21)
Work dir: `scratchpad/upsplit/` (`PORT.md` = per-hunk notes, `port-combined.diff`, `tree/` git repo with commits base → port 54951 → port 61647, tests).
- [verified] Our three files (`model_executor/layers/sparse_attn_indexer.py`, `v1/attention/backends/mla/indexer.py`, `config/attention.py`) are byte-identical to upstream commit 46638857fdbb (our image's source).
- [measured] The PR diffs do not apply directly: 5 of 18 hunks fail, and others land only with fuzz 3 and offsets up to −332 lines. Ported by hand; 3 files, +186 / −17.
- Adaptations, each because our tree lacks upstream code:
  - no DSV4.1 `candidate_blocks` path;
  - no PCP+DCP KV all-gather block;
  - no `max_prefill_seq_len` field;
  - an added `pydantic.Field` import.

  The new functions and classes are source-identical to upstream. I reviewed the indexer and gate diffs. Each rank narrows its query rows and causal bounds per sub-chunk, the KV gathers stay unconditional, and one `all_gatherv` of int32 top-k indices runs per indexer call. Row counts come from CPU metadata (identical on both ranks), balanced by indexer cost.
- **Engagement in our setup** [from PORT.md, based on our launcher and the E08 boot log]:
  - requires TP > 1, DCP = 1, no PCP, PyNCCL on, `VLLM_USE_NCCL_SYMM_MEM` off, no batch-invariant mode, and a CUDA-graph mixed mode that is not FULL (ours resolves to FULL_AND_PIECEWISE, so mixed batches are PIECEWISE);
  - total prefill rows ≥ `indexer_tp_shard_min_rows`. That is set with `--attention-config '{"indexer_tp_shard_min_rows": 8192}'`; at the default 65,536 it never engages with our 8,192-token chunks.
- **Tests so far:** `py_compile` OK. A CPU simulation of the row bookkeeping (`tests/sim_row_shard_cpu.py`) matches the unsharded result bit for bit in 300 random cases at TP 2/3/4, and fails on a deliberately broken copy. Upstream's GPU test is ported (one argument removed) but not run.
- **Launcher constraint:** all three files must be mounted on both nodes. A leader/worker mismatch would make the ranks disagree on the collective, and NCCL would hang. It replaces our key-split file at the same path, so the two are mutually exclusive.
- **Next:**
  1. With the server down: upstream's test plus an exact-top-k check at DSV4 shapes in a throwaway container.
  2. Launcher wiring (a mode switch instead of `DSV4_IDX_SPLIT`).
  3. Serving A/B against our key split: 64K / 256K / 1M; the 1M reference is 813.7 s (E12b), 819.2 s with E15.

## I01 — Incident: leader network stack deadlock and orphaned worker (2026-10-22) · ROOT CAUSE FOUND (investigated 2026-10-23)
Run `dsv4-t2-20261021T005449Z-775571` (up since 2026-10-20 17:55 local).
- **No GPU fault.** [measured]
  - Leader: no Xid. The NVRM lines in boot `7c9042ce` stop at 2026-10-20 17:59 (boot-time `NV_ERR_NO_MEMORY`, a known class). None appear on 21–22 Oct.
  - The leader vLLM log has no errors. The last request was 2026-10-21 01:19 UTC. It shut down cleanly at 2026-10-23 00:20:11 UTC (17:20 local), exit 0, not OOM-killed.
  - Worker: the log is clean until 2026-10-23 00:20:12 UTC, one second after the leader powered off.
- **Trigger** [measured]: leader WiFi `wlP9s9` (MediaTek mt7925) had been roaming between 5 GHz APs every ~5 min since 09:31. At 10:25:40 it tried a 6 GHz BSSID (<bssid>, 6775 MHz), and wpa_supplicant logged "Authentication request to the driver failed".
- **Deadlock** [measured: hung-task traces, 10:28:15]:
  - `kworker/u82:0` (cfg80211_wiphy_work) holds the wiphy mutex and waits forever in `ieee80211_destroy_auth_data → … → mt7925_mac_sta_remove → mt7925_roc_abort_sync → cancel_work_sync`.
  - NetworkManager waits for the wiphy mutex in `nl80211_pre_doit`, while holding `rtnl` [inferred from the "likely owned by NetworkManager" lines].
  - Then wpa_supplicant, tailscaled, cups-browsed, rfkill_poll and the Ethernet `rtl8127_esd_task` (blocked in `rtnl_lock`) pile up behind it.
  - The work being cancelled presumably needs the wiphy mutex itself, i.e. a self-deadlock [hypothesis: an mt7925 driver bug, not checked upstream].
- **Guard:** the leader guard alerted `D-state>10s` at 10:25:53 (the stuck PIDs are the kworkers above). Alerting does not abort, so serving continued. vLLM uses CX7 (D6), which is not affected.
- **Recovery:** [measured] logind logged "Power key pressed short" at 17:20:11, i.e. a physical power-button shutdown. Velvet logged in over tailscale at 17:21. [inferred] Remote access was dead, since tailscaled was itself stuck on the lock.
- **Orphan worker** [measured, 2026-10-23 09:22]: container `dsv4-worker` is still Up. `VLLM::Worker_TP1` (PID 810281) holds 93.6 GiB and logs TCPStore "Broken pipe" to 192.168.200.10:25000 every second (113k lines). Peerwatch runs on the leader only, so nothing tears the worker down when the leader dies.
- **Exposure:** the leader is back on the same 6 GHz AP (channel 165, 6775 MHz), so this can recur. The worker's mt7925 had a firmware message timeout and reset on 2026-10-21 19:46 (no deadlock).
- **Next:** (1) stop the orphaned worker container and reclaim its memory; (2) keep the leader's WiFi off 6 GHz or roaming, or put management on wired Ethernet; (3) give the worker a leader-loss watchdog; (4) check upstream for an mt7925 `roc_abort_sync` deadlock fix.
- **Cleanup (2026-10-23)** [measured]:
  - Stopped `dsv4-worker` (exit 0).
  - Ran `gb10-reclaim` on both nodes (rc 0). MemFree went to 118.7 GiB on the worker (from 24 GiB free) and 118.7 GiB on the leader; worker GPU 0 %, 5 W.
  - Stopped the stale worker guard (PID 801478).
  - The leader ALERT for run 775571 is still there; a human clears it before the next launch.

## I02 — Boot wedged at KV allocation on the leader, recovered without reboot (2026-10-23) · ROOT CAUSE NOT PROVEN
Run `dsv4-t2-20261023T162854Z-14489`, launched 09:28:55 local on default settings (DSV4_FI4732 was still 0).
- **Timeline** [measured, local time]:
  - 09:33:21 the leader rank reserved 10.5 GiB KV (1,094,398 tokens); the engine made no progress after that.
  - 09:33:24 the post-load `gb10-reclaim` ran (drop_caches).
  - 09:33:58 the guard alerted `boot:psi_some>40_for_30s`. At the alert the leader showed memory PSI some/full 87/87, MemAvailable 29 GiB, and `nvidia-smi` calls in D-state in `os_acquire_rwlock_write` (the GPU driver lock).
  - The coordinated abort stopped the worker cleanly. On the leader, `docker stop -t 120` returned, but `VLLM::Worker_TP0` (PID 18420) stayed in R state using ~10 CPUs, mostly system time, with no signal pending.
  - Memory PSI stayed at 92–95 % for ~11 min; 16 `nvidia-smi` processes queued on the driver lock.
  - 09:43 `docker kill`: the container was reported exited, but PID 18420 kept running in the kernel.
  - `/proc/buddyinfo` (Normal zone) had no free blocks of order ≥ 9 throughout.
- **Recovery** [measured]: at 09:45 `gb10-reclaim` (drop_caches + compact_memory) created high-order blocks (order 9–13: 3206/980/172/20/3). Within 10 s PID 18420 exited (Z, then gone), D-state count went to 0 and PSI fell. A second reclaim on both nodes left MemFree 118.9 GiB each; both GPUs idle at ~4.5 W. **No reboot was needed.**
- **Interpretation** [inferred]: failure class 2 from memory (high-order fragmentation → direct compaction under the GPU driver lock). The driver was retrying high-order allocations that could not succeed until compaction freed contiguous blocks. Why this boot fragmented, when the same config booted cleanly on 19–20 Oct, is not established. Differences [measured]: leader uptime 16 h after a cold power-off, and the thermal logger (D8) plus allocator observer were polling `nvidia-smi` every 30 s; whether that polling matters is [hypothesis].
- **Lesson** [measured, single instance]: for this wedge, an explicit compaction released it where SIGKILL could not. A guard action of "compact first, abort second" in boot mode is a candidate change; not made.

## 2026-10-23 — Finishing items 6–9
- **6. FlashInfer #4732 fix on by default** (applied): `node-launch.sh` and `launch-dsv4.sh` default `DSV4_FI4732` to 1; `DSV4_FI4732=0` disables. The .so (md5 23acbe9f…, same as E15) is copied to the worker on each launch. Backups `*.bak-20261023`.
- **7. Leader WiFi pinned to a 5 GHz BSSID**: needs root; command handed to the user. Not applied yet.
- **8. Worker-side leader watch** (applied): `dsv4-leaderwatch.sh`, copied to the worker on each launch and started after serving. It probes `http://192.168.200.10:8888/health` every 10 s. After 18 consecutive failures (3 min) it latches the worker ALERT and stops the worker container by exact ID. It exits when the worker container stops; `DSV4_LEADERWATCH=0` disables it. Tested on the worker with a throwaway container in dry-run mode: leader down → action after 3 misses (test setting); healthy stand-in endpoint → silent; worker container stopped → quiet exit. Not yet run in a real serving run.
- **9. fstrim guard exception**: an edit to the guard was blocked by the session's safety policy (it modifies the safety monitor). Staged as `staged/apply-guard-fstrim.sh` for the user to run. Applied to a copy, it compiles, and against a fake `/proc` it reports D-state for `kworker/u8:1` and for a comm `x fstrim)`, but not for `fstrim`.
- **First boot with items 6–9 in place** (run `dsv4-t2-20261023T172856Z-26506`, launched 10:28:56 local) [measured]:
  - Serving at 10:35:00 (6 min 4 s); peak leader memory PSI some avg10 2.7, so no stall. The watcher's stall clear-up (reclaim on PSI > 40 for 15 s) never fired.
  - FlashInfer #4732 .so mounted on both nodes.
  - Leaderwatch running on the worker and peerwatch on the leader, both started 10:34:58.
  - Leader WiFi pinned to BSSID <bssid> (5785 MHz).
  - Test request "17*23" answered "391" in 0.16 s.

## F01 — Final-settings check and 24 h soak (2026-10-23, run dsv4-t2-20261023T172856Z-26506)
- **4K decode check** [measured]: after one warm-up, `ctxbench.py 4096 512` ×3 gave 26.98, 26.89 and 26.83 tok/s. Median **26.89 tok/s**, against 26.93 in E07.8 (−0.15 %, inside the run-to-run spread). Prefill 2,239–2,249 tok/s (E07.8: 2,227–2,234). The FlashInfer #4732 fix, the guard change and the watchdogs did not change speed. Data `data/F01/4k-baseline.jsonl`.
- **Soak**: `tools/soak.sh` started 10:41 local; one sample every 5 min for 24 h, written to `data/F01/soak-<run>.log`. It exits on the first anomaly. Checks: API /health; both containers running; no ALERT on either node; memory PSI ≤ 10 and MemAvailable ≥ 6 GiB on both; no D-state except fstrim; peerwatch and leaderwatch alive; leader WiFi BSSID; no new hung-task, mt7925, NVRM or Xid kernel lines.
- **Soak restart, 11:25 local**: the first soak stopped at 11:25:17 on `D=1`, but the follow-up listing found no D-state process. It was a transient I/O wait, not a stall; the samples from 10:40 to 11:25 were otherwise clean. The check now counts a PID only if it is still in D-state 15 s later, and the 24 h window restarts from this point.

### F01 — 2026-10-23 14:52 soak monitor detached [measured]
- The user is leaving and their laptop goes offline, so the soak monitor no longer runs as a Claude-session background task. It now runs detached on the leader: `setsid nohup tools/soak.sh dsv4-t2-20261023T172856Z-26506 21` (PID 107446, own session).
- The samples from 11:25:34 to 14:50:52 were all clean. The new monitor started at 14:52:35 and its first sample was clean. It ends about 11:52 on 2026-10-24, covering 24 h 27 min in total with a gap of about 2 min.
- On an anomaly it writes `ANOMALY:` to `data/F01/soak-<run>.log` and exits. It never stops or changes the server.

### F01 — 2026-10-23 14:55 inference probe added [measured]
- The soak only checks /health, so a separate detached probe now exercises generation: `tools/infer-probe.py <run> 20.9 1800` (PID 108380). Every 30 min it sends one fixed short prompt with 128 new tokens, ignore_eos and temperature 0. Each result is written to `data/F01/probe-<run>.jsonl`.
- The probe is read-only and logs errors without stopping. The rate it reports is end-to-end (including prefill), so it reads slightly below pure decode.
- First probe at 14:55:50: ok, 128 tokens in 5.05 s, 25.33 tok/s end-to-end. This is consistent with the 26.89 tok/s 4K decode baseline.

### I03 — 2026-10-23 19:33 worker power-off; soak F01 ended by an external event
- **[measured]** The worker (gx10, ASUS) journal shows `systemd-logind: Power key pressed short.` → `Powering off...` at 19:33:35 and an orderly systemd power-off at 19:33:46. The next boot was at 19:34:27.
  - The user reports that "it crashed", then they turned it on.
  - Just before the press, the worker looked healthy:
    - soak sample at 19:33:13: health 200, both containers running, PSI 0, D=0, no kernel lines;
    - inference probe at 19:25:50: 25.75 tok/s;
    - the previous boot shows no Xid, hung-task or panic lines;
    - pstore is empty.
  - **[inferred]** The machine had not kernel-crashed. Whatever looked like a crash, the power-off itself came from the short power-button press.
  - **[hypothesis]** The worker's WiFi (wlP9s9) had been disconnected since 10:24:13 (`need-auth -> failed (no-secrets)`), so the worker was unreachable over WiFi/Tailscale all afternoon. Serving was unaffected because it uses CX7. This, or a blank or slept desktop, may have looked like a crash.
- **[measured]** The watchdogs behaved as designed:
  - peerwatch: worker unreachable from 19:34; `ACTION: worker container not running (exited 137)` at 19:34:36; dsv4-abort stopped both sides (exit 0); ALERTs latched on both nodes.
  - soak: `ANOMALY: API /health=000` at 19:38:14, then exit.
  - The inference probe was stopped by hand at 19:38. Its 10 probes from 14:55 to 19:25 were all ok, at 25.33–25.79 tok/s.
- **F01 result:** 8 h 08 min clean (11:25:34–19:33:13, with a 2 min gap at 14:50–14:52). That is not the full 24 h. The interruption was external, not a server fault.
- Cleanup: leader `gb10-reclaim` at 19:4x took MemFree to 118.8 GiB. The worker had a fresh boot with 117 GiB free.
- To resume: a human clears the ALERTs on both nodes and relaunches; then a fresh 24 h soak.

#### I03 addendum — full investigation (2026-10-23 19:5x) [measured unless tagged]
- The user's account is that the model crashed. Every source checked shows the stack healthy up to the button press:
  - **Worker guard heartbeat** at 19:33:34.31, 1.2 s before `Power key pressed short` (19:33:35): status ok, PSI 0/0, no D-state, MemAvailable 24.6 GiB.
  - **Worker vLLM:** 0 error, exception, traceback or timeout lines in the whole run (17:31–19:33). Its first line after warmup is the shutdown, `Parent process exited`, at 19:33:36, 1 s after the press. Exit 137 came from the shutdown SIGKILL; OOMKilled=false.
  - **Leader vLLM:**
    - every request returned 200: 24 POSTs and 118 GETs from localhost, plus 3,226 /health probes from the worker's leaderwatch;
    - there were no external clients, so the model was not in use when the press happened;
    - the last completion was at 19:25:55, then the server was idle;
    - the first non-routine line is the peerwatch-triggered shutdown at 19:34:37.
  - **Worker journal 17:00–19:33:35:** no OOM, kills, segfaults, NVRM/Xid, GPU, display or gnome lines. The only kernel lines are apparmor denials of a snap firmware-notifier at 18:00.
  - **Worker sar:** CPU 99.2 % idle and about 24.4 GiB free memory, flat at 19:10, 19:20 and 19:30.
  - **Leader kernel:** CX7 link down at 19:33:47, which is the worker power-off. Nothing before that.
- **[inferred]** The model and the worker did not crash. The outage was the short power-button press, which systemd-logind handles as a power-off by default.
- **[inferred]** The worker had no internet since 10:24:13 (WiFi `no-secrets`; ubuntupro at 18:51: `Temporary failure in name resolution`), so Velvet saw it offline over Tailscale for about 9 h. That is a likely reason it looked crashed. It came back online at 19:34:41 after the reboot.
- The earlier real failures (I01: leader mt7925 WiFi deadlock; I02: boot-time memory wedge) are different mechanisms and are unaffected by this.
- Prevention options (root; for the user to decide):
  1. A wired network cable, or the WiFi secret stored system-wide, so the worker does not drop off Tailscale.
  2. Optionally `HandlePowerKey=ignore` (or `suspend`) in logind.conf on both nodes, so a short press cannot take down a serving run.

#### I03 — worker WiFi fix staged (power-button change declined by the user)
- **[measured]** The worker's WiFi profile already stores the PSK system-wide (psk-flags=0, no user permissions). The 10:24 drop was a 4-way handshake timeout (`CTRL-EVENT-DISCONNECTED reason=15`, 6 GHz at 6775 MHz, <bssid>). NetworkManager treated it as a bad key (`asking for new key` → `no-secrets`) and stopped autoconnecting.
- Staged `staged/apply-worker-wifi-keepalive.sh` (md5 b6ca08b9…, copied to gx10:~/). It installs a root systemd timer that runs every 5 min (first run 5 min after boot) and does `nmcli connection up "<home WiFi SSID>"` only when wlP9s9 is not connected. It also sets autoconnect-retries to 0 (unlimited). It touches WiFi only. The user runs it.
- **[hypothesis]** A risk to watch: reconnect attempts exercise mt7925, the driver behind the I01 deadlock on the leader. The timer only acts while the link is already down. A wired cable remains the stronger fix.

#### I03 — worker WiFi keepalive applied (2026-10-24 ~11:03) [measured]
- The user ran the staged script on gx10. Results: `wifi-keepalive.timer` active, first run 11:03:27 and every 5 min after; autoconnect-retries=0; wlP9s9 connected. There are no wifi-keepalive journal entries yet because the link was up, so the timer has had nothing to do.

### 2026-10-24 — Relaunch after I03; orphaned worker from an interrupted start [measured unless tagged]
- **Run `dsv4-t2-20261024T175931Z-180783`:**
  - The user started it while both ALERTs were still latched, then pressed Ctrl+C in the launcher.
  - It had reached `post-load reclaim done on both nodes` at 11:03:55.
  - The leader container got a vLLM `shutdown triggered` at 11:05:04 and exited 0.
  - The worker container `f59e485cf3c7` kept running, holding 89,852 MiB on the GPU, until the next launch's preflight stopped it at 11:11:29 (the user answered y).
- **[hypothesis]** Ctrl+C sends SIGINT to the whole foreground process group. `on_signal` → `latch_abort` runs `dsv4-abort.sh` in that same group, so the abort is interrupted too: the leader stop completed, but the worker stop (over ssh) did not. Not yet proven.
  - Candidate fix, not applied: ignore INT/TERM inside `on_signal` while the abort runs, or start the abort with `setsid`.
  - Mitigations already in place: leaderwatch is only started after readiness, so it did not cover this case; the next launch's preflight caught the orphan.
- The user cleared the ALERTs on both nodes. Run `dsv4-t2-20261024T181019Z-188432` started at 11:10:19 and is booting.

### F02 — 24 h soak, second attempt (run dsv4-t2-20261024T181019Z-188432) [measured]
- The run was ready by about 11:14 on 2026-10-24. peerwatch (PID 197344) and leaderwatch (worker PID 71066) were alive.
- 4K check: `ctxbench.py 4096 512` gave decode **26.87 tok/s** and prefill 2,153 tok/s with TTFT 1.8 s. This was the first request after boot, with no warm-up. It matches F01's 26.89.
- Soak (`tools/soak.sh <run> 24`, PID 197837) and inference probe (`tools/infer-probe.py <run> 24 1800`, PID 197838) both run detached, with `setsid nohup`. They started at 11:16:36 and run to about 11:16 on 2026-10-25.
- First samples were clean. The first probe returned 128 tokens at 25.33 tok/s end-to-end.
- Output files: `data/F01/soak-<run>.log` and `data/F01/probe-<run>.jsonl`.

#### Correction (2026-10-24, same day) — the orphan was not caused by Ctrl+C [measured]
- The Ctrl+C hypothesis above is **wrong**.
  - `~/.cache/dsv4-t2/abort/dsv4-t2-20261024T175931Z-180783/` shows the abort began at 11:04:01 with reason `startup guard/readiness failure`. That was the launcher refusing because the ALERTs were still latched.
  - It got leader=stopped and worker=`unknown`: `worker.inspect.rc`=137 with empty output.
- Timeline from the worker sshd log: latch at 11:04:01; cancel-owned at 11:04:02; worker `docker inspect` ssh accepted at 11:04:32, then killed by `timeout --kill-after=2 30` at about 11:05:04.
  - With an unknown worker record, dsv4-abort.sh deliberately stops nothing on the worker (it never stops what it cannot identify). That left container f59e485cf3c7 running.
- **Why the remote `docker inspect` took more than 30 s: not proven.**
  - Worker guard at 11:05:37: ok, MemAvailable 24.4 GiB, PSI 0, no D-state.
  - sar at 11:10: load 0.06, 0 blocked.
  - There are no dockerd journal entries.
- Staged fix (not applied): `staged/apply-abort-retry.sh`. It retries the worker inspect up to 3 times when the result is neither success nor Docker's not-found. It leaves the never-stop-unknown rule unchanged.

### 2026-10-24 — Prep work during the F02 soak (nothing touched the running server)
- **`tools/final-bench.sh [label]`** (new): one command for the final benchmark.
  - Sequence: 4K warm-up (discarded), 4K ×3, 64K ×2, 256K ×1, then 1M ×1 at target 1,040,000.
  - Each request runs through `run-guarded.sh` with ctxbench 256 new tokens, the same method as the scoreboard. It stops on a watchdog abort or a missing result.
  - It records run ID, image, vLLM args, mounts and patch md5s in `config.txt`, and writes a median table plus `summary.json` to `data/FINAL/<ts>/`.
  - It is read-only towards the server. The syntax and the summary logic were tested on synthetic results; it has not been run against the server.
- **E16 port lost:** the old scratchpad was wiped by the 2026-10-22 leader reboot, and no copy exists on either node. It is being redone in `scratchpad/upsplit/` from the image's files. Only `docker create`/`cp` is used; no container runs.
- **`staged/apply-abort-retry.sh`:** see the correction above. Applied and diffed on a scratch copy only.

#### Record fix — fstrim guard exception was applied (2026-10-23 10:27) [measured]
- The user ran `staged/apply-guard-fstrim.sh` on 2026-10-23. Evidence:
  - backup `dsv4-t2-guard.py.bak-20261023T102745`;
  - `D_STATE_IGNORE = frozenset({"fstrim"})` at line 32 of the leader guard;
  - the exception is also present in the worker's `~/.cache/dsv4-t2/guard.py` and `~/dsv4-t2-guard.py`.
- Earlier entries left this as "staged".
- Also confirmed from the running leader's environment: NCCL debug logging is still on (`NCCL_DEBUG=INFO`, subsystems INIT,NET,COLL).

### 2026-10-24 — Final report draft
- `reports/DSV4 final report (draft).md` was written from this log. Benchmark, E16 and F02 values are TBD. It was corrected for the fstrim status and for the orphan cause.

### 2026-10-24 11:26 — Live WiFi roam with a subnet change during serving (F02) [measured]
- The leader roamed despite the profile's BSSID pin (`802-11-wireless.bssid` is still <bssid>).
  - Kernel: `disconnect from AP <bssid> for new auth to <bssid>` at 11:26:08 (5745 MHz).
  - The DHCP address changed from 10.0.0.239 to 192.168.86.215, a different subnet. [inferred] The same SSID is served by two different routers.
- No mt7925 or hung-task kernel lines followed, and rtnl was not stuck.
- Serving was unaffected: the soak at 11:26:38 showed health 200, both containers running, no alerts, PSI 0, and the watchdogs alive.
- **This is the first observed live roam with a subnet change while serving.** It confirms E09 (vLLM control plane pinned to CX7) and closes the G5 caveat.
- **[inferred]** The BSSID pin does not stop supplicant-initiated roaming, so the I01 mitigation is weaker than recorded. Leaderwatch still covers the orphan case.

### E16 — Port re-created (2026-10-24) · PORTED, CPU-tested, not run on GPU
Now kept in persistent storage: `/srv/dsv4/run/patches/e16-upstream-rowshard/`. It contains `PORT.md`, `port-combined.diff`, `tree/` (git: base a9298c1 → #54951 23eeda9 → #61647 694f448), `tests/` and `upstream/`. It is no longer in /tmp.
- **[measured]** Base files:
  - the image's vllm is at `/usr/local/lib/python3.12/dist-packages/vllm`, commit 46638857fdbb30e0c232c9e8f9cb1ff6d6f545c3;
  - the image's three files are byte-identical to upstream at that commit;
  - the image's `sparse_attn_indexer.py` is byte-identical to `patches/dsv4-sparse-attn-indexer.orig.py`.
  - The port is on the image original, not on our key-split file.
- **Diff:** +185/−17 across three files: `config/attention.py` +5/−1, `sparse_attn_indexer.py` +107/−13, `indexer.py` +73/−3.
  - Of 19 hunks, 7 were hand-ported. #54951's 9 GLM-only hunks (`models/glm5next`, absent at our base) were skipped.
  - New functions, classes and fields are AST-identical to upstream at 24f632ca. The earlier lost port was +186/−17, and the one-line difference is unexplained.
- **Tests:**
  - `py_compile` OK.
  - CPU simulation driving the real `PrefillRowShard` class: 400/400 match at each of TP 2, 3 and 4. 4 deliberately broken variants all fail.
  - Host has no torch or numpy, so the balancing function was transcribed into plain Python.
  - The upstream GPU test was ported (`tests/test_indexer_tp_row_shard.py`) but not run.
- **Engagement, verified against the code:**
  - CUDA, TP > 1, DCP = 1, no PCP, PyNCCL on, no NCCL symm-mem, no batch-invariant mode, and mixed CUDA-graph mode not FULL. Ours is FULL_AND_PIECEWISE, which is allowed.
  - Total prefill rows in the step must be ≥ max(`indexer_tp_shard_min_rows`, TP).
  - **[inferred]** With 8,192-token batches and min_rows 8192, it engages only on all-prefill steps. That matches our single-request long prefill.
  - The profile run reserves an extra 2 × rows × width × 4 B when the config gate passes.
- **Deployment:**
  - Mount all three ported files on both nodes, with `DSV4_IDX_SPLIT=0`. Our key-split file mounts at the same path, so the two are mutually exclusive.
  - Add `--attention-config '{"indexer_tp_shard_min_rows": 8192}'`.
  - The launcher needs a mode switch for this; not written yet.
- **Next, after F02:** run the upstream GPU test in a throwaway container with the server down, then the serving A/B at 64K, 256K and 1M against our key split (1M reference 819.2 s, E15).

### 2026-10-24 — Launcher switches, E16 test tooling, GEMV accuracy tool (during F02; running server untouched)
Backups of the launchers are `*.bak-20261024T114923` (node-launch.sh, launch-dsv4.sh, start-dsv4-default.sh). The changes take effect at the next start only.

- **Indexer mode switch** (`node-launch.sh`): `DSV4_IDX_MODE=split|rowshard|off`.
  - The default is unchanged: `split`, mounting the same file (md5 ffcdc4a0…).
  - Legacy `DSV4_IDX_SPLIT=0` with no mode means `off`.
  - `rowshard` mounts `patches/dsv4-rowshard-{sparse-attn-indexer,mla-indexer,config-attention}.py` (md5 81456b6a / 98276bb8 / 92d09a11, copied from the E16 tree) and adds `--attention-config '{"indexer_tp_shard_min_rows": N}'`, with N from `DSV4_ROWSHARD_MIN_ROWS` (default 8192).
  - Each node prints `node-launch: indexer mode=… files: <md5s>`. `launch-dsv4.sh` now copies the rowshard files to the worker, passes both variables, and **aborts the start if the leader's and worker's indexer lines differ** (mismatched collectives would hang NCCL).
  - Tested in isolation for all modes, legacy settings and invalid values. A real launch has not been run.
- **Diagnostics switch** (`start-dsv4-default.sh`): `DSV4_DIAG=0|1`, previously hard-coded to 1. The default stays 1 until the overhead is measured (4K A/B planned). The start banner now prints the indexer mode and the diagnostics setting.
- **E16 unit tests [measured]:** upstream's `test_indexer_tp_row_shard.py`, ported, run on the ported files in a throwaway container from the serving image (`--network none`, no GPU): **12 passed** in 14.8 s.
  - The tests are CPU-only, using a fake TP group.
  - The `--memory 4g` cap was ignored by this kernel ("does not support memory limit"); leader MemAvailable stayed about 21 GiB.
  - This replaces the planned "GPU test with the server down".
- **`tools/e16-ab.sh [ctx…]`:**
  - It detects the running indexer mode from the leader's mounts and refuses if the worker's indexer mounts differ.
  - Then it runs `e12b_client.py` at 64K ×2, 256K and 1M (target 1,036,288) under the run-guarded watchdog rules, writing to `data/E16/<ts>-<mode>/`.
  - Mode detection was tested against the running server (split, mounts match). No requests have been sent.
  - **[measured from code]** The ported row-sharding emits no log line when it engages, so engagement must be shown by TTFT or the profiler.
- **`tools/gemv-acc.py`:** run / compare. Fixed prompts (40 arithmetic, 12 facts, 2 open-ended), greedy, 128 tokens, top-5 logprobs.
  - Scores: exact-answer accuracy, token identity, first divergence, and mean |Δlogprob| on the shared prefix.
  - Two passes on one boot give the noise floor. The patch-on run on the current boot started 2026-10-24 about 11:55.

#### GEMV accuracy, patch-on half (run 188432, 2026-10-24 11:53) [measured]
- `gemv-acc.py run patch-on 2` → `data/GEMV/patch-on-20261024T115338.json`.
- Accuracy was 41/52 on both passes: 12/12 facts and 29/40 arithmetic. All 11 misses are multi-digit products answered without thinking; the errors are close-but-wrong numbers.
- **Same-boot noise floor:** the two passes were token-identical on 54/54 prompts, with mean |Δlogprob| 0.00000. Greedy decode is fully deterministic within one boot.
- The run took about 2 min, interleaved with the soak; the soak stayed clean.
- Next: restart with `DSV4_PATCH=0`, run `gemv-acc.py run patch-off 2`, then compare. Because E12b showed cross-boot divergence with an unchanged config, a cross-boot "patch-on again" pass would be needed to separate the patch effect from boot-to-boot noise.

### F02 soak status check, 2026-10-24 19:31
- [measured] soak.sh exited at 12:11:42 with ANOMALY "ALERT present (leader=2 worker=0)", about 55 min into the run. The leader ALERT (global + run) was written at 12:09:10 with reason `D-state>10s` by guard 188460 (current run). The flagged PID was 26636.
- [measured] PID 26636 is the leader guard from the *previous* run dsv4-t2-20261023T172856Z-26506. It started Oct 23 10:30 and is still alive (state S, current.json updated 19:31). Its run's containers were replaced at 11:10, but it never exited. Its own last snapshot (11:03:54) is the residual_growth+psi_stall alert from the refused start.
- [measured] Serving was not affected. Health is 200, both containers have been up for 8 h, and the worker WiFi is connected. infer-probe has run 17/17 probes OK since 11:16. Sixteen ran at about 26 tok/s; one, at 12:16:36, was slow (14.8 s, 8.7 tok/s, cause not identified).
- [inferred] The alert is a false positive from a leaked guard process, not a model or kernel fault. Kernel log 12:00–12:15: no entries. What put the old guard into D-state for >10 s is unknown.
- [hypothesis] The launcher/abort path does not stop the old run's guard when a new run replaces it. This needs a fix (stop guards whose run-id ≠ current run) before handover. Guard edits must be staged for the user.
- Consequence: the F02 soak monitor covered only 55 min. The 24 h evidence so far is the probe series (8 h, 17/17 OK). Restarting the soak needs a human to clear the alert and to stop PID 26636.

### Stale guard prevention, 2026-10-24 ~19:50
- [measured] Root path: start-dsv4-default.sh stops guards only for its *own* run id (stop_guards), and `launch-dsv4.sh down` only for the run being brought down. The 10-23 run was never brought down: the 10-24 preflight stopped its containers directly. The preflight excludes guard processes from the blocker list by design, so the old leader guard survived. The worker's old guard was gone because the worker rebooted on 10-23.
- Staged, not applied: `staged/apply-retire-stale-watchers.sh` (no sudo) inserts `staged/retire-stale-watchers.block` right after the blocker preflight. That is the point where no DSV4 container runs on either node. It TERMs every `guard.py run` / `dsv4-leaderwatch.sh` process on both nodes whose --run-id differs from the new run, waits up to 10 s, and fails the start if any remain. Observers are not touched; they carry a deadline.
- [measured] Tested on a scratch copy with fake processes: old guard and leaderwatch stopped, current-run process kept, no-op when nothing is stale, fail-closed when a process ignores TERM; real guards untouched. The apply script was tested on a copy: inserts 27 lines, idempotent, `bash -n` OK.
- Applied: tools/soak.sh (backup soak.sh.bak-*) now counts guards from other runs (`stale_guards=`) and flags them as an ANOMALY on the first tick. Against the current state it reports 1 (PID 26636).

### F02 soak restarted, 2026-10-24 20:15
- [measured] The user stopped the stale guard 26636, cleared the alerts on both nodes and applied apply-retire-stale-watchers.sh (start-dsv4-default.sh has the block; `bash -n` OK). Running now: only this run's guards (leader 188460, worker 45145), peerwatch 197344 and leaderwatch 71066.
- The earlier F02 files were kept as `soak-<run>.part1.log` (11:16–12:11) and `probe-<run>.part1.jsonl` (17 probes, all OK).
- [measured] soak.sh (PID 444181) and infer-probe.py (PID 444182) were restarted detached for 24 h; they end about 20:15 on 2026-10-25. First tick all clear, stale_guards=0; first probe OK at 25.97 tok/s. One tick showed peerwatch=2; only one peerwatch process exists, so this was most likely a transient child process being counted.

### F02 status, 2026-10-25 ~11:00
- [measured] Soak part 2 ran 2026-10-24 20:15 → 2026-10-25 09:47:32: 162 clean ticks (13.5 h), then `ANOMALY: D-state processes:` with an empty list. One PID was in D for the 15 s recheck but was gone when the message was built, so its name was not recorded. Guard alerts: none on either node. Kernel log 09:40–09:55: only a WiFi reassociation at 09:40:03 to the pinned BSSID. Kept as `soak-<run>.part2.log`.
- [measured] Other findings in part 2:
  - 23 ticks (00:51–09:37) on BSSID <bssid> instead of the pinned <bssid>, with no effect on serving. This is the BSSID pin not holding again.
  - 8 ticks showed peerwatch=2; only one peerwatch process exists.
- [measured] infer-probe: 30/30 OK, 25.91–26.21 tok/s, still running until about 20:15. Containers up 24 h.
- [inferred] The anomaly was a short I/O wait, not a fault. The guard (10 s D-state rule, 2 s sampling) did not alert.
- Change to tools/soak.sh (backup soak.sh.bak-*): D-state is now fatal only if the same PID is in D at 0, 15 and 45 s. Names and wchan come from the samples themselves. A 15–45 s D is logged as `note:`. Tested with stubbed samples (persistent → anomaly, transient → note, none → clear).
- Soak part 3 started at about 11:00 for 9 h, to end with the probe at about 20:00–20:15. F02 coverage: 20:15–09:47 and 11:00–20:00 by soak, the full 24 h by probe.

### Local git repo, 2026-10-25 ~11:20
- [measured] /srv/dsv4/run is now a local git repo (`git init --shared=group`, branch main, no remote). Author: the user account (e-mail redacted) (repo-local config). First commit a6c6e31 "DSV4 serving state at F02 soak": 77 files.
- Not tracked (.gitignore): data/, *.bak-*, __pycache__, patches/e16-upstream-rowshard/image/ (extracted from the image), patches/fi4732/build/ (the runtime .so is tracked). The nested E16 tree repo is kept as `tree.bundle` (verified).
- reports/ holds copies of the two reports. `tools/commit-snapshot.sh "msg"` refreshes them from ~/reports and commits.
- A scan for secrets found only sudoers/NOPASSWD rule text and comments, no credentials. /srv/dsv4/live and the other /srv/dsv4 directories are untouched.

### Documentation pass, 2026-10-25 ~12:00
- New: README.md (overview, results, quick start, API, configuration, architecture, safety model, layout, benchmarking, known issues, upstream status), docs/operations.md (runbook), docs/patches.md (each patch: problem, change, result, validation, md5s).
- Comment- and docstring-only changes, checked by `bash -n` and by an identical non-comment diff (bash) or an identical AST (Python): start-dsv4-default.sh, launch-dsv4.sh, cx7-nccl-env.sh, node-prep.sh, tools/idle-probe.sh, idle-sampler.sh, st.sh, ctxbench.py, thermsum.py.
- [measured] Bug fixed: tools/run-guarded.sh never assigned the worker PSI (`wp`), so its watchdog checked only the worker's MemAvailable, not its memory pressure. Every earlier run-guarded benchmark had that gap; none of them reported high worker PSI by other means. The fix was tested against the live worker (wa=21 wp=0).
- Documented, not changed: node-prep.sh still runs `nvidia-smi -lgc 0,2100`, which contradicts D8 (clocks uncapped).
- Deliberately not touched:
  - patch files, because results identify them by md5;
  - dsv4-t2-guard.py, dsv4-abort.sh and allocator-observer.sh, because they are safety scripts;
  - soak.sh, dsv4-peerwatch.sh and infer-probe.py, because they are running now.

### Documentation policy for the research write-up, 2026-10-25
- User instruction: keep complete, continuous logs and documentation of all work (objectives, changes, tests, results, failures, incidents). A research-style report will be written from them after all work is done.
- Each entry should therefore state:
  - the run ID and data path;
  - n, and whether the comparison is same-boot or cross-boot;
  - any confounds;
  - the evidence tag.
- Raw data in data/ is kept, and each result is committed (tools/commit-snapshot.sh).
- Gaps to close before the write-up:
  1. final benchmark on one frozen configuration (final-bench.sh);
  2. repeated or same-boot A/Bs for the main gains (async, GEMV, clocks, split indexer) to give error bars;
  3. E16 row sharding vs split;
  4. GEMV accuracy, patch off vs on;
  5. NCCL diagnostics overhead (DSV4_DIAG=0 vs 1);
  6. one consolidated, dated hardware/software table.

### Off-site backup and final benchmark start, 2026-10-25 13:57
- [measured] Off-site copy is on the worker at gx10:~/dsv4-backup/:
  - git bundle of the repo, all commits to 932a3c8;
  - reports tarball;
  - data/ tarball (59 MB).
  SHA256SUMS verified on gx10, and the bundle clones back. gx10 disk is at 90 % (91 GB free).
- Final benchmark started on the F02 boot (run dsv4-t2-20261024T181019Z-188432, up since 2026-10-24 11:12): tools/final-bench.sh f02-boot → data/FINAL/20261025T135749-f02-boot/. It now uses the fixed run-guarded.sh, which also checks worker PSI.
  - The soak and probe were still running, so a probe may overlap one request; final-bench logged the warning.
  - Chained after it: gemv-acc.py run patch-on-26h 1, a same-boot pass 26 h after the 2026-10-24 11:52 patch-on baseline (2 passes), to check for drift with uptime.
- [measured] First results: warm-up 27.23 tok/s; 4k-1 27.32 tok/s decode, TTFT 1.7 s, 2,228 tok/s prefill. That is above F01's 26.89; a reason will be considered once all repeats are in.

### Final benchmark on the F02 boot, 2026-10-25 13:57–14:17 [measured]
- **Setup:**
  - run dsv4-t2-20261024T181019Z-188432, up 26 h;
  - default configuration: 8192 chunks, KV 11274289152 bytes, async, split indexer, GEMV patch, FI4732, DSV4_DIAG=1;
  - `tools/final-bench.sh f02-boot` (ctxbench.py, 256 new tokens, ignore_eos, thinking off), each request under run-guarded.sh with the worker-PSI fix;
  - data `data/FINAL/20261025T135749-f02-boot/`, with config.txt recording the args, mounts and md5s.

| ctx | n | prompt tok | TTFT s | prefill tok/s | decode tok/s |
|---|---|---|---|---|---|
| 4K | 3 | 3,824 | 1.7 (all 3) | 2,228 (2,224–2,231) | **27.20** (27.12–27.32) |
| 64K | 2 | 65,824 | 29.2 / 29.3 | 2,251 | **26.61** (26.57, 26.65) |
| 256K | 1 | 263,518 | 137.3 | 1,919 | 26.15 |
| 1M | 1 | 1,045,929 | **866.0** | 1,208 | 25.12 |

- Warm-up (discarded): 27.23 tok/s. No watchdog trips. Minimum MemAvailable 16 GiB on the leader (during 1M) and 20 GiB on the worker. Memory PSI 0 throughout on both nodes. No soak anomaly during the benchmark.
- Probe overlap: the 14:15:20 infer-probe request arrived during the 1M request. With max-num-seqs 1 it queued, finishing at 14:17:15 (114.9 s, logged as 1.11 tok/s), so it did not run concurrently with any measurement. [inferred] It did not affect the results. The low probe figure is queueing, not a fault.
- **Comparisons with the same client (ctxbench.py via run-guarded.sh), across boots:**
  - 4K decode: 27.20 vs F01 26.89 (+1.2 %) and E07.8 26.93 (+1.0 %).
  - 64K: TTFT 29.2 vs E10 29.8 s; decode 26.61 vs 26.34.
  - 256K: TTFT 137.3 s vs E13 143.9 s (split off) = −4.6 %.
  - 1M:
    - TTFT 866.0 s for 1,045,929 tokens vs E10 1,010.1 s for 1,035,910 tokens (split off) = −14.3 % in time and +17.7 % in prefill rate (1,208 vs 1,026 tok/s);
    - vs E06 1,113.3 s = −22.2 %;
    - decode 25.12 vs E10 25.07.
- **Open discrepancy:** 1M TTFT 866.0 s is 6.4 % above E12b (813.7 s) and 5.7 % above E15 (819.2 s). Those used e12b_client.py, a different prompt and 1,036,267 tokens.
  - [inferred] The 1 % extra tokens explains about 16 s at most (E11 chunk model: about 13 s per extra chunk at 1M prefix), which leaves about 35 s unexplained.
  - [hypothesis] Candidates: the client/prompt difference, leader thermal state after 26 h, or cross-boot variance. A same-boot e12b_client 1M run would separate them.
- Thermal logging (tools/thermlog.sh) is **not running**. The last file is spark-61dd-20261022.csv; it presumably stopped with the I01 leader power-off on 2026-10-22 and was never restarted. So there is no thermal data for F01, F02 or this benchmark. Velvet's D8 condition (watch throttling with clocks uncapped) has not been met since 2026-10-22.
- **GEMV drift check:** `gemv-acc.py run patch-on-26h 1` (14:17), compared with the 2026-10-24 11:52 patch-on run on the same boot:
  - accuracy 41/52 in all 3 passes;
  - greedy tokens identical 54/54;
  - mean |Δlogprob| 0.00000.
  [measured] Greedy output is bit-stable within a boot over 26 h of uptime. Data: `data/GEMV/patch-on-26h-20261025T141747.json`.

### F02 status check, 2026-10-25 18:13 [measured]
- Health 200; both containers up 31 h; no ALERT on either node; worker WiFi connected.
- Soak part 3 is clean through 18:12: no anomaly and no D-state notes, peerwatch=1, leaderwatch=1, stale_guards=0, leader on the pinned BSSID.
- infer-probe 44/44 OK since 2026-10-24 20:15; latest 17:45 at 25.98 tok/s.
- No kernel warnings since 14:17.

### F02 result: 24 h+ stability soak, 2026-10-24 11:10 → 2026-10-25 20:15 [measured]
- **Run:** dsv4-t2-20261024T181019Z-188432, default configuration, one boot. At 22:11 on 2026-10-25 the containers had been up 35 h, health was 200 and neither node had an ALERT.
- **Soak monitor** (tools/soak.sh, 5-min ticks), 283 ticks over 23.5 h:

| Part | Window | Ticks | Ended by |
|---|---|---|---|
| 1 | 10-24 11:16–12:11 | 12 | ANOMALY: leader ALERT from a leaked guard of the previous run (monitoring false positive; fix applied) |
| 2 | 10-24 20:15 – 10-25 09:47 | 163 | ANOMALY: one 15 s D-state with an empty list (monitor too strict; rule changed to 45 s) |
| 3 | 10-25 10:56–19:57 | 108 | **COMPLETE: 9 h with no anomaly** |

  - Across all ticks: health 200 and both containers running in every tick; memory PSI ≤ 0.26; minimum MemAvailable 17 GiB leader / 21 GiB worker; no kernel hung-task, mt7925, NVRM or Xid lines; peerwatch and leaderwatch present throughout.
  - Leader BSSID: off the pinned router in 49 of 283 ticks, with no effect on serving.
  - peerwatch counted 2 in 10 ticks, a transient count; one process.
- **Inference probe** (tools/infer-probe.py, 30-min interval, 128 greedy tokens): **66/66 OK** from 10-24 11:16 to 10-25 19:45, with one 29-min gap at the 20:15 restart. Median 26.02 tok/s end-to-end (25.91–26.21 excluding two outliers):
  - 10-24 12:16, 8.67 tok/s, cause unknown;
  - 10-25 14:15, 1.11 tok/s, queued behind the final benchmark's 1M request.
- **Load during the soak:** the final benchmark (4K–1M, 13:57–14:17), the GEMV pass and any Velvet traffic (not measured).
- **Verdict:**
  - [measured] The model served without interruption for the whole window (35 h of uptime at the time of writing). No serving fault, memory distress or kernel error was recorded.
  - [inferred] Both monitor stops were monitoring artefacts, not model or host faults. Each has been fixed: stale-watcher retirement in the launcher, and the 45 s D-state rule in soak.sh.
  - Caveat for the write-up: the monitor itself covered 23.5 h of the 32.7 h span and the longest unbroken monitor window is 13.5 h (part 2). The probe series covers the full 24 h.

## R01: restart test series, 2026-10-25 (night)
**Plan, one change per boot; the user starts each boot:**
1. DSV4_PATCH=0, for GEMV accuracy and speed;
2. DSV4_IDX_MODE=rowshard, for E16;
3. DSV4_DIAG=0, for the NCCL diagnostics overhead;
4. defaults.

Every boot also gets `tools/boot-4k.sh <label>` (new: warm-up + 4K ×3 via run-guarded.sh → data/RESTART/<ts>-<label>/). That gives n=3 within each boot and a cross-boot spread for the defaults (F02 boot vs boot 4).

### R01.0: baseline on the F02 boot before the first restart, 2026-10-25 22:3x [measured]
- `boot-4k.sh defaults-f02-boot` on run dsv4-t2-20261024T181019Z-188432 (defaults; env NCCL_DEBUG=INFO, TORCH_NCCL_DESYNC_DEBUG=1).
- Decode median **27.26 tok/s** (27.14–27.31), TTFT 1.7 s; warm-up 27.38. This agrees with the FINAL 4K (27.20, 27.12–27.32) taken 8.5 h earlier on the same boot.

### R01.1 attempt 1: start refused, 2026-10-25 22:40 [measured]
- `launch-dsv4.sh down` stopped both containers (leader=stopped worker=stopped; guards/observers left 0/0). Reclaim left MemAvailable at 117 GiB on the leader and 118 GiB on the worker.
- `DSV4_PATCH=0 start-dsv4-default.sh` was refused: "dsv4-t2-guard: sticky ALERT exists; clear it explicitly first". The ALERT on both nodes reads `launch-dsv4 down`, because down runs dsv4-abort.sh and the abort latches an alert by design. My stop instructions (README, docs/operations.md) had left out the clear step. Corrected: both docs now say to clear both nodes after `down`.
- The operator then pasted old terminal scrollback into the shell. Every line failed as "command not found" or a syntax error. Checked afterwards: no DSV4 container running on either node, no guard, watcher or observer processes, and leader MemFree 118 GiB. Nothing changed.

### R01.1 attempt 2: start failed, 2026-10-25 22:44–22:46 [measured]
- Run dsv4-t2-20261026T054416Z-682750 (DSV4_PATCH=0). Alerts were cleared first. Guards started on both nodes at 22:44:35; the blocker preflight found nothing (blockers.txt empty).
- At 22:45:24 the launcher failed and ran the coordinated abort, reason "startup guard/readiness failure" (the generic reason for any fail). No container had started. The specific fail message is only in the operator's terminal; requested.
- Abort record: leader inspect rc 0, matching the old stopped container ead9f8eb… of run 188432, status unknown; **worker inspect rc 137**, the 30 s timeout, status unknown. That is the same symptom as 2026-10-24 11:04, though harmless here because nothing was running. After the abort, both nodes were clean: no guards, observers or containers.
- [measured] The worker's WiFi roamed at **22:45:16**, 8 s before the failure: <bssid> → <bssid> on 6 GHz, DHCP renewed at 10.0.0.106 by 22:45:17. Worker journal: SSH logins from 192.168.200.10 at 22:44:52, 22:45:10 and 22:45:24–55, none between 22:45:10 and 22:45:24.
- [measured] Afterwards, with no start running, the abort's exact remote inspect command took 0.29–0.49 s (5/5) and worker `docker info` took 0.48 s.
- [hypothesis] A worker-side stall around the WiFi roam (for example a DNS or logind delay in SSH session setup, even though the TCP path is CX7) made a bounded remote call time out. Not shown; the fail message is needed.

### R01.1: boot with the GEMV patch off, 2026-10-26 [measured]
- Attempt 3 (run dsv4-t2-20261026T163651Z-704748, DSV4_PATCH=0) waited 09:36–10:19 at the confirmation prompt. The operator confirmed at about 10:19. Velvet was informed of the outage, which had lasted since 2026-10-25 22:39.
- During the start, a watcher (2 s interval) measured SSH from the leader to the worker over CX7 at 0.31–0.47 s on every sample, with the worker WiFi steady on <bssid>. Before the confirmation, 600 samples (09:37–10:00) were also all ~0.3 s. [inferred] The 2026-10-25 22:45 stall was transient; its cause is still unidentified (see attempt 2).
- API healthy at 10:23:55, post-load reclaim done at 10:23:47; launcher completed with peerwatch and leaderwatch running and no ALERT.
- Verified from the container mounts: no `dsv4-attention.py` on either rank, so the GEMV patch is off. Split indexer and FI4732 are mounted on both ranks.
- Running: `boot-4k.sh patch-off`, then `gemv-acc.py run patch-off 2`.

### R01.1 result: GEMV patch off, speed and accuracy [measured]
- **Speed:** `boot-4k.sh patch-off` → data/RESTART/*-patch-off/. Decode median **26.38 tok/s** (26.36, 26.38, 26.40), TTFT 1.7 s; warm-up 26.35.
  - Patch on (F02 boot): FINAL 27.20 (27.12–27.32) and R01.0 27.26 (27.14–27.31).
  - Patch effect: **+3.1 %** (≈ −1.1 ms per token), across boots. That is larger than the +1.1 % of E07.8 (also across boots) and above the E07.8 ceiling estimate of ≤0.8 ms.
  - [inferred] The spread within each boot (≤0.2 tok/s) is much smaller than the gap. Boot-to-boot variance for an unchanged configuration is not yet known; R01.4 (defaults boot) gives a second patch-on boot to bound it.
- **Accuracy:** `gemv-acc.py run patch-off 2` → data/GEMV/patch-off-20261026T102611.json, compared with patch-on-20261024T115338.json (another boot).
  - Task accuracy: 41/52 in both passes with the patch off; 41/52 in all three patch-on passes. No difference.
  - Determinism within the patch-off boot: pass 1 vs pass 2 identical.
  - Patch on vs off: 52/54 prompts token-identical, mean |Δlogprob| 0.0043 (max 0.279). The 2 divergences are at near-ties, and both outputs are correct or equivalent:
    - "most native speakers" at token 29: ' native' p≈0.56 (on) vs ' speakers' p≈0.62 (off);
    - Fibonacci at token 75: ' Fibonacci' vs ' number', p≈0.5–0.6.
  - [inferred] The patch changes no answers. The remaining differences are of the size expected from fp32 summation-order changes at near-tied tokens; cross-boot divergence also happens with an unchanged config (E12b), so they cannot be attributed to the patch alone.
- **Verdict:** keep the patch on (default). It is a measured +3.1 % decode with no accuracy change, which makes it an upstream candidate. A same-boot A/B is still missing, because the patch is a bind mount, so on/off needs a restart.

### R01.2 attempt 1: rowshard boot aborted by the boot PSI rule, 2026-10-26 11:16–11:23 [measured]
- Run dsv4-t2-20261026T181558Z-765584 (DSV4_IDX_MODE=rowshard, otherwise defaults). Weights loaded in 149.8 s; KV cache reserved at 11:20:20 (1,094,398 tokens).
- From 11:20:20 the leader stalled: EngineCore logged "No available shared memory broadcast block" every 10 s, and leader memory PSI some/full avg10 was 74–77 %. The worker stayed at PSI ≤ 0.8. At 11:21:01 the leader guard latched `boot:psi_some>40_for_30s` and the launcher aborted.
- The stall cleared by itself: PSI fell from 11:22:00 and JIT/kernel warm-up started at 11:22:00 inside the container, before the abort's stop completed. Both containers were stopped at about 11:23:06 (leader and worker status "stopped", inspect rc 0 on both); no orphan. MemAvailable on the leader was 29 GiB after the stop.
- **Not attributable to rowshard.** Allocator-observer data for the last 10 boots (max memory PSI some avg10 during boot):

| Run | Settings | Max PSI | Samples > 40 |
|---|---|---|---|
| 181558Z-765584 | rowshard | 77.4 | 26 |
| 163651Z-704748 | patch off | 7.0 | 0 |
| 054416Z-682750 | patch off (failed before load) | 0.0 | 0 |
| 181019Z-188432 | defaults | 4.7 | 0 |
| 172856Z-26506 | defaults | 11.0 | 0 |
| 175931Z-180783 | defaults | 68.6 | 13 |
| 162854Z-14489 (I02) | defaults | 90.3 | 30 |
| 005449Z-775571 | defaults | 6.3 | 0 |
| 225038Z-724557 | defaults | 48.1 | 7 |
| 031419Z-647825 | defaults | 6.7 | 0 |

  [measured] 4/10 boots exceeded PSI 40, three of them with default settings. [inferred] This is the I02-class KV-allocation compaction stall. It is intermittent, so it cannot be blamed on rowshard from one boot. Rowshard does add a transient exchange-buffer reservation in its dummy run, which could make the stall more likely; that is untested [hypothesis].
- **Open (I02 follow-up):**
  - The stall happens despite the pre-launch reclaim and compaction. The fragmentation probably arises during the 74 GiB weight load [hypothesis].
  - The boot rule (PSI > 40 for 30 s) aborts stalls that would clear by themselves in ~100 s, but I02 did not clear in 11 min, so the rule cannot simply be relaxed.
  - Candidate (from I02, still not made): compact first, abort second. Needs a guard change, staged for the operator.
- Next: retry rowshard once.

### R01.2 attempt 2: rowshard stalled again, 2026-10-26 11:40–11:47 [measured]
- Run dsv4-t2-20261026T183932Z-778681 ( DSV4_IDX_MODE=rowshard). KV reserved at 11:43:56. The leader's memory PSI rose to **79.85** (watcher, 2 s samples), and the guard latched `boot:psi_some>40_for_30s` at 11:44:39; abort. The container's JIT warm-up began at 11:45:03, so the stall lasted about 67 s and cleared by itself, as in attempt 1. Both containers stopped (status stopped, inspect rc 0 on both); no guards or observers left; worker unaffected.
- **2/2 rowshard boots stalled, vs 3/8 for other recent boots.** If the base rate were ~3/8, two stalls in a row would happen by chance about 14 % of the time.
  - [inferred] Suggestive but not conclusive that rowshard raises the risk.
  - [hypothesis] Mechanism: upstream's `_reserve_row_shard_exchange_transient` reserves exchange buffers in the dummy run right after the KV reservation, adding high-order allocations while memory is already fragmented.
- **Decision:** E16 serving A/B postponed. It cannot run until the boot stall is handled (I02 follow-up: compact first, abort second; or a pre-KV compaction). No GPU result for rowshard yet; the CPU tests (sim 400/400, upstream 12/12) still stand.

### R01.3: diagnostics off, 2026-10-26 11:51–12:00 [measured]
- Run dsv4-t2-20261026T185118Z-789739, DSV4_DIAG=0, otherwise defaults (GEMV patch, split indexer, FI4732 all mounted). Both containers run with NCCL_DEBUG=WARN and no TORCH_NCCL_DESYNC_DEBUG.
- **No boot stall:** peak leader PSI 14.3 (watcher), healthy at 11:55:44, post-load reclaim 11:55:41, peerwatch and leaderwatch running, no ALERT. This boot is now serving Velvet.
- `boot-4k.sh diag-off`: decode median **26.86 tok/s** (26.86, 26.86, 26.96), TTFT 1.7 s.
- **Interpretation:**
  - [inferred] Diagnostics-on boots range 26.89 (F01), 26.93 (E07.8) and 27.20–27.26 (F02 boot). The diag-off boot sits inside or below that range. NCCL INFO logging emits roughly one line per step outside CUDA graphs (E07.1), so a real slowdown from turning it *off* is implausible. **Diagnostics overhead: not measurable (< the ~1.5 % boot-to-boot spread).**
  - **Boot-to-boot variance (patch on, 4K decode), from four boots: 26.86–27.26 tok/s, a spread of ~1.5 %.** Within each boot the spread is ≤ 0.2 tok/s. Any 4K decode difference across boots below ~1.5 % is therefore not attributable.
  - **Correction to R01.1:** the GEMV patch effect is +1.8 % to +3.3 % (patch off 26.38 vs patch-on boots 26.86–27.26), not a point value of +3.1 %. It still exceeds the boot spread and agrees in sign with E07.8 (+1.1 %); the earlier "+3.1 %" compared against the fastest patch-on boot.
- The F02 boot being the fastest (27.2) is unexplained [hypothesis: thermal state, or GPU memory placement per boot].

### R01.4: boot stall fix staged, "compact first, abort second" (2026-10-26 13:10) [measured unless tagged]
- **Problem:** 4/10 recent boots (2/2 rowshard) hit the I02-class KV-allocation stall. The leader's memory PSI was 70–90 % right after the KV reservation. The guard's boot rule (> 40 for 30 s) aborted them, although R01.2's two stalls cleared by themselves in ~67–100 s. I02 itself did not clear in 11 min until an explicit `gb10-reclaim` freed high-order blocks, after which it cleared within 10 s.
- **Change (staged, not applied):**
  - `tools/boot-compact.sh` (new): a per-node helper that runs `sudo -n /usr/local/sbin/gb10-reclaim` (drop_caches + compact_memory) when memory PSI some avg10 stays above 20 for 6 s during boot. It does at most 3 reclaims, at least 20 s apart.
  - It logs PSI and the free high-order (order ≥ 9) block count before and after each reclaim to `runs/<id>/<role>/boot-compact.log`.
  - It exits on serving, on a latched ALERT (it never acts during an abort), on container stop, or after 1800 s.
  - `staged/boot-compact.block` + `staged/apply-boot-compact.sh` insert the launch of the helper on both nodes just before the coordinated launch in `start-dsv4-default.sh`. `DSV4_BOOT_COMPACT=0` disables it. **The guard and its boot rule are unchanged:** if compaction does not help, the boot is aborted exactly as before.
- **Tests** (scratch, fake PSI file and fake reclaim), all as expected:
  - sustained 75 % → reclaim at 6 s, then at +8 and +16 s (test gap 8 s), max 3;
  - a 4 s spike to 30 % → no reclaim;
  - ALERT latched → exit;
  - container gone → exit;
  - a second instance → refuses (flock);
  - a bad run id or role → rc 2;
  - real `/proc` and docker inputs → idle at PSI 0.
  - Apply script on a copy: inserts once, idempotent, `bash -n` OK.
- **Caveat** [measured, single instance]: in I02 the post-load reclaim ran 3 s after the KV reservation and did not prevent the stall. Only the reclaim run later, during the stall, released it. Whether a reclaim during the stall shortens these ~60–100 s stalls is untested [hypothesis]. The helper's log will show it on the next stalled boot.
- **Validation plan:** apply; on the next boots (including the E16 rowshard retry), read `boot-compact.log` on both nodes. Success means a stalled boot reaches serving with the guard's 30 s rule never firing.
- **Applied** by the user at 13:57 (backup start-dsv4-default.sh.bak-20261026T135717); hook at line 402ff; bash -n OK. Not yet exercised by a boot.

### R01.5: first boot with the compaction helper, E16 rowshard retry (2026-10-26 14:00) [measured]
- Run dsv4-t2-20261026T210020Z-848734, DSV4_IDX_MODE=rowshard (4 rowshard/attention patches mounted). Launched ~14:00:20; serving at 14:05:31 (~5 min 10 s). No ALERT.
- **No stall this boot:** peak memory PSI some avg10 was 8.09 on the leader and 20.65 on the worker (for ~2 s at 14:05:24, the post-load reclaim moment). The helper started on both nodes (14:01:11/12), logged the worker spike and correctly did not reclaim (< 6 s), then exited on serving at 14:05:36. **The helper ran cleanly, but its stall path was not exercised;** the fix is still unproven. This is also the first rowshard boot of three that did not stall (now 2/3), which weakens the R01.2 suggestion that rowshard raises the risk.
- 4K check (`boot-4k.sh rowshard`): decode median **26.86** (26.83–26.94), TTFT 1.7 s. Same as the defaults boot R01.3 (26.86); as expected, rowshard does not change short-context decode.
- E16 long-context A/B started: `tools/e16-ab.sh` (64K ×2, 256K, 1M).

### E16 result: rowshard vs split, long context (2026-10-26 14:07–14:24, run dsv4-t2-20261026T210020Z-848734) [measured]
- `tools/e16-ab.sh` (e12b_client, the same deterministic vault-code prompts as E12b/E15). Data `data/E16/20261026T140659-rowshard/`. Reference: E15 (split + FI4732), the same client and prompts.

| Context | TTFT rowshard | TTFT E15 split | Δ | Vault code |
|---|---|---|---|---|
| 64K | 29.1 s | 29.9 s | −2.7 % | found (both) |
| 256K | 134.4 s | 134.9 s | −0.4 % | found (both) |
| 1M (1,036,267 tok) | 820.3 s | 819.2 s | +0.1 % | found (both) |

- The second 64K request was a prefix-cache hit (TTFT 1.0 s), so it is excluded. The client's `decode_tok_s` covers only ~60 tokens and is not comparable to ctxbench decode (it reads 27–33 here and 27–31 in E15), so it is not used. 4K ctxbench decode was the same as defaults (26.86, R01.5).
- **Interpretation** [inferred]: no measurable prefill or decode gain from rowshard at any context. All differences are within the ~1.5 % boot-to-boot spread (R01.3), apart from 64K at −2.7 %, which comes from one request on one boot. Answers are correct at every context. The generated wording differs slightly from E15, as expected from a different reduction order [inferred].
- **Decision:** E16 closed, no gain; split stays the default. The rowshard patches stay in `patches/e16-upstream-rowshard/` for reference. For upstream, a comment can report "works on 2× GB10 at 1M with correct output, no speed change at TP=2".
- Note: the 1M TTFT here (820 s, e12b_client) and the final benchmark's 866 s (ctxbench) use different clients and prompts. The "open gap vs E12b" in the final report is therefore a client/prompt difference, not a regression, at least for split + FI4732 vs E15 [inferred; to be checked against the final benchmark's notes].

### R01.6: back to full defaults; second boot with the compaction helper (2026-10-26 16:04–16:12) [measured]
- 14:47 the rowshard run was stopped by `launch-dsv4.sh down` (both containers exit 0; ALERT latched as designed). The alert clears and restart did not follow until ~16:04, so the **model was offline for Velvet from 14:47 to 16:10 (~1 h 23 min)**. Operator delay, no fault.
- Run dsv4-t2-20261026T230446Z-926391, full defaults (DSV4_DIAG=1; dsv4-attention.py (GEMV), dsv4-sparse-attn-indexer.py (split) and the FI4732 .so mounted). Serving at 16:10:03, about 5 min 20 s after launch. Peerwatch and leaderwatch running; no ALERT.
- **No stall again:** peak memory PSI some avg10 was 7.98 on the leader and 26.46 on the worker. The worker spent 4 s above 20 at 16:09:51, around the post-load reclaim, with only 8 free order ≥ 9 blocks. The helper correctly did not act (< 6 s) and exited on serving on both nodes. **The helper is now 2/2 clean runs, but its stall path is still unexercised.**
  - [hypothesis] The worker's brief spike at the post-load point appears on both helper boots (20.7, 26.5). Watch whether the worker ever crosses the 6 s trigger.
- 4K check (`boot-4k.sh defaults-r016`): decode median **26.78** (26.68–26.80), TTFT 1.7 s. This is the lowest patch-on boot so far, 0.3 % below R01.3 and 1.8 % below the F02 boot (27.26). The range of patch-on boots widens to 26.78–27.26 (1.8 %). Same config as F02, so this is boot-to-boot variation [inferred].

### R01.7: three small hardening items (2026-10-26 16:50) [measured]
- **Clock-cap trap removed.** `node-prep.sh` no longer runs `nvidia-smi -lgc 0,2100`; the header now explains why. The adopted config is uncapped (E07.4, +5.1 % decode), and re-running the one-time setup would have re-applied the cap silently until the next reboot. No effect on the running server: clocks read 2411 MHz on both nodes. Backup `node-prep.sh.bak-20261026T*`.
- **Abort retry applied** (`staged/apply-abort-retry.sh`; agreed by the user). `dsv4-abort.sh` now retries the remote worker `docker inspect` up to 3 times when the rc is neither 0 nor 1. This is the 2026-10-24 11:05 case, where one timed-out inspect left the worker running. Eligibility to stop is unchanged. `bash -n` OK; the script runs `set -uo pipefail` without `-e`, so a failed attempt falls through to the next try. Not yet exercised by a real abort.
- **Thermal logger restarted** on both nodes at 16:51 (leader `data/thermal/`, worker `~/dsv4-thermal/`), after serving began, per the I02 caution about `nvidia-smi` polling during boot. First samples: leader 48 °C, 11.4 W; worker 53 °C, 12.5 W; 2411 MHz; no throttle reasons. The gap in thermal data runs from 2026-10-22 to 2026-10-26 16:51 (no data for F01, F02 or the final benchmark). `docs/operations.md` now gives the restart commands.

### Handover documents, 2026-10-26 17:xx
- **`reports/DSV4 final report.md` v1.0** written from this log. It supersedes the draft, which stays in git history (removed from the tree; the original remains in ~/reports).
- **`reports/Message to Velvet 2026-10-26 handover.md`** written: what is serving, expected speeds, start/stop/clear, failure handling, changes since 2026-10-21, and four decisions for Velvet (DSpark, leader cooling, wired network, upstreaming).
- README updated: results note on the two 1M clients, GEMV +1.5–3.3 %, boot stall and boot spread under known issues, E16 result in the upstream table, `DSV4_BOOT_COMPACT` in the configuration table. `docs/operations.md`: boot-stall handling in the alert table.
- **Correction to R01.3:** with R01.6 (26.78) the patch-on 4K range is 26.78–27.26 (1.8 %), so the GEMV patch effect is **+1.5 % to +3.3 %** (patch off 26.38), not +1.8 % to +3.3 %.
- `tools/commit-snapshot.sh` now copies the log, the final report and the handover note.

### Repository clean-up and documentation review, 2026-10-26 17:00–17:30
Two read-only reviews checked the docs against the code and log, and the code comments against the behaviour. Every finding was verified before it was applied.
- **Tree:**
  - 35 timestamped backups moved to an ignored `.backups/` (not deleted).
  - Already-applied one-off scripts removed from the tree; git history keeps them: `staged/apply-*.sh`, `staged/*.block`, the pre-boot-rules `dsv4-t2-guard.py.strict`, and the generated mutation tests `tests/broken/` (regenerate with `tests/make_broken.py`).
  - New `setup/`: `node-prep.sh` (moved), `worker-wifi-keepalive.sh` (moved from staged/) and a copy of `/usr/local/sbin/gb10-reclaim` (identical on both nodes).
  - `data/README.md` indexes every data directory and file format; it is the only tracked file under data/. Worker thermal CSVs were copied into `data/thermal/`.
- **Research-relevant correction [measured]:** `tools/ctxbench.py`, the scoreboard client for every ctxbench number in this log, samples at **temperature 0.6**; its docstring said "greedy". The docstring is fixed and the behaviour is unchanged, so all results stay comparable. With ignore_eos and a fixed output length, the sampled tokens do not change the per-token work [inferred]. e12b_client, gemv-acc and infer-probe are greedy (temperature 0).
- **Docs fixed:**
  - Start sequence: the confirmation comes before the admission lock, plus the service check, parking, the helper, and readiness via `/v1/models`.
  - The confirmation shows no prompt; preflight `y` also signals PIDs (SIGTERM, then SIGKILL).
  - `down` stops only peerwatch first.
  - Abort semantics and the 3× retry; peerwatch timing (6 checks, about 1–2.5 min).
  - `residual_growth` is a serving-mode rule only; the sticky-ALERT failure message and the readiness rc 1/2/3 are documented.
  - Boot-stall recovery now uses the helper's log.
  - GEMV +1.5–3.3 % and its accuracy result; the E16 result in patches.md and PORT.md; the PORT.md upstream test status (12 passed, 2026-10-24); PORT.md paths and impersonal wording; FlashInfer README validation.
  - Removed the Tailscale IP from the README.
  - The CPU row-shard simulation was re-run with the corrected command: 400/400 at TP 2/3/4, as recorded.
- **Code (behaviour-neutral or bug fixes; `bash -n`/`py_compile` all pass):**
  - `launch-dsv4.sh`: removed an unused DSpark-era docker command block, whose `${!v}` loop could fail `status` without the fabric; `status` re-tested OK.
  - `start-dsv4-default.sh`: the failure-path worker `pkill` pattern now uses `guard[.]py … <run-id> `, matching launch-dsv4 `down`, so it cannot match its own remote shell or a prefix run ID; verified against the live worker guard.
  - `dsv4-abort.sh`:
    - the worker latch quotes the free-text reason with `%q` (a `'` in a peerwatch reason would have broken the worker latch); tested through a real remote shell;
    - the latch uses the worker's own state dir;
    - 2 s between inspect retries;
    - header with usage.
  - `node-launch.sh`: fails clearly if `cx7-nccl-env.sh` is missing or finds no CX7 link (it previously died later on an unbound variable); duplicate `NCCL_DEBUG=INFO` removed (the later one still wins); comments corrected.
  - Tools:
    - ssh timeouts and BatchMode in run-guarded, e16-ab and st.sh;
    - idle-sampler now prints "hang" when nvidia-smi times out, as documented;
    - quoting and argument checks.
  - Headers or usage added to the guard, observer, watchers and abort.
  - `peerwatch` was updated by write-and-rename, so the running instance (run 926391) was not disturbed.
  - `setup/node-prep.sh` now requires root and uses `set -euo pipefail`.
  - `tools/commit-snapshot.sh` adds the Co-Authored-By trailer and copies the handover note.
- **Not changed** (noted for later; none affects results):
  - style differences (`--env` vs `-e`);
  - duplicated prompt code in e12b_client;
  - small guard refactors;
  - hard-coded peer IPs alongside `$PEER`;
  - the HF cache path under `/home/<collaborator>`;
  - the WiFi SSID in `tools/soak.sh` and `setup/worker-wifi-keepalive.sh`, which should be removed before any public release.
- **Not yet exercised:** the edited launcher, abort and node-launch paths run only on the next start, stop or abort; the next boot validates them.

## 2026-10-26 — GitHub export preparation (autonome-research/dsv4-spark-1m)
- [measured] The user logged `gh` in as `<github-account>`, a member of `autonome-research`. Decisions by the user: repo `dsv4-spark-1m`, **private first**, Velvet messages left out, licence Apache-2.0.
- Source changes, committed to the local repo:
  - `setup/worker-wifi-keepalive.sh` takes the NetworkManager connection name as its argument instead of hard-coding the SSID. The generated `/usr/local/sbin/wifi-keepalive` is equivalent to the installed one: diffed, only the quoting style of `CON=` differs. The installed timer on the worker is unchanged.
  - `tools/soak.sh` logs the pinned BSSID only when `SOAK_WIFI_CON` is set.
  - `setup/node-prep.sh` writes the sudoers rule for `$SUDO_USER` instead of a hard-coded account.
  - The handover note is no longer tracked in git (correspondence); its canonical copy stays in `~/reports/`. `commit-snapshot.sh` no longer copies it.
  - LICENSE (Apache-2.0) and NOTICE (vLLM/FlashInfer provenance of `patches/`) added.
- The GitHub copy is a fresh tree with no local history, because the local history contains the handover note. `tools/export-github.sh` builds it and redacts the WiFi SSID and BSSID/MAC addresses in `reports/*.md` of the export only. This log itself is not redacted.
- **Sensitive-information pass on the GitHub copy** (user request "make sure it does not contain any sensitive information"):
  - [measured] A scan of the first copy found: the operator's and the user's account names (about 60 mentions), the user's e-mail, the GitHub account name, router brands, an unrelated internal project, and the `/home/<operator>` cache path. It also found the export tools themselves, which contain those strings as patterns.
  - `tools/export-redact.py` now replaces them in the copy: people become roles ("the operator", "the user account"), plus `<author email>`, `<github-account>`, "an ISP gateway / a mesh router" and "another model". The benchmark word lists in `ctxbench.py`/`e12b_client.py` keep the ordinary word "Velvet", so the exported prompts are byte-identical.
  - `.gitattributes` marks `tools/export-github.sh`, `tools/export-redact.py` and itself `export-ignore`, so they are not in the copy.
  - Export commits use the GitHub no-reply address of the pushing account, not a personal e-mail.
  - `node-launch.sh` takes the HF cache path from `DSV4_HF_CACHE`. The default is unchanged, so serving behaviour is unchanged; it takes effect at the next start.
  - [measured] The E16 bundle's commits are by `port <port@local>`. Strings in the FlashInfer `.so` show only container paths. Private CX7 and WiFi subnet addresses (192.168.200/201.x, 10.0.0.x, 192.168.86.x) are kept: they are not routable and are needed to follow INV-1.
  - [measured] Final scan of the copy for names, accounts, e-mail, SSID, BSSID/MAC, Tailscale addresses and brands: no matches.
- [measured] **Published.** The user asked to "make it public". `gh repo create autonome-research/dsv4-spark-1m --public` created https://github.com/autonome-research/dsv4-spark-1m and pushed export commit ba862ff (77 files, source commit f98e937), authored with the <github-account> no-reply address. Topics: vllm, deepseek, dgx-spark, gb10, llm-inference, long-context.
- To update it: commit locally, run `tools/export-github.sh "message"`, review the commit, then `git -C ~/dsv4-spark-1m-export push`.
- README: new section "Reusing this work" (user request). It covers licence terms, what the patches are tied to (vLLM 46638857fdbb, DeepSeek-V4, SM12x), a per-patch table of who can use it, and what to adapt to run the stack on another pair of DGX Sparks.

## 2026-10-26 — Non-disruptive check of the unexercised changes (user: "check now")
- [measured] Boot-compact on the current run (926391): both helpers started at 16:05 and exited on serving at 16:10 with reclaims=0. The worker crossed the trigger once: PSI 26.46 for 4 s at 16:09:51, below the 6 s window. Leader peak PSI was 7.98.
- [measured] Simulated stall (scratch state, PSI file 75 for 16 s, stub reclaim): reclaim #1 fired 6 s after the rise, PSI fell, and the helper exited on serving with reclaims=1. A real stall is still needed to show that `gb10-reclaim` itself releases one.
- [measured] Every shell script passes `bash -n`, and the Python files compile. `sudo -n -l` allows `gb10-reclaim` on both nodes; the command was listed, not run.
- [measured] The stop_guards pattern matches exactly the live guard of this run on each node and matches nothing for a different run id.
- [measured] `cx7-nccl-env.sh` gives `NCCL_SOCKET_IFNAME=enP2p1s0f0np0` on both nodes, so the new node-launch CX7 check would pass.
- [measured] The `DSV4_HF_CACHE` default resolves to the same path both live containers mount.
- Not testable without a restart: the full start/stop/abort sequence with the edited scripts. That is deferred to the next planned restart, to avoid an outage.

## R02 — Restart with the cleaned-up scripts; first real boot-compact intervention (2026-10-26 21:50) · SUCCESS
- **Why:** validate the edited launcher, abort, node-launch and `DSV4_HF_CACHE` paths end to end (user: "restart now"). No requests were running or waiting beforehand (`/metrics`).
- **Sequence:** the user ran `down`, cleared both alerts and started `start-dsv4-default.sh`. Run dsv4-t2-20261027T045050Z-1029193: start 21:50:50, post-load reclaim 21:56:15, **serving 21:56:40** (about 6 min).
- [measured] **The boot-compact helper intervened for the first time on a real boot.** Leader log:
  - 21:56:20: PSI some 26.67 with **0** free order ≥ 9 blocks.
  - 21:56:27: reclaim #1 at PSI 41.25 (above the guard's 40 threshold).
  - 21:56:28: done rc=0 in 1 s, MemAvailable 22 GiB, high-order blocks **1821**. PSI avg10 still read 41.75 because it lags.
  - 21:56:36: back below 20 after 16 s.
  - 21:56:38: serving, exit (reclaims=1).

  The worker did not trigger (peak PSI 12.8). The guard did not abort: PSI was above 40 for at most about 10 s, well short of its 30 s window.
- [inferred] This matches the I02 stall onset (PSI rising, no high-order blocks right after KV allocation). The reclaim restored high-order memory and pressure fell within about 8 s. Whether this boot would have stalled long enough to abort without the helper cannot be known from one case. This is the first evidence that the helper acts at the right moment and that its reclaim works.
- [measured] **Edited scripts:**
  - start, node-launch (with the CX7 check and the `DSV4_HF_CACHE` default) and the launcher worked;
  - one guard per node, for the new run only; the old run's guards were stopped;
  - peerwatch and leaderwatch are running;
  - all `.err` files are empty;
  - the HF cache mount is unchanged.

  The abort path was not exercised (no abort happened).
- [measured] Thermal loggers on both nodes kept running across the server restart. The handover note wrongly said they do not, and is corrected; `docs/operations.md` already says "does not survive a reboot", which is correct.
- [measured] Per-boot 4K check (`data/RESTART/*-r02-cleanup-scripts/`): decode median **26.69** tok/s (26.66–26.73), TTFT 1.7 s. That is 0.3 % below the earlier boot range 26.78–27.26 and within the 1.8 % boot-to-boot spread [inferred: no regression from the script changes, none of which touch the serving path].
- **Correction (R02 consequences)** [measured]: R02 is a sixth patch-on boot at 26.69 tok/s, below the previous minimum of 26.78.
  - Boot-to-boot spread: 1.8 % → **2.1 %** (26.69–27.26).
  - GEMV gain range (against the patch-off boot at 26.38): +1.5–3.3 % → **+1.2–3.3 %**.
  - Updated in README, `docs/patches.md`, the handover note and the final report, which is now **v1.1** with a change note at the end. v1.1 also records the helper's first real intervention: it meets the report's success criterion once; one case, not proof. The earlier figures were correct for the five boots then measured.
- **Handover note withdrawn** (user: the handover goes out as an e-mail instead). `~/reports/Message to Velvet 2026-10-26 handover.md` was moved to `/srv/dsv4/run/.backups/` (git-ignored, recoverable). The open decisions are left out of the e-mail for now, at the user's request. `docs/operations.md` no longer mentions the note.

## 2026-10-26 — Research paper draft v0.1
- `reports/DSV4 research paper.md` written from the final report v1.1 and this log (user request). Sections: abstract, introduction, system, method, time breakdown, optimisations, results, reliability, discussion, limitations, future work, artefacts and configuration appendices. The author line is left as a placeholder; it includes an AI-assistance statement.
- Every number was checked against its log entry before commit. Corrections made during that check:
  - the profiler slowdown is given as the measured 162.8 vs 143.9 s instead of an unsourced range;
  - the 256K "start" TTFT is marked as e12b_client with the split off;
  - the 1M memory minimum is attributed to the final configuration;
  - the list of service interruptions includes the operator reboot and the power-button press.
- `commit-snapshot.sh` now also copies the paper; the README links it.
- Renamed to `reports/DSV4 research report.md` (user request); the wording "this paper" is now "this report".
- **Correction:** the user asked not to commit the report. Local commits e168239 and de505ae were undone (`git reset --mixed 9dab2e1`; neither was pushed or exported). The report exists only as `~/reports/DSV4 research report.md`; `commit-snapshot.sh` and the README do not reference it. The two statements above about the snapshot script and the README link no longer hold.
- **Naming** (user: "Velvet is a collaborator — name them accordingly everywhere"; the user chose "Velvet (collaborator)" for public material):
  - The GitHub export now keeps the name Velvet, capitalised, instead of "the operator". Velvet's login in a journal line and the home path stay redacted as `<collaborator>`.
  - README, final report and research report now introduce Velvet as our collaborator, who owns and operates the nodes.
  - Generic "operator" wording in scripts and the runbook means whoever runs the start and is unchanged.
  - This log keeps its original lowercase "Velvet" (not rewritten); the export capitalises it.
- Renamed `~/reports/DSV4 research report.md` → `~/reports/DSV4 report.md` (user: "it is just a report, not research; only the format is"). Still not committed.
- `DSV4 report.md`: Velvet added as co-author (user request). The acknowledgement became an "Author contributions" paragraph. Not committed.

### 2026-10-27 — Results check before posting to vLLM; correction of boot counts [measured]
- **Upstream state** [measured: GitHub API]: #54951 and #61647 are merged (2026-10-11, 2026-10-15). Open #63956 (ZJY0516, "Token-sharded sparse-MLA prefill under TP; remove indexer row sharding") deletes `PrefillRowShard`, `balanced_prefill_row_shard` and `row_shard_sizes` and deprecates `indexer_tp_shard_min_rows`. Its ShardQ replacement runs only for callers that pass `shardq_layer_name`; the diff does not touch `vllm/models/deepseek_v4/`, which uses the shared `SparseAttnIndexer` [inferred from the diff: DeepSeek-V4 at TP > 1 would lose row sharding with no replacement]. Open #62956 (SM121 TP=2 skinny-GEMM plans, GLM-5.3-Flash) independently measures cuBLAS BF16 GEMV at 162–176 GB/s on GB10, matching E07.8. The CuTe skinny GEMM returns only BF16/FP16, while the DSV4 compressor needs fp32 output, so it cannot replace our patch directly. Main's DSV4 compressor call sites (`attention.py` `torch.mm(..., out_dtype=torch.float32)`) are unchanged, so the patch still applies. No open issue or PR covers the DSV4 compressor GEMV.
- **E16 re-checked against raw JSON** [measured]: rowshard 29.1 / 134.4 / 820.3 s, E15 split 29.9 / 134.9 / 819.2 s, E12b replicated 1M 1,010.3 s; same client, same 1,036,267-token prompt, code found in all. Row sharding did engage at `indexer_tp_shard_min_rows` 8192: 1M is −18.8 % against replicated. E12b already had async scheduling and uncapped clocks; it predates FI4732 (no speed effect, E15).
- **GEMV accuracy re-run offline** from the saved files (`gemv-acc.py compare`): 41/52 in all four passes, 52/54 token-identical, mean |Δlogprob| 0.00431. Reproduces.
- **Correction (boot counts)** [measured]: the ranges were right but the counts were wrong.
  - Patch-on 4K boots: **eight**, not six (E07.8 26.93, E10 26.75, F01 26.89, F02 27.20–27.26, R01.3 26.86, R01.5 26.86, R01.6 26.78, R02 26.69); range 26.69–27.26 (2.1 %) unchanged. Seven use 8192-token chunks; their median is 26.86.
  - Patch-off boots: **two** (E07.6 26.64 at 4096-token chunks; R01.1 26.38 at 8192). All eight patch-on boots are faster than both.
  - GEMV gain: +1.1 % at 4096 chunks; +1.2–3.3 % at 8192 chunks, **+1.8 % at the median**.
  - `data/RESTART/*-defaults-f02-boot` and `data/FINAL/` are the same boot (run 188432), not two.
  - Within-boot spread of three warm requests is 0.1–0.3 tok/s (E10: 0.34), not "≤ 0.2".
  - Fixed in README, `docs/patches.md`, the final report (now v1.2), `DSV4 report.md` and the handover e-mail draft.
- **Gap found:** the E07.8 isolated cuBLAS microbenchmark (160 vs 220 GB/s) has no saved script or raw output (session scratchpad, wiped). vLLM reviewers ask for full commands and raw output, so it must be re-run before a GEMV issue is filed; that needs a short GPU slot.
- **Upstream drafts** (not posted): a comment for #63956 (the DeepSeek-V4 coverage question plus E16/E12b TP=2 data with raw output), and a `[Performance]` issue for the compressor GEMV. The issue waits for the microbenchmark re-run. No comment on the merged #54951: it is superseded by #63956. `tools/gemv-bench.py` added to reproduce the E07.8 kernel numbers (written, not yet run; needs about 1 GB of GPU memory in the serving image).
- **GEMV microbenchmark re-run** (user-approved, 2026-10-27 17:05 PDT, leader, server idle with 0 requests, `--network none`, serving image; `data/GEMV-bench/20261028T0005*Z.txt`, two runs within 1–3 %) [measured]:
  - M = 1: 1024 rows 54 → 38 µs (1.40×), 2048 rows 103 → 75 µs (1.37×); cuBLAS 154–163 GB/s → chunked 219–223 GB/s. This reproduces E07.8.
  - **New:** at M = 2, 4 and 8, chunking is **slower** (1024 rows 0.87–0.97×, 2048 rows 0.80–0.84×); cuBLAS reaches 176–214 GB/s there.
  - Max relative difference 1.6e-7 at M = 1, up to 4.8e-6 at M = 8.
  - Consequence [inferred]: our deployment decodes only at M = 1 (max-num-seqs 1, no spec decode, cudagraph capture size 1), so E07.8/R01 results stand. The patch's gate `_DSV4_GEMV_MAX_M = 8` is wrong for M = 2–8 and should be 1. Not changed in the live patch (that needs a restart); recommended for the next planned restart and for any upstream version. Server /health 200 after the runs.

### 2026-10-28 — Latched serving-mode alert: daily tmpfiles cleanup [measured]
- Run dsv4-t2-20261027T045050Z-1029193: the leader guard latched `D-state>10s` at 2026-10-27 17:37:11 (PID 1253229). The model kept serving (both containers up, /health 200), as designed: alerts never stop the model; they block the next start.
- Cause [measured, strong]: the PID's start time (17:37:01.4) equals the start of `systemd-tmpfiles-clean.service` (17:37:01 to 17:37:15). That run took 14 s; it usually takes under 1 s (10 s on 10-26). It is daily housekeeping, the same class as `fstrim` (already in `D_STATE_IGNORE`). It is not the GEMV benchmark, which ended at about 17:06.
- [hypothesis] The long runs on 10-26/27 may come from many files under /tmp (session scratch, export builds); not checked.
- **Correction (handover e-mail draft):** it said the guard "aborts ... a running server" and listed "the guard" as a cause of a server stopping by itself. Both are wrong (docs/operations.md was right). Fixed in the draft.
- Proposed, not applied (it needs a guard change on both nodes): add `systemd-tmpfile` (the 15-character comm) to `D_STATE_IGNORE`. The alert must be cleared by a human before the next start.

### 2026-10-28 — DSpark go/no-go research update (read-only)
Notes: `reports/research_notes/DSpark upstream survey/update-2026-10-28.md`.
- [measured] Our image runs the V2 model runner, and its config allows async scheduling with DSpark. The #62417/#59986 FULL-graph corruption does not apply to our backend: MRV2 takes the weakest builder support, and ours is `UNIFORM_BATCH`.
- [measured] Model: 256 experts, 6 per token; the DSpark draft is 10.1 GiB (about 5 GiB per rank). Upstream: #62769, #50843, #53984, #60928/#60929 and #58559 are still open; FI4732 and the CX7 pinning already remove the two most likely causes of Velvet's hangs.
- [derived] The verify step reads 3.3–5.7× more expert bytes (about 20–34 distinct experts per layer), so about 50–71 ms; community measurement 74 ms. Estimate 35–60 tok/s at 4K (1.3–2.2×) and 26–60 at 1M, depending on acceptance.
- **Prerequisite:** the GEMV patch gate must become M = 1 (M = 6 verify is 0.80–0.97× with chunking), or DSpark runs with `DSV4_PATCH=0`.
- Recommendation: go as a controlled experiment in an agreed window. The ladder and no-go conditions are in the notes.

## DSpark Stage 0 — offline checks and experiment tooling (2026-10-28) · DONE, no serving change
Procedure and switches: `docs/dspark-experiment.md` (new). Plan approved by the user ("go with your recommendation"). Nothing restarted; the running containers were only read; all test containers ran with `--network none` and no GPU.
- **vLLM DSpark unit tests at our commit 46638857** [measured]: 42 passed, 1 skipped (CUDA required): `test_dspark_mla_config`, `test_speculators_dspark_config`, `test_adaptive_verification`, `test_rejection_sampler_utils` (skipped), `test_synthetic_rejection_sampler_utils`, `test_dspark_topk`, `test_dspark_mla`. Tests fetched from GitHub at the exact commit (the image ships none), run with `--noconftest` because the root conftest needs `tblib`, which the serving image lacks. `test_dspark_noncausal_sparse_mla` (GPU kernel test) not run. Log `data/DSPARK-S0/pytest-cpu-20261029T052547Z.log`.
- **GEMV gate, M = 1 variant** [measured]: `patches/dsv4-attention-m1.py` (md5 27bdebafd5) differs from `dsv4-attention.py` only in `_DSV4_GEMV_MAX_M = 1` and its comment. Selected with `DSV4_PATCH=m1`; the default `DSV4_PATCH=1` is unchanged. New CPU test `tools/test-gemv-gate.py` (extracts the helper from the patch file; checks the rule "chunk only at M = 1" and fp32 equality): PASS on m1, and FAIL at M = 2–8 on the M ≤ 8 file, as intended.
- **Correction (process)** [measured]: I first changed the gate inside `dsv4-attention.py` (atomic rename, so the running container kept its old inode). That broke the rule in `docs/patches.md` ("Do not edit a patch file in place"; patches are identified by md5 in every result). Reverted byte-for-byte from `.backups/dsv4-attention.py.bak-20261028-gate8` (md5 cd6b032cee again, git clean). The change now lives only in the new m1 file.
- **DSpark draft-loader patch** (`patches/dsv4-dspark.py`, md5 2d8a3df6c1; original `dsv4-dspark.orig.py`, md5 43e34e52, copied read-only from the image): upstream #53984's guard for the #51916 `KeyError`, plus a warning that counts skipped draft expert params. Opt-in with `DSV4_DSPARK_LOADFIX=1` (needs spec on). Compiled; not used yet. [inferred] Whether our MoE backend triggers #51916 can only be seen by starting DSpark; it fails loudly at start if it does.
- **Launcher changes** (backups `.backups/*.bak-20261028-dspark-s0`; `bash -n` clean on all three; shellcheck is not installed):
  - `start-dsv4-default.sh`: `DSV4_SPEC=off|on` (default off; on requires `DSV4_DIAG=1`), shown in the settings line with an EXPERIMENT banner. The other T2 constants stay fixed.
  - `node-launch.sh`: `DSV4_PATCH=0|1|m1`; the `DSV4_DSPARK_LOADFIX` mount; a new line `node-launch: decode spec= async= prefix_cache= gemv=<md5> dspark_loader=<md5>`.
  - `launch-dsv4.sh`: copies the two new patch files to the worker, passes `DSV4_DSPARK_LOADFIX`, and **aborts a start whose two ranks print different decode lines**, as it already does for the indexer line. A rank mismatch in these settings would hang NCCL.
  - Tests [measured]: the new `node-launch.sh` blocks were extracted and run for every switch value (spec off/on × loadfix 0/1/2; patch 0/1/m1/x). Mounts, md5 lines and refusals were all as intended. The full start path is not exercised until the next start.
- **`tools/dspark-ladder.sh`** (new): rungs `check`, `tiny`, `4k`, `acc`, `<tokens>`. After each rung it applies the experiment's stop rules:
  1. same multiset of eager NCCL collectives (op, count, dtype) on both ranks;
  2. correct answer and no client failure;
  3. MemAvailable ≥ 10 GiB (abort below 6 GiB);
  4. with DSpark on, acceptance ≥ 40 %, from `vllm:spec_decode_*`.
  - Self-test on the serving run, `check` only, no requests [measured]: ranks agree on 5,771 eager collectives (`data/DSPARK/20261028T222940-selftest/`).
  - Negative test [measured]: the same signature on two different runs' leader logs shows the difference (for example the 64,640-element logits AllGather counts). Velvet's 2026-08 extra 6-row gather would therefore be caught.
  - [inferred] Collectives inside CUDA graphs are not logged (E07.1), so the rule covers eager collectives only.
- **Docs**: `docs/dspark-experiment.md` (isolation model, switches, Stage 0 table, Stage 1 commands, stop rules, rollback, adoption criteria); `docs/patches.md` (two new patches, md5s, sections); README (configuration rows, layout, tools); `docs/operations.md` (link; the tmpfiles cause in the alert table); `data/README.md` (new data directories).
- **Next:** Stage 1 needs a window agreed with Velvet, with Velvet reachable for a reboot. The leader's latched `D-state>10s` alert (tmpfiles, 2026-10-27) must be cleared before any start.

### 2026-10-28 22:45 — I04: serving engine crashed during the DSpark Stage 1 reference run (DSpark OFF) [measured]
- **What ran:** `tools/dspark-ladder.sh ref-off check tiny 4k acc 65536` on the default boot (run dsv4-t2-20261027T045050Z-1029193, about 2 days up), after a check that 0 requests were running. User said "go ahead"; this was step 1 of Stage 1, which needs no restart.
- **Passed before the crash:**
  - `check`: ranks agree (5,771 eager collectives);
  - `tiny`: 10/10 identical greedy outputs ("Paris. ..."); ranks agree (6,961);
  - `4k`: decode 26.93 / 26.85 / 26.79 tok/s, in the normal range; ranks agree (8,758).
- **Crash:** in rung `acc` (the 52 fixed prompts of `gemv-acc.py`, which ran cleanly on the 10-24 and 10-26 boots), after two 200 responses. The engine died on a 17-token greedy prefill:
  `RuntimeError: CUDA driver error (deepgemm .../jit/handle.hpp:154): 800 (CUDA_ERROR_NOT_PERMITTED)`
  The call stack is `fp8_einsum` ← `deep_gemm_fp8_o_proj` ← `flashinfer_sparse.py:552 _o_proj`, on the leader's Worker_TP0.
  - The client got HTTP 500, and the ladder stopped as designed (exit 4).
  - The leader container exited with code 0 at 22:45:48; peerwatch logged "leader container is not running" and exited.
  - Worker leaderwatch began counting /health failures (18 × 10 s) to stop the worker, by design.
  - No kernel log entries 22:44:30–22:47.
- **Evidence:** `data/DSPARK/20261028T224355-ref-off/` (`ladder.log`, `leader-container.log` with the full trace and the engine's input dump, `leader-inspect.json`).
- **Interpretation:**
  - [measured] DeepGEMM warm-up covered 1,762 shapes at boot. `jit_monitor` logged in-inference JIT compiles on this boot (Triton 10-27 04:57; TileLang 10-28 06:44) without failures.
  - [inferred] The 17-token prefill needed a DeepGEMM kernel that the warm-up had not covered. JIT-loading that new kernel module failed with NOT_PERMITTED. This is the upstream class of #60929 / #58559 (kernels compiled during inference). DeepGEMM's JIT cache is not in our persisted runtime-cache mounts, so every boot compiles its own.
  - [hypothesis, unverified] The cause of NOT_PERMITTED for a module load in a 2-day-old process: a concurrent CUDA-graph or stream-capture state (async scheduling), or a driver resource limit after long uptime. Same prompts and configuration passed on two earlier boots.
- **Consequence:** the model was offline for Velvet from 22:45:45. **This is a defect in the default serving configuration**, not in DSpark (DSpark was off). A short prompt with an untested shape can crash the server. The DSpark experiment is paused until it is understood.
- Not done by me: restart, alert clearing (human only).
- **I04 cleanup** [measured]:
  - Leaderwatch stopped the worker as designed: guard latched 22:48:41, `docker stop` exit 0 at 22:48:58.
  - The worker GPU was then in the known "ownerless 96 %" state: 96 % at about 20 W, no compute process, no container. The leader GPU read 0 %.
  - `gb10-reclaim` on the worker (MemAvailable 118 GiB) did not clear it.
  - A bounded small CUDA job on the worker (`timeout 120 docker run --rm --gpus all --network none` with the serving image, a 1M-element torch add) printed "cuda job ok". The GPU fell to 0 % at about 5 W. This is the same remedy as 2026-10-13; no reboot was needed.
  - Both nodes are clean. Both have latched alerts, which a human must clear before the start: the leader's tmpfiles alert of 10-27, and the worker's `D-state>10s` alert dated 2026-10-28 22:21:28 (cause not yet checked).

### 2026-10-29 09:55 — Cause of the worker's `D-state>10s` alert of 2026-10-28 22:21:28
- [measured] The worker guard snapshot (run dsv4-t2-20261027T045050Z-1029193) names PID 3197259 in D state for over 10 s, alerted at 22:21:28. The process is gone.
- [measured] Worker journal: at 22:21:05, an interactive sudo session (pts/1) ran `/home/the user account/wf-setup/align-ids.sh` as root. It ran `groupmod` twice (PID 3197250 at 22:21:05: <other project> 1005→1007; PID 3197934 at 22:21:37: tia 1003→1005). No other non-ssh events in that window.
- [inferred] PID 3197259 is the step right after the first `groupmod`, most likely a recursive ownership change of that group's files, which blocks on disk I/O. It is a manual admin action, not this project's work: I have no general sudo, and my Stage 0 work ran only on the leader. It had no effect on serving.
- Same class as the leader's tmpfiles alert of 10-27: a short D-state from system maintenance, latched while serving. The proposal to add an ignore list for such processes still awaits approval.
- 2026-10-29 09:49: the user cleared both alerts and started the default configuration (run dsv4-t2-20261029T164911Z-1572602).
- [measured] Default boot back after I04: healthy at 09:54:34 (about 5.5 min). Both rank-consistency checks passed (first real start with the new `decode` check). Mounts: `dsv4-attention.py`, `dsv4-sparse-attn-indexer.py`; flags `--enable-prefix-caching --async-scheduling`; no DSpark. `tools/boot-4k.sh after-I04`: decode 26.97 tok/s median (26.91–27.05), TTFT 1.7 s. In the normal range (26.7–27.3).

### 2026-10-29 14:50 — I04 investigation (read-only: logs, cache files, DeepGEMM source; no requests, no restart)
- **Correction to the I04 entry** [measured]: "DeepGEMM's JIT cache is not in our persisted runtime-cache mounts" was wrong. `/root/.cache/vllm` is mounted from `/srv/dsv4/runtime-cache/46638857-fi0618-sm121/vllm`, and DeepGEMM uses `$VLLM_CACHE_ROOT/deep_gemm` (`vllm/utils/deep_gemm.py`, `DG_JIT_CACHE_DIR`). It holds 118 kernels, the newest from 2026-10-24.
- **No kernel was compiled at the crash** [measured]: nothing in the cache was written 22:40–22:50; the failure is in loading, not compiling.
- **Failing call** [measured]: our image's vendored DeepGEMM is pinned at `8b1392b` (2026-08-11; vLLM `46638857` `cmake/external_projects/deepgemm.cmake`). Its `csrc/jit/handle.hpp:154` is `cuKernelGetFunction(&kernel, cu_kernel)` in `load_kernel()`, after `cuLibraryLoadFromFile` (l. 141) succeeded. The `_C` binary has the matching strings. `load_kernel` runs on the first use of each kernel in a process, also on a disk-cache hit (`csrc/jit/cache.hpp`: per-process `KernelRuntimeCache`).
- **Why a 17-token prompt needs a "new" kernel** [measured, `csrc/apis/einsum.hpp:178`]: for 1–32 tokens, `fp8_einsum` takes the SM120 swap-AB path, which compiles the token count into the kernel. The cache has einsum kernels for counts 1, 2, 5, 7, 11–19, 22, 23 and 30 (the 17-token one from 2026-10-17), plus the general large-M kernels. vLLM's DeepGEMM warm-up (`model_executor/warmup/deep_gemm_warmup.py`) covers only `fp8_gemm_nt` and the grouped MoE GEMM, not `fp8_einsum`. `tf32_hc_prenorm_gemm` is specialised the same way (split counts 1–48) and is not warmed either.
- [inferred] The crashed process (2 days up) had not run a 17-token step before; its first load of that cached kernel failed. On the 10-24 and 10-26 boots the same prompts ran soon after boot without error. With prefix caching or chunked prefill, the uncached remainder of any prompt can be 1–32 tokens, so first-time loads happen in normal use.
- **Upstream match** [measured]: DeepGEMM issue #443 (open, 2026-09-14): same error at the same line, same `o_proj` → `fp8_einsum` path, on GB10 TP=2, on the first use of that path after 29 h uptime, driver 595.x (ours 610.57.04). Its theory, a load during lazy CUDA-graph capture, does not fit ours [measured]: our only graphs (size 1) were captured at boot. A maintainer says DeepGEMM PR #447 (merged 2026-09-23) replaced this loader; our pin is 14 commits behind it. Every vLLM DeepGEMM pin since `bee95149e` (2026-10-16) is without the old loader.
- **Other changes that evening** [measured, journal and apt history]: an interactive admin session on the leader installed `apptainer` and `nfs-kernel-server`, enabled the nftables `<other project>-guard` service and set up NFS exports (20:25–22:31). No NVIDIA, CUDA or Docker packages changed. [inferred] Unrelated to a CUDA module load.
- **Root cause of NOT_PERMITTED** [hypothesis]: unknown. Two GB10 reports, both on the first load of a kernel after more than a day of uptime, on different drivers.
- **Options:**
  1. Per-boot shape warm-up: right after boot, send prompts of exactly 1–64 tokens (token-ID prompts, `max_tokens` 1) and a few larger sizes, so that every per-count kernel is compiled (if missing) and loaded while the process is young. No image change. It removes this trigger; it does not explain the error.
  2. Durable fix: an image with a newer vLLM and DeepGEMM (≥ 2026-10-16). This is a large change: our patches and all validations must be redone.
  3. Add our data point to DeepGEMM #443 (needs user approval to post).

### 2026-10-29 16:36 — I04 mitigation, step 1: per-boot shape warm-up (`tools/shape-warmup.py`) [measured]
- **What:** a new client that sends 92 `/v1/completions` requests with token-ID prompts of exactly 1–64 tokens plus 28 sizes up to 8,192, `max_tokens` 1. Random IDs, so no prefix-cache hits. Each request's `prompt_tokens` must equal its length. It stops at the first failure and records the DeepGEMM kernels compiled on both nodes. User approved ("go ahead start with step 1"). Run on the live default boot (run dsv4-t2-20261029T164911Z-1572602, about 5 h up), with 0 requests running.
- **Result:** all 92 passed in 115 s; health 200 afterwards. `data/WARMUP/20261029T163638-live-5h/`.
- **New DeepGEMM kernels: 26 per node** (52 in total, identical on both):
  - 17 einsum kernels, for exactly the counts missing from the cache (3, 4, 6, 8, 9, 10, 20, 21, 24–29, 31, 32) plus a large-M one. This matches the prediction from the source.
  - 9 linear-layer GEMM kernels (`fp8_fp4_gemm_1d1d`) at 3, 6, 9 and 10 tokens and one large-M configuration. vLLM's `fp8_gemm_nt` warm-up does not cover every small count either.
  - Compiles took about 1 s each, and all were done by 16:37:06.
- TileLang compiled two `mhc_pre_big_fuse*` kernels during the run on both ranks (`jit_monitor` warnings, 16:36:54 and 16:37:15).
- **One-time 25–30 s cost at 7,168 and 8,192 tokens** (normally about 3 s). Repeated straight after: 3.43, 3.02 and 3.39 s. No JIT cache was written then. [hypothesis] First-time allocation of larger buffers in the process; not investigated. Without the warm-up, a user's first long prefill would pay it.
- [inferred] This process now has every einsum and hc_prenorm count from 1 to 64 loaded, so the I04 trigger cannot recur on those paths during this boot. Steps of 65 to 8,191 tokens use the general large-M kernels, loaded at 80 tokens and above. The warm-up removes the trigger, not the cause of NOT_PERMITTED.
- **Docs:** `docs/operations.md` (Start: run `shape-warmup.py`, then `boot-4k.sh`, after every start), README (tools), `data/README.md` (WARMUP row).
- **Next:** step 2, a long-lived load canary to reproduce NOT_PERMITTED outside the server; step 3, a newer DeepGEMM as an opt-in mount.

### 2026-10-29 17:46 — I04 step 2: kernel-load canary started (`tools/dg-load-canary.py`, `tools/dg-canary.sh`) [measured]
- **Question:** does a first-time kernel load fail with NOT_PERMITTED once a CUDA process has been alive long enough, outside vLLM? (I04 at about 49 h, DeepGEMM #443 at 29 h.)
- **Design:**
  - One container, `dsv4-dg-canary`, on the leader, using the serving image, no network, and the DeepGEMM cache mounted read-only.
  - It creates the primary context through torch and runs a small matmul every 60 s.
  - Every 600 s it loads three cached cubins as new libraries with DeepGEMM's exact call sequence (`handle.hpp` l. 141–154): `cuLibraryLoadFromFile` → `cuLibraryGetKernelCount` (must be 1) → `cuLibraryEnumerateKernels` → `cuKernelGetFunction`. The three are the I04 kernel (einsum, 17 tokens), a linear-layer GEMM and an hc_prenorm GEMM.
  - It never unloads (as DeepGEMM) and never stops on an error, so the log also shows whether a failure persists.
  - Kernels are loaded, not launched (I04 failed at the load).
- **Checks before the real run:**
  - 5-s self-test: all four calls ok, context current, 249 MiB GPU memory.
  - Negative checks: a missing file gives `CUDA_ERROR_FILE_NOT_FOUND (301)`. A non-cubin file loaded "ok" with 0 kernels, so I added DeepGEMM's kernel-count check; it now reports "kernel count 0, expected 1".
  - The self-test container is kept as `dsv4-dg-canary-selftest-20261029` (stopped).
- **Real run:** started 17:46:30 (`data/CANARY/20261029T174630-boot-20261029/`); first round ok. Server health 200 throughout.
- Docker ignored `--memory 4g` on this kernel ("does not support memory limit capabilities"); the canary's memory shows in `canary.jsonl` (MemAvailable) and `nvidia-smi`.
- **Leader MemAvailable while serving is 14.5 GiB** after the warm-up and with the canary, against about 21.7 GiB in earlier boots [measured now; earlier figure from the research update]. It is above the guard's 6 GiB floor. [inferred] The DSpark memory estimate (16 GiB idle, 11 GiB at the 1M peak) assumed 21.7 and must be rechecked before Stage 1.
- **Procedure:** the canary is a GPU process, so the start preflight would list it. `docs/operations.md` now says to stop it before a restart (`tools/dg-canary.sh stop`).
- **Reading the result:**
  - The canary fails at some uptime: the bug is reproduced outside vLLM. Step 3 (newer DeepGEMM) is then tested against the same canary.
  - It passes beyond 49 h: the trigger needs something in the serving process (load, memory, many loaded modules). Next would be a canary that also launches kernels or runs inside the server's container.

### 2026-10-29 18:10 — Leader memory headroom lower on this boot [measured / inferred]
- [measured] Boot itself was the same as earlier boots: "Model loading took 73.85 GiB" and "Initial free memory 111.06 GiB" (10-26/10-27 boots: 111.4–111.8). KV fixed at 10.5 GiB.
- [measured] MemAvailable at 09:55 (boot-4k `.mon`): leader 20 GiB, worker 23 GiB. At 17:46–18:06 (canary log, `/proc/meminfo`): leader 14.5–14.7 GiB, worker 19 GiB. `nvidia-smi`: Worker_TP0 95,742 MiB, canary 249 MiB. Leader RSS: vLLM worker 5.0 GiB, API server 0.9, engine core 0.8, canary python3 0.8.
- [inferred] Both ranks lost about 4 GiB between 09:55 and 17:46. The canary accounts for about 1 GiB more on the leader. In between came Velvet's requests and the shape warm-up with prompts up to 8,192 tokens. [hypothesis] PyTorch's caching allocator keeps the larger activation buffers reserved after the biggest prefill; not verified.
- Earlier boots: about 20–22 GiB idle, with dips to 15–17 GiB only during long requests (E07, E12, final benchmark).
- **Next:** at the next boot, record MemAvailable and `nvidia-smi` used memory after boot, after the 4K check, after the warm-up and after a 64K request, on both nodes.

### 2026-10-29 18:22 — DSpark Stage 1 step 1 repeated: reference with DSpark off, all rungs passed [measured]
- **Run:** `tools/dspark-ladder.sh ref-off check tiny 4k acc 65536` on the default boot (run dsv4-t2-20261029T164911Z-1572602) after the shape warm-up, with the canary running. User: "can we resume decode work". `data/DSPARK/20261029T182207-ref-off/`.
- **Results:**
  - check, tiny (10/10 "Paris. …"), 4k (27.04 / 27.03 / 26.89 tok/s), acc (the 52 prompts that crashed I04), 65536 (65,873 prompt tokens, TTFT 29.4 s, decode 27.04 tok/s, code found).
  - The ranks agreed after every rung (up to 19,525 eager collectives). Health 200 afterwards.
- **Accuracy reference:** `gemv-acc.py compare` against `patch-on-26h-20261025T141747.json` (same configuration, 10-25 boot) gives **identical 54/54, mean |Δlogprob| 0.00000**, accuracy 41/52 both. The new reference for DSpark is `data/GEMV/dspark-off-ref-off-20261029T182406.json`.
- **I04 mitigation check:** the acc rung, which crashed the engine on 10-28, passed after the shape warm-up. [inferred] One pass is consistent with the mitigation, not proof; the canary carries on.
- **Memory (new per-rung logging):**
  - Unchanged through check, tiny, 4k and acc: leader 14.6 GiB / GPU 95,991 MiB; worker 19.0 GiB / 95,742 MiB.
  - **After the 64K request, GPU memory stayed 1,960 MiB higher on both ranks** (leader 97,951 MiB, MemAvailable 13.0 GiB; worker 97,702 MiB, 17.1 GiB). The 8K warm-up prompts had not raised it further, because the 64K request was larger than anything earlier on this boot.
  - [inferred] This supports the hypothesis that vLLM/PyTorch keep buffers sized by the largest request seen. Each new longest context costs free memory for the rest of the boot.
  - [inferred] For DSpark: after a 1M request, idle headroom will be lower than the post-boot figure, so the 1M rung's memory must be judged from the ladder's per-rung lines, not from the boot figure.
- **Changes in this step:**
  - `start-dsv4-default.sh`: the preflight exempts only the container `dsv4-dg-canary` with label `dsv4.canary=I04` and GPU processes in its cgroup, and reports it on stderr. Everything else still blocks. Tested standalone: canary skipped, server still listed. Backup `.backups/start-dsv4-default.sh.bak-20261029-canary`.
  - `tools/shape-warmup.py`: with DSpark on it uses `max_tokens` 8 (draft and verify kernels), `ignore_eos`, and records memory before and after (`memory.json`).
  - `tools/dspark-ladder.sh`: logs MemAvailable and GPU memory on both nodes at the start and after every rung.
  - `docs/operations.md`, `docs/dspark-experiment.md` (status, memory note, warm-up after every start), `tools/dg-canary.sh` header.
- **Next:** Stage 1 step 2 onward (restart with DSpark arm A) needs a window agreed with Velvet, with Velvet reachable, and the user typing `START DSV4 T2`.

## 2026-10-30 08:20 PDT: DSpark Stage 1 step 3 (arm A start) and warm-up; stop rule 3 broken

- Step 2/3 [measured]: default run dsv4-t2-20261029T164911Z-1572602 stopped (`launch-dsv4.sh down`; guards left 0/0), alerts cleared on both nodes. The first start attempt (run …T145745Z-1855729) got no DSV4_* variables (they were typed on a separate line; banner said "speculative decoding off") and did not create containers. Arm A run dsv4-t2-20261030T145939Z-1857765: args `--speculative-config {"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"} --no-enable-prefix-caching --no-async-scheduling`; no KeyError, "DSpark draft model loaded: 97 params"; healthy 08:06:45 (about 5 min). Canary left running by the preflight, as designed.
- Memory right after boot [measured]: leader MemAvailable 14.7 GiB, worker 11.0 GiB; GPU 95,528 MiB per rank (default boot yesterday: about 20 GiB free per node, so DSpark costs about 5-9 GiB per node).
- Shape warm-up (`data/WARMUP/20261030T080702-A/`) [measured]: ok, 92/92 lengths, max_tokens 8, 512 s, 26 new DeepGEMM kernels per node. GPU 95,785 -> 104,983 MiB (leader) and 95,528 -> 104,726 MiB (worker): +9.2 GB per rank, kept after the warm-up. MemAvailable leader 14.9 -> 6.3 GiB, worker 11.3 -> 9.7 GiB (lowest during the run: same). Leader after: MemFree 6.8 GiB, Cached 2.8 GiB, Shmem 2.5 GiB, no swap.
- Stop rule 3 (MemAvailable >= 10 GiB on both nodes) is broken on both nodes before any ladder rung; the leader is 0.3 GiB above the guard's 6 GiB alert floor. No ladder rung was run.
- Why the leader drops 8.6 GiB but the worker only 1.6 GiB for the same +9.2 GB GPU growth is not explained [hypothesis: the worker's MemAvailable before the warm-up undercounted reclaimable memory, or the GPU figure includes memory the worker had already committed].
- [inferred] The +9.2 GB is allocator cache from the largest warm-up steps (8,192-token prefill with the DSpark drafter and verify), kept by the caching allocator, like the +1.96 GB after the 64K request on 2026-10-29. Arm A with the current KV cache (10.5 GiB) and prefill chunk (8,192) does not fit the 10 GiB floor once a full prefill chunk has run.
- Next: recommendation to the user is rollback to the default configuration. Options for a later arm A: smaller prefill chunk for the experiment, smaller KV cache (shorter max context), or measuring how much of the 9.2 GB is the drafter.

## 2026-10-30 12:00 PDT: rollback to default after arm A; memory comparison

- Rollback [measured]: arm A run …T145939Z-1857765 stopped at about 11:49 (guards left 0/0), alerts cleared, default start run dsv4-t2-20261030T184928Z-1931992 (`--enable-prefix-caching --async-scheduling`, no speculative config), healthy 11:54:46. Canary left running (95+ rounds, 0 failed). No user request reached arm A: 92 requests, all from the warm-up.
- Warm-up `data/WARMUP/20261030T115456-rollback/` [measured]: ok 92/92 in 40 s, 0 new kernels. 4K check (`boot-4k.sh rollback`): decode median 26.77 tok/s (26.75-26.79), TTFT 1.7 s, within the expected 26.7-27.3.
- Memory, same boot procedure, per rank [measured]:

  | | GPU after boot | GPU after warm-up | warm-up growth | leader / worker MemAvailable after warm-up |
  |---|---|---|---|---|
  | default | 90,111 MiB | 97,333 MiB | +7.2 GB | 13.9 / 18.2 GiB |
  | arm A (DSpark k=5) | 95,785 MiB | 104,983 MiB | +9.2 GB | 6.3 / 9.7 GiB |

  DSpark costs +5.7 GB at boot and +7.7 GB after the warm-up, per rank. Correction to 08:20 [inferred]: most of the warm-up growth (7.2 of 9.2 GB) is not DSpark; the default server keeps it too, after the 8,192-token steps. Default after-boot free memory is 19.8 / 24.1 GiB (the "about 20 GiB" figure was the leader).
- [hypothesis] The kept +7.2 GB scales with the prefill chunk (8,192), so a 4,096 chunk would roughly halve it and give arm A about 3.5 GB more per node. To test: one start with the smaller chunk, warm-up, compare GPU after warm-up.
- The worker/leader asymmetry under arm A (MemAvailable -1.6 vs -8.6 GiB for the same +9.2 GB) is not repeated here (both -5.9 GiB for +7.2 GB); still unexplained.

## 2026-10-30 13:05 PDT: DSpark arm A with 4,096-token prefill chunks: memory fits; 4K stopped on acceptance

- Start [measured]: run dsv4-t2-20261030T195518Z-1983691, `DSV4_SPEC=on DSV4_PATCH=m1 DSV4_ASYNC=0 DSV4_PREFIX_CACHE=0 DSV4_MAX_BATCH=4096` (Velvet agreed the window). Args `--max-num-batched-tokens 4096 --kv-cache-memory-bytes 9663676416`, dspark k=5, prefix caching and async off. Healthy 13:01:23; "DSpark draft model loaded: 97 params"; no KeyError.
- Memory [measured]: after boot leader 17.3 / worker 21.6 GiB MemAvailable, GPU 93,661 / 93,402 MiB. Warm-up `data/WARMUP/20261030T130136-A-4096/` ok 92/92 in 82 s, 0 new kernels; GPU +4.6 GB per rank (8,192 chunks: +9.2 GB); after warm-up leader **12.8** / worker **17.1** GiB. Stop rule 3 holds. The 13:00 hypothesis (kept memory scales with the prefill chunk) is supported: growth halved with half the chunk.
- Ladder `data/DSPARK/20261030T130305-A4096-short/` [measured]:
  - check: ranks agree.
  - tiny (temperature 0, "The capital of France is", 32 tokens x 10): 10/10 identical, correct; acceptance **0.489** (220/450), 3.44 tokens per step; ranks agree; lowest MemAvailable 12 GiB.
  - 4k (ctxbench 4096 x 512 x 3): decode **27.71 / 26.33 / 29.52** tok/s (DSpark off today: 26.77); acceptance **0.274** (887/3240), 2.37 tokens per step -> **stop rule 4**, ladder stopped, server left running.
  - Accepted tokens per draft position, cumulative incl. tiny: 647 / 370 / 197 / 101 / 62.
- Analysis:
  - [measured] ctxbench's prompt is a log of random words from a 20-word list and sampling is temperature 0.6, so the continuation is close to unpredictable.
  - [inferred] The low 4K acceptance is a property of this synthetic prompt, not a draft-loader defect: the per-position decay is smooth (about 0.5-0.6 per position), and the natural-text greedy rung reached 0.49. Rule 4 was written to catch a broken loader (near-zero acceptance); ctxbench is the wrong workload for it.
  - [inferred] Cost per DSpark step: 1 / 26.8 tok/s = 37 ms per plain decode step; with 2.37 tokens per step at about 27.8 tok/s, one DSpark step (5 draft + 6-token verify) takes about 85 ms, 2.3x a plain step. At that cost DSpark breaks even at about 2.3 tokens per step and needs high acceptance to gain. Where the 85 ms goes is not measured.
- Next: an `acc` rung (52 natural prompts, greedy) gives realistic acceptance, the output comparison with ref-off, and the break-even check; then a step-time profile of draft vs verify.

## 2026-10-30 13:20 PDT: DSpark arm A (4,096 chunks): accuracy rung and decode speed on natural prompts

- acc rung `data/DSPARK/20261030T131455-A4096-acc/` [measured]: 41/52 correct (ref-off 41/52); identical outputs 49/54 against `data/GEMV/dspark-off-ref-off-20261029T182406.json`, first divergences at tokens 1, 1, 8, 29, 52, mean |dlogprob| 0.019 (max 0.60); acceptance **0.432** (462/1070), **3.16** tokens per step; ranks agree; MemAvailable lowest 12 GiB. Note two changes against the reference (DSpark and 4,096 chunks).
- New tool `tools/natbench.py` [measured]: 3 natural chat prompts (technical explanation, code, story), streaming, 512 tokens, ignore_eos. Data `data/DSPARK/20261030T1316-A4096-natural/`.

  | prompt | temp 0 | temp 0.6 |
  |---|---|---|
  | TCP explanation | 46.98 | 35.63 |
  | Python CSV code | 50.59 | 49.32 |
  | lighthouse story | 29.82 | 29.52 |

  Over the 6 requests: acceptance 0.376 (2010/5345), 2.88 tokens per step.
- [inferred] Against about 26.8 tok/s with DSpark off (4K ctxbench, today), DSpark gives about +75-90 % on technical and code text and about +10 % on a story. Not yet measured: the same natbench prompts with DSpark off (plain decode speed is assumed content-independent; to confirm after rollback), and long context with DSpark.

## 2026-10-30 14:52 PDT: DSpark arm A (4,096 chunks): 64K rung passes

- Velvet agreed to extend the window for this test (the original hour had ended at about 13:55; no Velvet requests reached arm A, 165 requests in total, all ours).
- `data/DSPARK/20261030T145155-A4096-64k/` [measured]: 65,873 prompt tokens, TTFT **31.8 s** (ref-off with 8,192 chunks, 2026-10-29: 29.4 s), decode **37.68 tok/s** (ref-off: 27.04), hidden code found; acceptance 0.440 (33/75 draft tokens), 3.20 tokens per step; NCCL ranks agree (258,818 eager collectives); lowest MemAvailable 11 GiB.
- Memory after the request: leader 11.0 / worker 15.4 GiB, GPU 99,989 / 99,728 MiB (+1.76 GB per rank kept after the 64K request, as with DSpark off on 2026-10-29: +1.96 GB).
- [inferred] Decode figure rests on a short answer (75 draft tokens, about 15 DSpark steps), so it is a small sample. TTFT +8 % against ref-off mixes two changes (4,096 chunks and DSpark). Leader now 1 GiB above the stop-rule floor, so 256K and larger need a check of where the kept memory goes before they run.
- Next: rollback to the default (user), then warm-up, 4K check and `tools/natbench.py` with DSpark off for the same-prompt comparison.

## 2026-10-30 14:58 PDT: DSpark arm A (4,096 chunks): 256K rung stopped by the memory watchdog; tests paused

- User: "we have time and access … don't worry about sparks being down", so the 256K rung ran on the same arm A server.
- `data/DSPARK/20261030T145350-A4096-256k/` [measured]: start leader 10.9 / worker 15.4 GiB MemAvailable. During prefill the leader fell to 6 GiB and then 5 GiB at 14:57:52 (worker 10 GiB); the ladder watchdog killed the client and stopped (exit 4). No result, no decode figure. vLLM then showed 0 running requests (the disconnect aborted the request).
- After [measured]: leader MemAvailable 5.7-6.0 GiB, worker 10.8 GiB; leader GPU 105,048 MiB (+5.1 GB kept since the 64K rung, +11.4 GB since after the warm-up). Server still healthy (200).
- Guard [measured]: the leader has a latched `ALERT` "D-state>10s" dated 14:09:21 PDT, in an idle period between the natbench run (about 13:20) and the 64K rung (14:51); its cause is not investigated yet. The guard did not stop the server.
- [inferred] With DSpark, memory kept by the allocator grows with context length (64K +1.8 GB, 256K +5.1 GB more, per rank), on top of DSpark's fixed +5.7 GB. On the default server 1M ran with the leader at 16 GiB lowest, so the growth with context exists there too but fits; with DSpark it does not fit beyond 64K on the leader. 660K and 1M are not possible in this configuration.
- User asked to stop the tests for now (14:59). No test client is running. The arm A server is still up and needs the rollback (human), plus clearing the latched alert.

## 2026-10-30 19:10 PDT: where the long-context memory goes with DSpark (read-only analysis)

- State [measured]: arm A run …T195518Z-1983691 still serving, idle; leader MemAvailable 5.6 GiB, worker 10.6 GiB; leader ALERT (D-state>10s, 14:09:21) still latched.
- 256K memory curve [measured, `1-262144.mon`]: leader 10 GiB at start, 7 GiB after about 1 min, 6 GiB from about 2 min, 5 GiB at 4 min (watchdog). The fall is gradual while prefill passes the longest context seen before (64K), i.e. it grows with context.
- Default server at 256K, earlier boots [measured, E11/E14]: leader lowest 14 GiB from about 21 GiB, about 7 GB of growth; at 1M lowest 16 GiB [E12b, E15]. So the target model alone already needs about 6-7 GB of transient memory at long context, which does not grow further from 256K to 1M. [inferred] This is not DSpark-specific.
- DSpark draft model [measured, `vllm/models/deepseek_v4/nvidia/dspark.py`]: 3 full `DeepseekV4DecoderLayer`s with their own `topk_indices_buffer` (max_num_batched_tokens x index_topk int32) and sliding-window context KV written per prefill chunk from the target's hidden states. Nothing in it is obviously sized by context length.
- Allocator [measured]: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` is set on purpose in `node-launch.sh` (step-1 hardening 2026-10-11: "expandable segments fragment unified memory under long-context KV growth").
- [hypothesis] The PyTorch caching allocator keeps every block it reserved (warm-up +4.6 GB, 64K +1.8 GB) and these cached blocks are not reusable for the larger 256K buffers, so each new longer context adds on top of what is already kept. Under this hypothesis a fresh arm A boot running 256K first would need about 7 GB, from 17.3 GiB, leaving about 10 GiB.
- Proposed test (one restart): fresh arm A (4,096 chunks), then 256K first (before the warm-up and before any other long request), recording memory; then 64K; then the warm-up. If 256K fits on a fresh boot, the problem is retention between requests, not peak need.

## 2026-10-30 19:45 PDT: fresh arm A boot, 256K first: passes, but memory does not meet the 10 GiB rule

- Restart by the user (alerts cleared): run dsv4-t2-20261031T023556Z-2097242, same arm A settings (4,096 chunks, KV 9 GiB, DSpark k=5, async and prefix caching off). Healthy 19:41:35. KV capacity 1,747,385 tokens (1.67x of 1M).
- Memory at boot [measured]: leader 14.7 GiB, worker 21.5 GiB (the 13:01 arm A boot had 17.3 / 21.6; the leader difference is not explained; a second Claude session and Velvet's `pi` also run on the leader now).
- 256K as the first request, no warm-up before it (`data/DSPARK/20261030T194139-A4096-fresh-256k/`) [measured]: 261,619 prompt tokens, TTFT **218.2 s** (1,199 tok/s; default with 8,192 chunks and no DSpark: 163-170 s), decode **45.01 tok/s**, code found. Leader fell 14 -> 7 GiB (lowest 7), worker 21 -> 12 GiB; leader GPU 93,665 -> 102,829 MiB (+9.2 GB). The ladder stopped on rule 3 (7 < 10 GiB) after the rung completed.
- The 19:10 hypothesis (retention between requests is the whole problem) is **rejected** [measured]: 256K alone needs about 7.5 GiB of leader MemAvailable and +9.2 GB GPU per rank on a fresh DSpark boot (default server, earlier boots: about 7 GB). Retention adds to it (warm-up +4.6 GB, 64K +1.8 GB), so the combination fails.
- Budget on the leader [inferred]: boot 14.7-17.3 GiB, minus about 7.5 GiB for a long request, minus about 4.6 GB kept from the warm-up, leaves 2.6-5 GiB, below both the 10 GiB rule and the guard's 6 GiB floor. About 5-7 GB per node must be found for DSpark at long context with the warm-up.
- Guard [measured]: a new leader ALERT "residual_growth>8GiB/10s+psi_stall" latched at 19:41:33, two seconds before /health turned 200, i.e. at the boot-to-serving switch. Did not stop the server. Not yet investigated.
- Candidates: (1) smaller KV cache: 9 GiB gives 1.67x of 1M; one request needs 1.0x, so about 6.5 GiB (expected about 1.26M tokens if linear, to be measured) frees about 2.5 GiB per node; (2) warm-up lengths capped at the 4,096 chunk (lengths above it only repeat 4,096-token steps but may keep extra blocks); (3) whether a fixed reserve such as the KV for draft layers can shrink.

## 2026-10-30 20:52 PDT: arm A with KV 6.5 GiB: 256K and 1M pass with DSpark

- Start (user, alerts cleared): run dsv4-t2-20261031T032732Z-2140184, `DSV4_SPEC=on DSV4_PATCH=m1 DSV4_ASYNC=0 DSV4_PREFIX_CACHE=0 DSV4_MAX_BATCH=4096 DSV4_KV_CACHE_BYTES=6979321856`. Healthy 20:33:11, no ALERT. KV capacity **1,261,879 tokens (1.20x of 1M)**, linear with the bytes as predicted. Boot memory: leader **19.6** / worker 24.1 GiB.
- 256K first (`data/DSPARK/20261030T203317-A4096-kv65-256k/`) [measured]: 261,619 tokens, TTFT **150.0 s**, decode 33.07 tok/s, code found; lowest leader MemAvailable **10 GiB** (rule 3 met); acceptance 0.250 on 120 draft tokens (24 steps) tripped rule 4. [inferred] Rule 4 on such a small sample is noise: the same prompt gave 45.0 tok/s at 19:45. TTFT 150 s against 218 s on the 19:41 boot with the same settings except KV 9 GiB; not explained.
- 1M (`data/DSPARK/20261030T203611-A4096-kv65-1m/`) [measured]: 1,036,267 tokens, TTFT **872.2 s** (1,188 tok/s; default 8,192 chunks, split indexer: 813.7-820.3 s), decode **34.57 tok/s** (default 1M: 24.76, E07.6), code found (39623663, same as E12b). Leader 10 -> 9 GiB lowest (rule 3 stop after the rung), worker 15 GiB. Rank check after it (`…A4096-kv65-after1m`): NCCL ranks agree (60,167 eager collectives).
- Warm-up capped at 4,096 (`WARMUP_MAX_LEN=4096`, new option in `tools/shape-warmup.py`; `data/WARMUP/20261030T205119-A-kv65-cap4096/`) [measured]: ok 88/88 in 69 s, 0 new kernels, memory unchanged (leader 9.9 GiB, +44 MiB GPU): after long requests the warm-up reuses blocks already kept.
- [inferred] With KV 6.5 GiB, DSpark serves 1M on 2x GB10, correctly, with the leader at about 9 GiB lowest in the order 256K -> 1M -> warm-up. Still open: the real order (boot -> warm-up -> long request), where the warm-up's blocks were not reused by 256K on the 13:01 boot. To be measured at the next boot (arm B).

## 2026-10-30 21:31 PDT: arm B start failed: KV 6.5 GiB is too small for 1M with async scheduling

- Start (user): run dsv4-t2-20261031T042027Z-2199853, arm A settings plus `DSV4_ASYNC=1` (KV 6979321856 bytes, 4,096 chunks). The engine failed at KV-cache setup, 04:26:03 UTC [measured]: `ValueError: To serve at least one request with the model's max seq len (1048576), (6.95 GiB KV cache is needed, which is larger than the available KV cache memory (6.5 GiB). … estimated maximum model length is 923648`. Leader exited (1); the worker was stopped by leaderwatch (exit 0); the leader guard latched "startup guard/readiness failure". No requests ran.
- [inferred] With async scheduling and DSpark, vLLM's per-request KV requirement for 1M is 6.95 GiB, while with async off the same 6.5 GiB gave 1,261,879 tokens (1.20x). Why async changes the requirement is not established [hypothesis: extra lookahead slots for the draft tokens of the next step].
- Next: arm B with KV 7.25 GiB (7,784,628,224 bytes), 0.75 GiB more per node than arm A; memory comparison with arm A must allow for it.
- Housekeeping: from today the commit and export scripts no longer add a Co-Authored-By line (user environment instruction).

## I05 — 2026-10-30 22:10:55: leader stopped dead during the arm B 256K rung; down about 20.5 h (investigated 2026-10-31 21:20)

- **Run:** dsv4-t2-20261031T045856Z-2217937, arm B (DSpark k=5, async **on**, prefix caching off, 4,096 chunks, KV 7,784,628,224 bytes = 1,093,193 tokens, 1.04x). Healthy 22:04:45.
- **Before the stop** [measured]:
  - capped warm-up ok (`data/WARMUP/20261030T220452-B-cap4096/`): +4.5 GB GPU, leader 19.0 -> 14.5 GiB (the cap did not reduce the kept memory, against +4.6 GB uncapped);
  - short ladder `…220602-B-short`: ranks agree; tiny 10/10, acceptance 0.489; 4K 30.44 / 29.02 / 29.89 tok/s (arm A 27.71 / 26.33 / 29.52), acceptance 0.274 -> rule 4 stop as in arm A;
  - acc `…220725-B-acc`: 41/52, identical 49/54 to ref-off, acceptance 0.432, ranks agree;
  - natbench `…2208-B-natural`: temp 0: 43.87 / 49.73 / 29.37 tok/s (arm A 46.98 / 50.59 / 29.82); temp 0.6: 37.59 / 42.62 / 23.33 (arm A 35.63 / 49.32 / 29.52);
  - 64K `…220936-B-65536`: TTFT 32.1 s, decode 34.16 tok/s, code found, lowest leader 12 GiB; rule 4 stop (65 draft tokens), so no NCCL check after it.
- **The stop** [measured]:
  - 256K rung started 22:10:11 (`…221011-B-262144`). Leader MemAvailable 12 GiB at the last monitor sample (22:10:42); worker 17 GiB.
  - Both ranks' NCCL logs end at the same op: AllReduce opCount 4222b, count 16,760,832 (one 4,096-token prefill chunk). Leader log last written 22:10:55. No rank divergence.
  - Worker kernel 22:10:56: `mlx5_core … enp1s0f0np0: Link down` and `enP2p1s0f0np0: Link down`, both CX7 ports at once. Then NFS to 192.168.200.10 timed out from 22:14:35 on (worker guard ALERT "D-state>10s" at 22:14:47, the NFS mount `<shared folder>`).
  - Worker leaderwatch: /health failures from 22:11:10; after 18 it stopped the worker at 22:15:25 (exit 0), by design.
  - Leader: the journal of boot 3c4d4546 ends at 22:10:16 with nothing unusual; **no kernel message, no NVRM/Xid, no hung-task trace, no OOM**. `last -x`: session "crash". The next boot is 2026-10-31 18:39:17 (a person restarted it; not recorded who). pstore is not readable without root.
  - Leader thermal log (30 s samples): 22:09:27 77 °C 45 W; 22:09:57 81 °C 68 W; 22:10:27 **86 °C, 73.7 W**, 96 % util, no throttle flags. Earlier tonight with the same kind of load: arm A fresh 256K max 86 °C / 76 W; arm A 1M max 88 °C / 85 W; both completed.
  - sar 22:00-22:10 on the leader: MemFree 6.5 GiB, page cache 10.2 GiB at 22:10:01; heavy kswapd scanning in that interval (includes the boot's weight load).
- **Kernel-load canary**: killed by the stop at 28.3 h uptime (171 rounds, 0 failures); the 49 h point was not reached.
- **Analysis:**
  - [measured] The leader stopped within about 1 s of its last NCCL op, with both CX7 links dropping and no kernel log. A software hang (deadlock, OOM, GPU fault with Xid) normally leaves the NIC links up and usually logs something; I01 (network deadlock) left links up and logged hung tasks.
  - [hypothesis] A hardware-level stop of the leader: power or thermal protection, or a SoC/firmware hang, at full GPU load (86 °C and rising, 74 W). Same load passed twice tonight at up to 88 °C / 85 W, so it is not a simple temperature limit.
  - [hypothesis, weaker] Memory pressure: MemFree 6.5 GiB with 10 GiB page cache while 256K prefill grew GPU allocations; MemAvailable was 12 GiB, and earlier pressure stalls (E02/E05) logged D-state and PSI, not silence.
  - Not distinguishing: async scheduling. The stop happened under arm B, the first time async ran with DSpark at long context; with one event, a link to async cannot be shown or excluded.
- **Consequence:** the model was offline from 22:10:55 to at least the reboot at 18:39 the next day, and is still not started.
- **Needed:** who restarted the leader and what the leader showed (lights, fans, display, power state); root to read pstore / BMC or firmware event logs if GB10 keeps them; whether Velvet or tia saw anything.

### I05 — deeper investigation (2026-10-31 21:30-22:00, read-only; model up, no tests)
- **Same signature as Velvet's September freezes** [measured, `/srv/dsv4/live/diagnostics/gb10-wedge-evidence-20260923.md`]: three hard freezes of the leader on 2026-09-23 (17:14, 19:03, 22:10 PDT) "with zero log output", during weight loading or heavy inference bursts. Velvet's traced mechanism (from the cases that unwound): `VLLM::Worker_TP` in the NVIDIA driver's `memdescAlloc` → `__alloc_pages_direct_compact` → page migration → `arm_smmu_tlb_inv_range_asid`, holding the driver's global lock; "on unified memory the livelock can take the whole kernel down". Velvet ruled out driver (580 and 610), kernel (6.17 and 7.0), thermal (81 °C / 77 W peak, freezes also at 12-18 W) and memcg. "All three hard freezes were on the leader."
- **Conditions at I05 match** [measured, sar]: leader MemFree 6.5 GiB with 10.2 GiB page cache at 22:10:01; a 256K prefill then needs about 7-9 GB of new GPU allocations, so the driver must allocate below the free pool, i.e. reclaim/compaction in the allocation path. Direct reclaim (`pgscand`) is non-zero in that interval. The arm A 1M run at 20:36-20:51 had the same state (MemFree 3-4 GiB, cache 10 GiB) and completed, consistent with Velvet's "either unwinds after minutes or hard-freezes".
- **Leader/worker asymmetry, still present** [measured]:
  - Kernel command line: the worker has NVIDIA's platform parameters `iommu.passthrough=0 pci=pcie_bus_safe initcall_blacklist=tegra234_cbb_init`; the leader has none. Leader IOMMU default domain: Passthrough; worker: Translated, lazy TLB invalidation. Velvet flagged this on 09-23 as possibly relevant; not changed since.
  - Packages: worker has `nvidia-spark-grub-pci` and `nvidia-spark-initcall-bl` (which install two of those parameters), `dgx-spark-mlnx-hotplug`, `nvidia-spark-mlnx-firmware-manager` 5.0.8; the leader has none of the first three and firmware-manager 1.0.4. DGX OS: leader `dgx-release` 7.2.3 / OTA meta 25.06.1 (set up 2025-09-12), worker 7.5.0 / 26.03.1; candidate in the leader's apt lists: 7.6.0 / 26.09.2.
  - Hardware: leader is an NVIDIA DGX Spark (Founders Edition, AMI BIOS 5.36_0ACUM018, 2025-08-06); worker is an ASUS GX10. Firmware is vendor-specific, so versions are not directly comparable.
- **Pending firmware on the leader** [measured, `fwupdmgr get-updates`, cached metadata], all "Urgency: High": DGX Spark Embedded Controller 0x03000508 -> 0x03000d07; DGX Spark SoC firmware 0x02009b0b -> 0x02009e0f; DGX Spark **USB-C Power Delivery controller** 0x00000516 -> 0x00000519. Their release notes were not available offline; what they fix is not known.
- **Why no evidence was captured** [measured]: `crashkernel=1G-:0M` (no kdump), "watchdog: Hard watchdog permanently disabled" (no NMI lockup detector), `/var/lib/systemd/pstore` empty, `/sys/fs/pstore` needs root. An SBSA generic watchdog exists (ACPI GTDT) but nothing arms it, so a hung leader stays hung until a person power-cycles it (20.5 h here).
- **Assessment:**
  - [inferred] Most likely I05 is the September leader-only hard freeze (driver allocation + compaction + SMMU invalidation livelock), triggered by a large GPU allocation while free memory was low and the page cache full. DSpark at long context makes this more likely because it runs the leader closer to the edge (less free memory, larger allocations), not because of a DSpark-specific bug.
  - [hypothesis] The firmware gap (EC, SoC, USB-C PD, all High) is a second candidate, in particular for "links down at once"; it cannot be separated from the first without the update.
- **Proposals (need root, a reboot, and Velvet's agreement; not done):**
  1. Bring the leader to the worker's platform level: DGX OS OTA, `nvidia-spark-grub-pci`, `nvidia-spark-initcall-bl`, the `iommu.passthrough=0` drop-in, and the three pending firmware updates.
  2. Arm the hardware watchdog (systemd `RuntimeWatchdogSec`) so a hard freeze reboots the leader by itself, and enable kdump or pstore capture so the next one leaves evidence.
  3. Until then, operationally: drop the page cache (`gb10-reclaim`) before long-context requests, keep DSpark long-context tests paused, and avoid running the leader with MemFree below about 10 GiB.

### I05 — correction and new evidence (2026-10-31 22:10, read-only)
- **Correction to the deeper investigation above:** the timing argument ("the freeze falls in the window where 256K needs new memory") does not hold. [measured, leader NCCL log] The 256K prefill had completed **11 chunks of 4,096 tokens and was in layer 3 of chunk 12** (about 47K tokens) at the last logged op, i.e. still below the 64K already reserved by the previous request. [measured, per-run allocator observer, 1 s samples, last sample on disk 22:10:32 UTC 05:10:32] Up to 23 s before the stop: MemFree 5.6 GiB, page cache 10.2 GiB, PSI 0, no allocation stalls, no compaction stalls, no direct reclaim, Worker_TP0 GPU memory flat at 97,936 MiB, 85 °C / 71 W. So memory compaction was **not** active in the last recorded seconds; the memory-livelock explanation is weakened for I05.
- **Comparison** [measured, observer]: on the 19:41 fresh arm A boot (KV 9 GiB, MemFree 5.8 GiB, cache 11.8 GiB at the start of 256K), the GPU growth phase (02:42-02:44 UTC) ran a compaction storm: PSI full up to 81 %, up to 107 M pages migrate-scanned per second, GPU power down to 17-19 W while waiting; it completed. On the 20:33 boot (KV 6.5 GiB, MemFree 12 GiB) the same growth needed almost no compaction.
- **Why MemFree is low on DSpark boots** [measured]: the launcher's post-load reclaim runs at "Loading weights took" (05:03:34-44 UTC); the DSpark draft model then loads from the 155 GiB checkpoint again (05:03:36-05:04:20, "DSpark draft model loaded"), and the page cache refills from 3.5 to 10 GiB in about 14 s. With DSpark off there is no second load.
- **The leader lost power; it did not merely freeze** [measured, worker kernel log, every CX7 link event since 2026-10-21]:
  - I01 (2026-10-22): leader power-key shutdown at 17:20:11 -> worker "Link down" on both ports at 17:20:15 -> "Link up" 17:20:46 as the leader restarted.
  - I05: "Link down" on both ports at 22:10:56 -> next "Link up" **2026-10-31 18:38:55**, 22 s before the leader's kernel started (18:39:17). The links stayed down for about 20.5 h.
  - [inferred] A hung kernel leaves the ConnectX-7 powered and its links up (the NIC firmware keeps the link); links that drop at once and stay down until 22 s before the next boot mean the leader lost power at 22:10:55 and stayed off until someone switched it on. This fits "no log, no panic, no pstore". The worker (same site) stayed up, so not a building outage.
  - [hypothesis] Candidates for an abrupt power-off under load: the USB-C power adapter or its PD negotiation (the leader has a pending, High-urgency "DGX Spark USB-C Power Delivery Controller Firmware Update" 0x516 -> 0x519 and an Embedded Controller update 0x03000508 -> 0x03000d07), an EC protective shutdown, or the physical supply (adapter, cable, power strip). Thermal is unlikely as the only cause: 85-86 °C at the last samples, below the 88 °C reached in the completed 1M run, and the ACPI critical trip is 104 °C.
  - Velvet's 2026-09-23 "hard freezes with zero log output" may have been the same kind of event; the worker journal does not reach back to September, so this cannot be checked.
- **Questions for the person who powered it on:** was the leader dark (no power light, fans off), and was it switched on with the power button; which adapter and power strip feed it, and what else is on that strip.

## 2026-10-31 22:30 PDT: correction: DSpark long-context decode gain is not established (verification against raw data)
- [measured, raw JSON] Long-context decode figures in the DSpark ladder come from `e12b_client.py`, whose answers are about 37-59 tokens. On the **default** server the same client gives, at the same sizes: 64K 30.62 / 30.88 / 27.20 / 27.04 tok/s (E15, E16, E16 repeat, ref-off), 256K 27.31 / 27.74, 1M 30.49 / 33.04 / 31.07 / 34.43 (E15, E16, E12b split, E12b base). So run-to-run spread on the default server is about ±12 %.
- DSpark with the same client: 64K 37.68 (A) / 34.16 (B); 256K 45.01 / 33.07; 1M 34.57. Against the same-client default range (64K 27.0-30.9, 256K 27.3-27.7, 1M 30.5-34.4), the 1M figure is **inside** the default range. **Correction** to the 2026-10-30 20:52 entry and the chat report: "+40 % at 1M" compared e12b_client (DSpark) with ctxbench 1M (E07.6, 24.76; FINAL, 25.12) and is not valid. At 64K/256K DSpark is above the default range but on 37-54-token answers; not established.
- Same-client TTFT (DSpark arm A, 4,096 chunks vs default 8,192 chunks): 64K 31.8 / 32.1 vs 29.1-29.9 s (+7-9 %); 256K 150.0 vs 134.4-134.9 s (+11 %; 218.2 s on the boot with the compaction storm); 1M 872.2 vs 813.7-820.3 s (+6-7 %).
- The short-context gain (natbench 46.98 / 50.59 / 29.82 tok/s, temp 0) has no same-prompt DSpark-off baseline yet; the comparison with ctxbench 4K (FINAL 27.20, 2026-10-30 26.77) assumes plain decode speed does not depend on content [inferred, plausible since without speculation every step costs the same, but unmeasured].
- Needed for a valid DSpark verdict: natbench with DSpark off on the default server (no restart needed), and long-context decode with long answers (e.g. ctxbench 256K/1M with 256 tokens) with DSpark on.

## 2026-10-31 22:40 PDT: DSpark task list A1-A3, C1, C3 (power-loss issue I05 parked; user is the only user tonight)
- **A1, natural prompts with DSpark off** (`data/DSPARK/20261031T2234-off-natural/`) [measured]: default server run dsv4-t2-20261101T042945Z-6108 (8,192 chunks, KV 10.5 GiB, async on, prefix caching on), after its warm-up (`data/WARMUP/20261031T222854-default-20261031/`, ok 92/92, 0 new kernels). natbench temp 0, two passes: TCP 27.06 / 27.26, code 27.15 / 27.28, story 27.21 / 27.15; temp 0.6: 27.18 / 27.03 / 27.00 tok/s. Plain decode does not depend on the content (27.0-27.3).
  - Same-prompt DSpark gain, arm A (async off) vs off (async on): temp 0 TCP 46.98 vs 27.16 (+73 %), code 50.59 vs 27.22 (+86 %), story 29.82 vs 27.18 (+10 %); temp 0.6 +31 % / +82 % / +9 %. Arm B (async on): temp 0 +62 % / +83 % / +8 %.
- **A2** [implementation]: `tools/e12b_client.py` gains `E12B_LONG=1` (question asks also for a 400-word explanation; 512 tokens, ignore_eos); default mode unchanged. Backup `.backups/e12b_client.py.bak-20261031-long`.
- **A3** [implementation] `tools/dspark-ladder.sh`: rule 4 is judged only with at least 500 draft tokens in the rung and not on the `4k` rung (random-word prompt; logged only); new rungs `nat` (natbench 0 and 0.6) and `long<size>` (e12b long mode, hidden code still checked). Backup `.backups/dspark-ladder.sh.bak-20261031-minsample`.
- **C1** [implementation] `start-dsv4-default.sh`: with `DSV4_SPEC=on`, a second `gb10-reclaim` on both nodes after API readiness and before serving mode, logged in `runs/<id>/postload.log`; a failure only warns. Backup `.backups/start-dsv4-default.sh.bak-20261031-specreclaim`. Not yet exercised.
- **C3** (why async + DSpark gives fewer KV tokens per byte: 7.25 GiB -> 1,093,193 tokens vs 6.5 GiB -> 1,261,879 without async) [measured facts, cause open]: vLLM sets `use_async_spec_decode` in `gpu_model_runner.py`; no async-specific branch found in `kv_cache_interface.py`; the hybrid KV manager switches in `config/vllm.py` are the next place to look. Low priority: arm A (async off) is the leading configuration.

## I06 — 2026-10-31 22:44:46: leader lost power again, on the default configuration (DSpark off), 1 min into a 1M prefill
- **Run:** dsv4-t2-20261101T042945Z-6108, default configuration (8,192 chunks, KV 10.5 GiB, async on, prefix caching on, no DSpark), warm-up done. User was the only user.
- **Before** (`data/DSPARK/20261031T223811-off-long/`, DSpark-off baselines) [measured]: check ok; `nat` 27.20 / 27.06 / 27.08 / 27.02 / 27.04 / 26.98 tok/s; `long65536` 65,904 tokens, TTFT 29.6 s, decode **26.64** tok/s (512-token answer), code found; `long262144` 261,650 tokens, TTFT 135.9 s, decode **25.83**, code found; ranks agree after each.
- **The stop** [measured]: `long1036288` started 22:43:47. Leader MemAvailable 12 GiB at the last monitor sample (22:44:21; worker 16 GiB). Worker kernel 22:44:46: both CX7 links "Link down"; next "Link up" 23:17:41, the leader's kernel started 23:18:05 (24 s later). Leader journal of boot aed0f228 ends 22:43:24 with nothing unusual. No user other than ours was logged in on the leader (`last`).
- **No telemetry this time:** the thermal logger had not been restarted after the 18:39 boot (the last thermal file is 2026-10-30), and the launcher's allocator observer stops 55 min after start (it ended 22:23:57). Thermal logging restarted on the leader at 23:26 (`tools/thermlog.sh`, detached).
- **Analysis:**
  - [measured] Same signature as I05: links down at once, down until 22-24 s before the next boot, no log. [inferred] The leader lost power and stayed off until someone switched it on.
  - [measured] I05 had DSpark and async on, I06 had neither; both happened 45-60 s into a long prefill (I05: 256K, chunk 12; I06: 1M), the phase where the leader runs at sustained full GPU load. [inferred] The trigger is the load, not DSpark.
  - [measured] The same 1M load completed on this leader at least 7 times between 2026-10-12 and 2026-10-30 20:51. [hypothesis] Something in the leader's power path has changed or degraded since (adapter, cable, connector, power strip), or the pending EC / USB-C PD firmware has a load-dependent fault that now trips. Two events in 24 h make this urgent.
- **Consequence:** all long-context tests on the leader stop until Velvet has checked the power path and applied the firmware updates. Short requests have not triggered it.

### I05/I06 addendum, 2026-11-01: GPU power by workload, from the leader thermal log (30 s samples, nvidia-smi GPU power only) [measured]
- Long prefill: 68-85 W, temperature up to 86-88 °C (Oct 30 20:33-20:50, 1M with DSpark, passed: peak 85.45 W, 88 °C; I05 last sample 22:10:27: 73.70 W, 86 °C, 28 s before the power loss).
- DSpark decode (Oct 30 22:05-22:09): 35-48 W at 89-96 % utilisation. Plain decode: about 21 W mean (E07.2). Idle: 13-16 W.
- [inferred] Temperature does not separate the failing run from passing ones (86 °C at I05 vs 88 °C in a passing 1M run). Prefill draws about 4x the GPU power of plain decode, so short-request work loads the power path far less than the long rungs that preceded both losses.

### 2026-11-01 11:40 PST: always-on peer host watch (`tools/hostwatch.sh`) [implementation, tested]
- Why: I05/I06 were only reconstructed afterwards from the worker's CX7 link-down lines, and the leader thermal log was not running after the 18:39 reboot, so I06 has no telemetry.
- What: each node opens a TCP connection to the other's sshd over both CX7 links every 10 s. After 3 failures in a row it logs DOWN (with the time of the first failure); when the peer answers again it logs UP and the outage length. The log is `~/dsv4-hostwatch.log`. Each transition runs `HOSTWATCH_NOTIFY_CMD` if one is set; there is no notification channel yet. It does not depend on the model and never acts on containers.
- Test [measured]: a fake peer (192.168.200.99, 1 s interval, 2 misses) gave DOWN after 7 s with the correct first-failure time, and the notify command ran. The real worker showed as reachable.
- Boot autostart for the host watch and the thermal logger (user crontab `@reboot`, both nodes) was blocked by the session's safety check (persistence). The user installs it.
- 2026-11-01 12:42 PST: installed by the user [measured]: both user crontabs hold the 2 @reboot lines; watchers running (leader pid 44300 watching gx10, worker pid 2212736 watching spark-61dd); both log 'peer reachable'. Notification channel still not chosen (log only).

## 2026-11-01 13:10 PST: C3 answered: async scheduling doubles the in-flight KV reservation (read-only, vLLM source of the serving image)
- **Cause [code]:** `VllmConfig.max_concurrent_batches` is 2 with async scheduling (1 without), and `max_in_flight_tokens = max_concurrent_batches x max_num_batched_tokens` (`config/vllm.py:579-598`). Sliding-window KV specs (DSV4 uses `SlidingWindowMLASpec`, `models/deepseek_v4/compressor.py:178`) size their per-request block reserve as `sliding_window - 1 + extra_retained_tokens + max_in_flight_tokens` (`v1/kv_cache_interface.py:696-722`). The logged "GPU KV cache size" is max concurrency x max_model_len (`v1/core/kv_cache_utils.py:1857-1885`), so a larger per-request reserve shows as fewer tokens for the same bytes. Nothing here is DSpark-specific; `extra_retained_tokens` is only non-zero for multi-module MTP (`kv_cache_utils.py:2116`).
- **Check against all four measured capacities [measured, computed from logged bytes and tokens]:** KV needed per 1M request = bytes / (tokens / 1,048,576):

| Config | Tokens in flight | Need for 1M |
|---|---|---|
| E04: async off, 4,096 chunks, no DSpark | 4,096 | 5.401 GiB |
| Arm A: async off, 4,096 chunks, DSpark | 4,096 | 5.401 GiB |
| Arm B: async on, 4,096 chunks, DSpark | 8,192 | 6.954 GiB (vLLM error said 6.95) |
| Default since E10: async on, 8,192 chunks | 16,384 | 10.060 GiB (vLLM error said 10.06) |

- The need is exactly linear in tokens in flight: 3.848 GiB + 1.553 GiB per 4,096 in-flight tokens (both steps give 1.553). The DSpark draft layers add nothing to the per-request need (E04 = arm A to 3 decimals). This also explains E10's "doubling the chunk size doubled the need": async was already on by then, so 8,192 chunks meant 16,384 tokens in flight. The earlier hypothesis (lookahead slots for draft tokens) is rejected.
- **Consequence [inferred]:** the default spends 10.06 GiB of KV per node on 1M, of which 6.21 GiB is the in-flight reserve. Async off with 8,192 chunks, or async on with 4,096 chunks, needs 6.95 GiB, which would free about 3.1 GiB per node at the same 1M capacity. The cost is the async decode gain (+7.6 % at 4K, E07 async result) or the 4,096-chunk prefill penalty (+6-11 % TTFT, DSpark arm A). Whether the reserve is real resident memory during a long prefill or only an admission bound was not checked. Candidate experiment, blocked until the power issue is fixed, because it needs a 1M run.

### 2026-11-01 13:30 PST: export redaction of the other project's name; correction [measured]
- `tools/export-redact.py` now replaces `<shared folder>` and words starting with '<other project>' (user request: rename it). Backup `.backups/export-redact.py.bak-20261101-<other project>`. Pushed as export cf8f2b2; it adds no such mention and removes two from the current files.
- Correction: I said the name had never been public. Wrong: two lines exported earlier (a group renamed by `groupmod` and the `<other project>-guard` nftables service) were already on GitHub. I misread the check's output. They are still in the older commits of the public history; removing them would need a history rewrite (force push), not done.

## 2026-11-01 14:00 PST: B1 (profile DSpark decode) prepared [implementation]
- `node-launch.sh`: with `DSV4_PROFILE=1`, also sets `VLLM_CUSTOM_SCOPES_FOR_PROFILING=1`, so traces carry vLLM's `gpu_model_runner: forward / sample / draft / ...` scopes (`v1/utils.py:766`, `gpu_model_runner.py:4553-4722`). Normal boots are unchanged. Backup `.backups/node-launch.sh.bak-20261101-scopes`.
- `tools/trace-steps.py` (new): per-step breakdown of one torch trace. Steps come from the CPU step annotation; each kernel is assigned to the step and scope whose CPU span contains its launch (correlation id). Reports step-to-step time, GPU wall, busy and idle, and kernel time per scope and per coarse kernel class.
- Check [measured] on the 2026-10-16 async-on decode trace (no DSpark): 20 steps, step-to-step 37.98 ms (the same boot measured 26.64 tok/s = 37.5 ms/token), GPU idle 0.83 ms per step (logged in E07 as about 1.1 ms). The kernel classes are coarse name matches, so use them only for comparisons between traces.
- `tools/b1-profile.sh <label>` (new): needs a server started with `DSV4_PROFILE=1`, and is idle-checked. For the natbench code and story prompts (temp 0, 512 tokens) it runs start_profile, one request, stop_profile. It copies both ranks' traces to `data/B1/` and summarises them.

## 2026-11-01 19:25-20:05 PST: B1 run: DSpark verify and draft steps run without CUDA graphs [measured unless tagged]
- **Boot** (user): run dsv4-t2-20261102T032549Z-87444, arm A plus `DSV4_PROFILE=1` (KV 6979321856 bytes, 4,096 chunks, async off, prefix caching off). Healthy 19:31:50, KV 1,261,879 tokens (as on 10-30). **C1 exercised for the first time:** `postload.log` shows "post-ready reclaim (DSpark) done on both nodes" at 19:31:51. After boot the leader had 21.4 GiB MemAvailable (10-30 arm A boot: 19.6) and the worker 24.2 GiB. Warm-up (`WARMUP_MAX_LEN=4096`, `data/WARMUP/20261101T193846-B1-armA/`): ok 88/88, 0 new kernels, leader 21.4 -> 16.8 GiB.
- **Worker GPU stuck at 96 %, cleared by this boot:** the worker thermal log shows the GPU at 96 % and about 19 W with no process from 2026-10-31 22:41:32 (the 1M rung during which the leader lost power, I06) until this start. A `gb10-reclaim` at 19:26 did not clear it. It read 0 % / 11.8 W once the new containers had started.
- **Profile** (`tools/b1-profile.sh armA`, `data/B1/20261101T194008-armA/`): 20 decode steps each for the code and story prompts. Every step is `execute_context_0(0)_generation_1(6)` (a 6-token verify) with about 2,060 kernels and **no cudaGraphLaunch at all**.
- **Cause [code + boot log]:** the boot logs `Truncating max_cudagraph_capture_size to 4` and `cudagraph_capture_sizes: [1, 2, 4]`. For a requested maximum of 6, vLLM's default list is `[1, 2, 4]` and then sizes 8, 16, ... (`config/vllm.py:2043-2070`), so 6 is not captured. The 6-token verify, and the draft forward with it, ran eagerly. The DSV4 decode path without DSpark uses capture size 1 and replays one graph per step (the 10-16 trace: 20 graph launches in 20 steps).
- The scope annotations added earlier today do not exist in the **V2 model runner** this server uses (boot log: "Using V2 Model Runner"; no `record_function` in `v1/worker/gpu/`), so the trace cannot separate draft from verify. That env setting is harmless and stays.
- Profiled step-to-step time: code 97.1 ms, story 95.2 ms. GPU busy 82.7 / 75.2 ms, and kernel time is dominated by MoE (51 ms) and NCCL (22.8 / 16.0 ms). [inferred] The profiler inflates eager steps: unprofiled speeds on this boot imply about 65-70 ms per step (overall acceptance on this boot, warm-up included: 1 + 2975/1854 = 2.60 tokens per step). Use the profile for structure, not for absolute times.
- **Unprofiled natbench on the same boot, after the profile** (temp 0, 2 passes; `natbench-t0-unprofiled.jsonl`): TCP 43.36 / 42.66, code 46.65 / 45.12, story 27.34 / 26.73 tok/s. That is 8-10 % below the 10-30 arm A boot (46.98 / 50.59 / 29.82). [hypothesis] Profiler (CUPTI) state left after a profiling session slows eager launches. Not established; boot-to-boot spread so far was about 1.5 %.
- **Fix staged:** new switch `DSV4_CG_SIZES` (comma-separated; the largest size must equal the capture size) in `node-launch.sh` adds `--cudagraph-capture-sizes`. It is passed to the worker by `launch-dsv4.sh` and is part of the rank-consistency line (`cg_sizes=`). When unset, nothing changes. Validation tested: unset, `1,2,3,4,5,6` and `1,6` accepted; `1,2,4` (wrong maximum), `1,2,x` and `0,6` rejected. Backups `.backups/node-launch.sh.bak-20261101-cgsizes`, `.backups/launch-dsv4.sh.bak-20261101-cgsizes`.
- Next: arm A with `DSV4_CG_SIZES=1,2,3,4,5,6` and without profiling, then natbench and the acc rung, compared with the 10-30 arm A boot.

## 2026-11-01 19:54-20:06 PST: arm A with CUDA graphs for 1-6 tokens (`DSV4_CG_SIZES=1,2,3,4,5,6`) [measured]
- Boot (user): run dsv4-t2-20261102T035450Z-116391, arm A settings, `DSV4_CG_SIZES=1,2,3,4,5,6`, profiling off. Healthy 20:00:53. Engine config `cudagraph_capture_sizes: [1, 2, 3, 4, 5, 6]`, no truncation warning; PIECEWISE 6/6 plus FULL 1/1 captured, **graph memory 1.00 GiB (previous boot: 0.09 GiB)**. KV 1,261,879 tokens. C1 reclaim ran (20:00:53). Leader MemAvailable after boot 20.8 GiB (previous boot 21.4).
- Warm-up (`data/WARMUP/20261101T200103-cg6-armA/`): ok 88/88, **2 new DeepGEMM kernels** (new token counts from the new graph sizes, compiled at boot as intended). Leader 20.8 -> 16.5 GiB.
- natbench temp 0, 2 passes (`data/DSPARK/20261101T2003-cg6-natural/`): TCP 48.05 / 47.98, code 44.68 / 44.72, story 28.58 / 28.57; temp 0.6: 36.49 / 41.13 / 28.51 tok/s.
- **Per-prompt step cost** (`tools/specstep.py`, new: spec-decode counter deltas per request): TCP 3.556 tokens per step, 73.87 ms per step; code 3.346, 74.63 ms; story 2.124, 74.16 ms. The step cost does not depend on the text; the differences between prompts come only from acceptance.
- [inferred] So cross-boot natbench comparisons mix step cost with acceptance: greedy outputs can differ slightly between boots, which changes acceptance (code: 50.59 tok/s on 10-30 vs 44.7 now). The comparison that counts is ms per step on the same prompts, which needs `specstep.py` on a boot without the graph sizes. Not measured yet.
- acc rung (`data/DSPARK/…cg6-acc`, `data/GEMV/dspark-on-cg6-acc-20261101T200558.json`): 41/52 correct (reference 41/52); against DSpark off 47/54 identical (10-30 arm A: 49/54), first divergences at tokens 1, 1, 8, 29, 52, 59, 62; against 10-30 arm A 50/54 identical, divergences at 59-82 only. Acceptance 0.437, 3.19 tokens per step (10-30: 0.432, 3.16). NCCL ranks agree. [inferred] The graphs change numerics slightly but not accuracy.

## 2026-11-01 20:35-20:47 PST: A/B without the graph sizes: CUDA graphs cut the DSpark step by about 10 % [measured]
- Boot (user): run dsv4-t2-20261102T043435Z-152997, arm A, no `DSV4_CG_SIZES` (capture sizes [1, 2, 4], graph memory 0.06 GiB). Healthy 20:40:16. Warm-up `data/WARMUP/20261101T204031-nocg-armA/`: ok 88/88, 0 new kernels, leader 21.3 -> 16.7 GiB.
- `tools/specstep.py`, 2 passes (`data/DSPARK/20261101T2045-nocg-natural/specstep.jsonl`): TCP 81.71 / 83.29 ms per step (3.483 tokens per step, 42.54 / 41.74 tok/s), code 81.93 / 83.11 (3.793, 46.20 / 45.54), story 82.95 / 82.80 (2.216, 26.67 / 26.72).
- **Against the graph boot (73.87 / 74.63 / 74.16 ms): the step is 9.5-11 % shorter with `DSV4_CG_SIZES=1,2,3,4,5,6`**, about +11 % decode at equal acceptance, for +0.9 GiB of graph memory per node. On the same boot and prompts, the step time does not depend on the text (spread within a pass ≤ 1.3 ms).
- Open [hypothesis]: 10-30 arm A gave code 50.59 tok/s. At tonight's 3.793 tokens per step that would be 75 ms per step without graphs, against 82 ms tonight. Leader clocks (2,463 vs 2,470-2,476 MHz), power (46-47 vs 42-46 W) and temperature (73-77 vs 71-77 °C) do not differ and there was no throttling. The 10-30 text, and so its tokens per step, is not known, so this is unresolved; the leading explanation is a different greedy output with higher acceptance.

### Correction, 2026-11-01 20:50 PST: the "graphs cut the step by 10 %" result is not established [measured]
- On the same no-graph boot (152997), more `specstep.py` passes: 20:43-20:46, three passes at **75.43-76.31 ms per step** (TCP 75.45 / 76.04 / 75.43, code 75.68 / 76.31 / 75.81, story 75.87 / 76.09 / 75.55; code 49.6-50.0 tok/s, as on 10-30). The first two passes, right after the warm-up (20:41:40-20:43:10), gave 81.7-83.3 ms.
- So the step is about 9 % slower for the first minutes after boot and warm-up, then settles. Leader and worker clocks, power and temperature do not differ between the slow and settled passes. Cause unknown [hypothesis: post-boot background work on a node]. The graph boot was also measured only in that early window (74 ms, 2-4 min after its warm-up), so the A/B compared two unsettled boots. The settled graph step is unknown. This also resolves the 10-30 "open" item above: settled no-graph code is 50 tok/s, as on 10-30.
- Method fix: `specstep.py` runs repeat until two consecutive passes agree within 2 %; only settled passes count.

### 2026-11-01 20:47-21:00 PST: DSpark step-time drift on one boot (no graphs), cause not found [measured]
- Six back-to-back `specstep.py` passes (20:47-20:52, `data/DSPARK/20261101T2045-nocg-natural/drift.txt`): 78.6-83.0 ms per step. Together with the 20:43-20:46 passes (75.4-76.3) and the first two (81.7-83.3), **the same boot ranges 75.4-83.3 ms per step (±5 %) over 15 minutes, with the same text and acceptance.** One later pass overlapped a stray request of mine and is excluded.
- **Not memory:** across the six passes, vmstat compaction stalls, allocation stalls, kswapd scans and memory PSI did not change on either node (leader MemFree 16 G, worker 19 G); major faults rose only by 2-20 per pass.
- **Not GPU clocks or power:** thermal log, both nodes, as before.
- **Not big/little core migration:** both nodes have little cores 0-4 and 10-14 (capacity 718-731) and big cores 5-9 and 15-19 (997-1024). The hot vLLM threads (leader: EngineCore and 2 worker threads at 92-100 % CPU; worker: 1 thread) were on big cores in 799 of 800 samples taken every 0.5 s.
- [inferred] The eager DSpark step is CPU-bound by kernel launches (about 2,060 kernels per step, hot threads at 92-100 %). That makes it more sensitive to host-side variation than the graph-replayed plain decode. Not proven.
- **Consequence:** DSpark A/B tests across boots need several passes and medians; a single pass is ±5 %. The graph boot (73.9-74.6 ms, one early pass) is below every no-graph pass (75.4-83.3, median about 80) but within reach of the best one. **Graph effect: likely 0-10 %, not established.** It needs at least 6 passes on a graph boot.

## 2026-11-01 22:02-22:13 PST: graph boot repeat: CUDA graphs cut the DSpark step by about 7 % and remove the drift [measured]
- Boot (user): arm A with `DSV4_CG_SIZES=1,2,3,4,5,6` (`--cudagraph-capture-sizes 1 2 3 4 5 6` confirmed on the leader container), container started 22:02:33 PST, healthy before 22:07.
- 8 back-to-back `tools/specstep.py` passes, 22:07-22:13 (`data/DSPARK/20261101T2207-cg6-repeat/pass1-8.jsonl`), 24 requests: **73.53-74.89 ms per step, median 74.19** (TCP median 73.90, code 74.58, story 74.04). Spread 1.8 % from first to last pass; no early slow window and no drift.
- Tokens per step identical in all 8 passes (TCP 3.556, code 3.346, story 2.124), so the greedy text was stable; medians TCP 48.03, code 44.78, story 28.64 tok/s.
- Against the no-graph boot 152997 (24 requests, 20:43-20:52): 75.43-83.0 ms, median 79.66. **The graph boot's slowest request (74.89) is faster than the no-graph boot's fastest (75.43). Median step 6.9 % shorter, about +7 % decode at equal acceptance** (for example TCP at 3.556 tokens per step: 47.9 against 44.6 tok/s). Cost: +0.9 GiB graph memory per node.
- [inferred] The ±5 % drift belongs to the eager (no-graph) step, consistent with the earlier inference that it is CPU launch-bound; replaying the step as one graph removes it. Cause of the drift itself still not found; it no longer matters if graphs become the default.
- Caveat: one boot per arm. The earlier graph boot (20:00, one pass, 73.9-74.6 ms) agrees with this one, so two graph boots give the same step time.
- Corrects the 20:47 entry's "Graph effect: likely 0-10 %, not established": it is now established at about 7 % on the median.
- Note: `specstep.py` records an empty text head for the code prompt on both boots (the reply starts with characters the head drops or with non-content deltas); acceptance and step counts are not affected.

## 2026-11-01 22:15-22:30 PST: B2 (draft count and adaptive verification): adaptive is blocked on GB10, fixed k is unlikely to help [inferred, from the vLLM source in the running image]
- **Adaptive verification cannot start on GB10.** The checkpoint has the confidence head (`mtp.2.confidence_head.proj.weight`; vLLM's DSpark model loads it), but `maybe_create_adaptive_verification_manager` rejects any target attention backend whose `supports_device_cpu_query_lens_mismatch()` is false. The DeepSeek indexer (`v1/attention/backends/mla/indexer.py`, md5 identical in the container) returns true only for capability family 10.x with DeepGEMM (varlen paged MQA logits) or 9.x (flattened rows). GB10 is 12.1 (`nvidia-smi`), so it is false; the indexer's CUDA-graph support is also only UNIFORM_BATCH on 12.x, which the manager rejects as well. Enabling it would need a varlen paged-MQA-logits path for sm121: a kernel port, out of scope. Not booted, so not [measured].
- **Fixed k < 5:** the DSpark drafter makes one parallel forward over k query tokens, then k small sequential Markov-head steps (`spec_decode/dspark/speculator.py`); verify is k+1 tokens, memory-bound like the 1-token decode. [inferred] So step cost changes little with k. With the per-position acceptance measured on 11-01 (tokens per step at k=5/4/3: TCP 3.50/3.27/2.94, code 3.82/3.47/3.05, story 2.21/2.20/2.15), k=3 would need a step at least 16 % (TCP) or 20 % (code) shorter just to break even, and gains at most 3 % on story. Not worth a boot.
- **Fixed k > 5:** the checkpoint's `dspark_block_size` is 5 (trained block); vLLM does not read it for DeepSeek-V4, so k > 5 would draft positions the drafter was not trained for. My earlier note "k > 5 must be a multiple of 5" is not supported by the source: I found no such check. [hypothesis] Positions 6+ would be accepted rarely. Not worth a boot.
- **Decision:** B2 dropped. Next decode lever: async scheduling with the graph sizes (arm B was measured only once, eager, during the drift period: 43.87 / 49.73 / 29.37 tok/s). With graphs the remaining per-step CPU work (scheduling, input prep, rejection sampling) is what async overlaps.

## 2026-11-01 23:29-23:45 PST: async scheduling with the graph sizes: step 1.5 % shorter; TTFT baseline 8-32K [measured]
- Boot (user): arm A settings plus `DSV4_ASYNC=1`, `DSV4_KV_CACHE_BYTES=7784628224` (7.25 GiB, the arm B pool), `DSV4_CG_SIZES=1,2,3,4,5,6`. Container started 23:29:36 PST; `--async-scheduling`, graph sizes and KV bytes confirmed in the leader container args.
- 8 `specstep.py` passes, 23:34-23:40 (`data/DSPARK/20261101T2334-cg6-async-repeat/`), 24 requests: **72.47-73.81 ms per step, median 73.11** (TCP 72.78, code 73.48, story 73.05), steady, no drift. Tokens per step identical to the sync graph boot (3.556 / 3.346 / 2.124), so the same greedy text. tok/s medians TCP 48.76, code 45.45, story 29.02.
- **Against the sync graph boot (median 74.19, 73.53-74.89): 1.5 % shorter step**, ranges barely overlap. One boot each. Cost: the in-flight KV reserve doubles (C3); at 1M with 4,096 chunks the pool must be ≥ 6.954 GiB instead of 5.401 GiB.
- [inferred] With graphs, the CPU work async can hide is about 1 ms per step; it is not a meaningful lever. Async stays off by default; 1.5 % does not justify the extra 1.55 GiB per node of required pool at 1M.
- **TTFT baseline on this boot** (`tools/run-guarded.sh`, ctxbench, 4,096-token chunks, 2 runs each, `data/TTFT/20261101T2340-cg6-async-mb4096/`): 8K (7,917 tokens) 3.6 / 3.5 s; 16K 7.2 / 7.2 s; 32K 14.8 / 14.8 s. **Prefill flat at 2,203-2,241 tok/s.** No watchdog aborts. (ctxbench decode figures are at temp 0.6 on a random-word prompt: 29-35 tok/s with DSpark.)
- Next: same with 8,192-token chunks and async off (pool need at 1M 6.954 GiB, fits 7.25 GiB), to measure the TTFT that the 4,096 chunks cost under DSpark.

## 2026-11-02 06:03-06:16 PST: DSpark with 8,192-token chunks (async off, graph sizes): TTFT -6 %, decode unchanged [measured]
- Boot (user): `DSV4_SPEC=on DSV4_PATCH=m1 DSV4_ASYNC=0 DSV4_PREFIX_CACHE=0 DSV4_MAX_BATCH=8192 DSV4_KV_CACHE_BYTES=7784628224 DSV4_CG_SIZES=1,2,3,4,5,6`. Container started 06:02:58 PST; `--max-num-batched-tokens 8192`, graph sizes and KV bytes confirmed, no `--async-scheduling`. The server started, so vLLM accepted that a 1M request fits the 7.25 GiB pool with 8,192 chunks and async off (C3 predicts 6.954 GiB). 1M itself not run (long-context tests paused).
- Note: no shape warm-up was run on this boot or the two before it (the last `data/WARMUP` entry is 11-01 20:40). The first request of a boot may include kernel compilation.
- **TTFT** (`run-guarded.sh`, 2 runs each, `data/TTFT/20261102T0607-cg6-mb8192/`): 8K 3.6 (first request of the boot) / 3.3 s; 16K 6.8 / 6.8 s; 32K 13.9 / 13.9 s. Prefill 2,346-2,414 tok/s. **Against 4,096 chunks on the previous boot (3.5 / 7.2 / 14.8 s, 2,203-2,241 tok/s): 6 % shorter TTFT at 16K and 32K.** No watchdog aborts.
- **Decode** (8 `specstep.py` passes, `data/DSPARK/20261102T0609-cg6-mb8192-repeat/`): 73.84-74.99 ms per step, median 74.35 (sync graph boot with 4,096 chunks: 74.19). Same tokens per step (3.556 / 3.346 / 2.124), so the same text. Decode unchanged.
- Memory after the tests: leader available 15 GiB, worker 18 GiB (`free -g`).
- **Best DSpark configuration so far:** `DSV4_ASYNC=0 DSV4_MAX_BATCH=8192 DSV4_KV_CACHE_BYTES=7784628224 DSV4_CG_SIZES=1,2,3,4,5,6` (plus `DSV4_SPEC=on DSV4_PATCH=m1 DSV4_PREFIX_CACHE=0`). Against the 10-31 arm A: decode step about 7 % shorter (graphs), TTFT about 6 % shorter (chunks), KV pool +0.75 GiB per node. Not yet run at 64K-1M.
- [inferred] From E10, the 8,192-chunk gain grows with context (per-chunk overhead dominated at 64K with 4,096 chunks: 1,428 against 2,210 tok/s). So the gain at 64K+ should be larger than the 6 % measured here. Needs the long-context runs.

## 2026-11-02 06:25 PST: start preset `DSV4_PRESET=dspark-1` [measured: script logic only]
- `start-dsv4-default.sh` (backup `.backups/start-dsv4-default.sh.bak-20261102-preset`): new variable `DSV4_PRESET`, unset by default. `dspark-1` fills in, only where unset, `DSV4_SPEC=on DSV4_PATCH=m1 DSV4_ASYNC=0 DSV4_PREFIX_CACHE=0 DSV4_MAX_BATCH=8192 DSV4_KV_CACHE_BYTES=7784628224 DSV4_CG_SIZES=1,2,3,4,5,6` (the 06:03 configuration) and exports them; it prints the effective values. Any other value refuses to start. Presets are not changed in place; a new setting set gets a new name.
- Tested on a copy cut off after the settings summary (nothing started): unset gives the old defaults (8,192 chunks, KV 11274289152, spec off); `dspark-1` gives the values above and a child process sees them; `dspark-1` with `DSV4_MAX_BATCH=4096 DSV4_KV_CACHE_BYTES=6979321856` keeps the explicit values; `dspark-2` refused; `dspark-1` with `DSV4_DIAG=0` refused by the existing DSpark check. `bash -n` passes. Not yet used for a real boot.
- README configuration table and `docs/dspark-experiment.md` switch table updated.

## 2026-11-02 06:25-: long context with the dspark-1 configuration (user at the Sparks) [measured]
- Server: the 06:03 boot (dspark-1 settings: DSpark, graph sizes 1-6, 8,192 chunks, async off, KV 7.25 GiB). The user confirmed being at the Sparks (06:25) before the runs.
- Thermal loggers restarted at 5 s (`THERMLOG_INTERVAL=5`) on both nodes, 06:27:36 (leader pid 382516, worker pid 3160740); the crontab `@reboot` lines still start them at 30 s after a reboot. My first restart attempt left neither running for about 2 minutes (06:26-06:27; the worker's wait loop matched its own command line), fixed by starting each with `setsid -f`.
- `run-guarded.sh` (ctxbench, temp 0.6, 256 new tokens), `data/TTFT/20261102T0628-dspark1-long/`:
  - **64K** (65,823 tokens): TTFT **29.3 s** (2,248 tok/s), decode 31.92 tok/s. Arm A with 4,096 chunks: 31.8 / 32.1 s; DSpark off with 8,192: 29.1-29.9 s. **-8 % against arm A.** Leader min available 14 GiB, worker 16 GiB; leader peak 71.4 W, 74 °C.
  - **256K** (263,519 tokens): TTFT **136.8 s** (1,926 tok/s), decode 30.46 tok/s. Arm A: 150.0 s; DSpark off with 8,192: 134.4-135.9 s. **-9 % against arm A**, the same as DSpark off. Leader min available 13 GiB, worker 16 GiB; leader peak 80.3 W at 86 °C, no clock-event reasons; worker peak 75.0 W, 77 °C. No power loss.
  - **1M, first attempt:** HTTP 400 at once: `ctxbench.py 1048576` overshoots max_model_len (known tool artifact, 2026-10-12). Nothing ran; files kept as `ctx1048576-http400.*`.
  - **1M** (`run-guarded.sh 1030000`, 1,035,909 tokens, 06:32:01-06:45:46): TTFT **815.1 s** (1,271 tok/s), decode **31.51 tok/s** (256 tokens). Arm A (4,096 chunks): 872.2 s; DSpark off with 8,192: 813.7-820.3 s. **-6.5 % against arm A, the same as DSpark off.** Leader min available 12 GiB, worker 16 GiB; no watchdog abort; leader peak 86.2 W, max 87 °C, no clock-event reasons; worker peak 85.0 W, 89 °C. **No power loss** (hostwatch: no DOWN event); the server answered /health afterwards.
- **Prefill with dspark-1 matches DSpark off at every length (64K, 256K, 1M).** The 4,096-chunk TTFT penalty of arm A (+7-11 %) is gone.
- **Long-context decode with 256-token answers** (the measurement the 10-31 22:30 correction asked for): 64K 31.92, 256K 30.46, 1M 31.51 tok/s, on the random-word ctxbench prompt at temp 0.6. Same-client DSpark-off references at 1M: ctxbench 25.07 (E10), 24.76 (E07.6), 25.12 (FINAL 10-30). **1M: about +25 %.** At 64K/256K the closest DSpark-off references are e12b with 512-token answers (10-31: 26.64 / 25.83): about +20 % / +18 %, different client. [inferred] DSpark now gives a long-context decode gain, though its size on natural text is not measured at these lengths. One run per length.
- Power under 1M with this configuration reached 86 W on the leader (I05/I06 runs: 68-85 W reported). Not a power-loss reproduction; cause of I05/I06 still unknown.

## 2026-11-03 16:15 PST: speed plan order (user: "in your recommended order"): 16K chunks, prefix caching with DSpark, step profile; draft top-k dropped
- **`dspark_draft_topk` dropped** [inferred, vLLM source in the running image, `config/speculative.py` 1395-1426]: vLLM rejects it unless the draft architecture is `Qwen3DSparkModel` or `Qwen3OmniDSparkModel`; the DeepSeek-V4 DSpark model also has no `apply_markov_bias_gathered`. It would need a model patch, and the saving is small: the full-vocabulary Markov bias reads about 5 × 129,280 × 256 bf16 ≈ 330 MB per step, ≈ 1.6 ms at 205 GB/s of a 74 ms step [inferred, back-of-envelope].
- **New `tools/prefixbench.py`** for arm C (prefix caching with DSpark): one document with a hidden 6-digit code, then cold, identical repeat and follow-up requests at temp 0; records TTFT, decode, prefix-cache hit/query token deltas, code found, and whether the cached greedy answer equals the uncached one (`repeat_identical`, the correctness check for the upstream DSpark plus prefix-cache draft-window bugs). Smoke test on the current boot (prefix cache off, 1,665 tokens): 0 cache queries, TTFT 0.79 / 0.78 / 0.78 s, repeat identical, code found 3/3.
- Server still the 2026-11-02 06:03 dspark-1 boot; 16K-chunk restart not yet done.

## 2026-11-03 16:35- PST: 16,384-token chunks with DSpark (`DSV4_PRESET=dspark-1 DSV4_MAX_BATCH=16384 DSV4_KV_CACHE_BYTES=11005853696`) [measured]
- Boot (user): container started 16:35:53 PST. Leader args: `--max-num-batched-tokens 16384`, `--kv-cache-memory-bytes 11005853696` (10.25 GiB), graph sizes 1-6, `--no-enable-prefix-caching`, no async: **the preset with explicit overrides works on a real start.** vLLM accepted 1M at this pool (C3 predicts 10.060 GiB). Idle available after boot: leader 14 GiB, worker 17 GiB. User at the Sparks (asked before the restart); thermal log still at 5 s.
- `run-guarded.sh` (ctxbench, 256 tokens), `data/TTFT/20261103T1640-dspark1-mb16384/`, against the 8,192-chunk dspark-1 boot:
  - 32K: 13.8 (first request of the boot) / **13.4 s** against 13.9 s (**-4 %**); leader min available 10 GiB.
  - 64K: **28.7 s** against 29.3 s (**-2 %**); leader min 9 GiB (8,192 chunks: 14 GiB).
  - 256K: **133.6 s** against 136.8 s (**-2.3 %**); leader min 9 GiB, worker 12 GiB (8,192: 13 / 16); leader peak 78.4 W, 85 °C, no clock-event reasons.
- [inferred] So far the gain is 2-4 %, well below my 10-20 % hypothesis, and the memory floor drops by 4-5 GiB on both nodes. The E11 "fixed per-chunk cost 3.1 s × 128 chunks" model overstates what halving the chunk count saves: most of that cost scales with tokens, not with chunks.
  - 1M (`run-guarded.sh 1030000`, 1,035,910 tokens, 16:44:46-16:58:19): **TTFT 802.5 s** (1,291 tok/s) against 815.1 s (**-1.5 %**); decode 28.62 tok/s (8,192 boot: 31.51; ctxbench at temp 0.6, single runs, same-client spread about ±12 %). Leader min available **8 GiB** (8,192: 12), worker 12 GiB (16); leader peak 86.7 W, 85 °C, no clock-event reasons; worker peak 82.2 W, 86 °C. No watchdog abort, no hostwatch DOWN, /health ok after.
- Short decode on the same boot (4 `specstep.py` passes, `data/DSPARK/20261103T1658-mb16384-repeat/`): 74.31-75.17 ms per step, median 74.56 (8,192 boot: 74.35); tokens per step identical. Chunk size does not affect decode; the 1M decode difference is ctxbench noise.
- **Verdict: 16,384 chunks not adopted.** TTFT -1.5 % to -4 % for 4-5 GiB less memory headroom on both nodes (leader 8 GiB at 1M, 2 GiB above the guard floor). `dspark-1` (8,192 chunks) stays the best configuration. Second leader 1M run at 86-87 W without a power loss (2 of 2 since 11-02).

## 2026-11-03 17:05- PST: arm C, prefix caching with DSpark (`DSV4_PRESET=dspark-1 DSV4_PREFIX_CACHE=1`) [measured]
- Boot (user): container started 17:05:26 PST; `--enable-prefix-caching` (block size 256), DSpark, graph sizes 1-6, 8,192 chunks, KV 7.25 GiB. No shape warm-up run: the first 8K and 32K requests hit Triton/TileLang JIT compiles (jit_monitor warnings 01:10-01:11 UTC: `_prepare_dflash_inputs_kernel`, `_rejection_kernel`, `mhc_pre_big_fuse_with_norm_tilelang`, ...), which explains the first 8K run's 0 cache hits and the first 32K cold TTFT of 26.2 s. Excluded below.
- `tools/prefixbench.py` (`data/PREFIX/20261103T1709-dspark1-pc/`; temp 0, 96 tokens, ignore_eos). After the first runs a fourth request was added: the cold prompt with a random `cache_salt` (uncached recompute).
  - **TTFT, cold → cached:** 8K 3.26-3.28 s → **0.29-0.32 s** (7,680 of about 7,800 tokens from cache); 32K 13.86-13.95 s → **0.39-0.42 s** (32,256 of about 32,400); 64K 29.02 s → **0.49 s** (65,024 of 65,172). Follow-up questions on the same document: the same as the repeat. Hits are whole 256-token blocks; the uncached tail is recomputed.
  - **One follow-up miss:** 32K run 2, follow-up hit 0 of 32,327 tokens (TTFT 13.88 s) right after a repeat that hit 32,256. Not reproduced in 3 more 32K runs and 2 8K runs (all follow-ups hit). Cause unknown [hypothesis: hybrid sliding-window cache blocks evicted or not retained at the hit point]. Watch for it.
  - **Correctness:** code found in 32 of 32 answers. Greedy texts differ between cold and cached repeat in every run, **but the uncached salted recompute also differs from cold in 5 of 5 runs**, at similar depths (first differing character: cached 6/25/25/62/25, uncached 25/97/65/89/25). The split is at the first wording choice after the code ("The access code is ..." against "... was explicitly stated ..."). [inferred] So with DSpark, long-prompt greedy output is not bit-reproducible on this server even without the cache, and the prefix cache adds no measurable divergence. The `repeat_identical` check alone is therefore not a valid correctness test; the salted baseline is. The cause of the non-reproducibility is not identified [hypothesis: DSpark's probabilistic draft sampling changes which positions are verified together, which changes numerics].

## I07 — 2026-11-03 17:29:27 PST: leader lost power a third time, during a 128K prefill (DSpark, prefix caching on)
- **Timeline** [measured]: leader thermal log last sample 17:29:10.8 (the file's tail is damaged, consistent with unflushed data lost at a sudden cut); leader journal last entry 17:29:17; worker logs both CX7 links down 17:29:27; worker hostwatch first miss 17:29:43, DOWN logged 17:30:15; worker links up 17:40:40; leader kernel 17:41:03; hostwatch UP 17:41:09, "11 min down". Worker up throughout (since 10-23). The user reported the crash; who powered it on and how is not yet recorded. Same signature as I05/I06: journal simply stops, `last` shows no clean shutdown, no kernel error near the end, pstore empty.
- **Workload:** `prefixbench.py 131072`, boot of 17:05 (`DSV4_PRESET=dspark-1 DSV4_PREFIX_CACHE=1`). Cold, repeat and follow-up had finished; the 4th request (salted, a full uncached prefill) was running. [inferred, from the 63 s cold TTFT and the power rise in the thermal log] about 1 minute into that prefill, about 2 minutes into this burst, after about 54 minutes of heavy testing since 16:35. I05/I06 were also 45-60 s into a long prefill.
- **Last samples, leader:** 17:29:00 2,184 MHz, 66.3 W, 83 °C, flags 0x48 (hw_slowdown + hw_thermal); 17:29:05 2,333 MHz, 65.8 W, 85 °C, 0x20 (sw_thermal); 17:29:10 2,366 MHz, 68.5 W, 88 °C, 0x0. Peak in the burst 73.4 W. **Worker at the same moment:** 67-73 W, 83-90 °C.
- **Not peak GPU power:** 66-73 W at the cut, against 86-87 W on two 1M runs that passed. **Not a higher GPU temperature than passing runs:** leader max 88 °C in both, and the worker reached 90-91 °C on the same load without ever losing power. nvidia-smi GPU power is not total system power, so this does not clear the power path.
- **Strongest remaining asymmetry** [inferred]: same load on both nodes, the worker is as hot or hotter and has never lost power; the leader has the older firmware and OS (pending High-urgency PD, EC and SoC updates). Still not proven; the adapter, cable and strip are untested.
- `hw_power_brake` has **never** been flagged on either node (43,365 + 49,761 samples since 10-21); with 5-30 s sampling a brief event could be missed.
- After the cut the worker GPU is again stuck at 96 %, about 19 W, with no process (as after I06; a new container start cleared it then). Thermal logs: leader back at 30 s (crontab default), worker still 5 s. NV_ERR_NO_MEMORY lines in the leader kernel log at 16:39 and 17:08 match the boots, 20+ minutes before the cut; not linked.
- Long-context tests paused again. A 1M pass is not evidence of a fix.

### Correction, 2026-11-03: "no throttling" was wrong [measured]
- My "no clock-event reasons" and "no throttling" statements (11-02 256K and 1M, 11-03 256K and 1M, and in chat) came from a check that printed the flags of only the highest-power sample. Counting all samples, slowdown flags were set in every one of those runs:
  | Leader window | samples | sw_thermal | hw_thermal | sw_power_cap | max °C |
  |---|---|---|---|---|---|
  | 11-02 256K | 29 | 4 | 2 | 2 | 87 |
  | 11-02 1M | 163 | 45 | 2 | 6 | 87 |
  | 11-03 256K | 29 | 3 | 1 | 2 | 87 |
  | 11-03 1M | 161 | 60 | 5 | 9 | 88 |
  | 11-03 256K x4 | 115 | 9 | 2 | 17 | 88 |
  | I07, final 2 min | 22 | 3 | 1 | 2 | 88 |
- Worker 1M runs: sw_thermal 18 and 28 of about 160 samples, hw_thermal 0 and 2. First ever sw_thermal: leader 10-30 20:40, worker 10-30 20:45 (some of the rise is the 5 s sampling since 11-02).
- So the flags before I07 are **not distinctive**: their rate is the same as in runs that passed. They do mean that long runs are thermally limited: at 1M the leader had a thermal flag in 28-37 % of samples. [hypothesis] Better cooling could speed up long prefills; not measured.

## 2026-11-03 17:27: arm C at 128K (before I07) [measured]
- `data/PREFIX/20261103T1710-dspark1-pc/pb131072.jsonl`: 130,994 tokens, cold TTFT 63.22 s; repeat 0.68 s and follow-up 0.67 s, each 130,816 tokens from cache; code found 3/3. Salted request lost to I07.
- 256K (262,436 tokens, 17:16-17:25): 0 hits on repeat and follow-up (136.3 / 136.6 s, cold 137.6 s, salted 136.8 s), code found 4/4 tokens checked. **So the cache limit lies between 131K and 262K;** cause not found. Default `prefix_cache_retention_interval=0` retains only semantic checkpoints; KV usage peaked at 45 %, no preemptions.

### Correction, 2026-11-03: the worker is different hardware and is not on "newer firmware" [measured]
- `fwupdmgr get-updates` on both nodes (`data/FIRMWARE/inventory-20261103-before.txt`): the leader is an NVIDIA DGX Spark (EC 0x03000508 → 0x03000d07, SoC 0x02009b0b → 0x02009e0f, USB-C PD 0x516 → 0x519). The worker is an ASUS GX10 (EC 0x02000006 → 0x02000007, SoC 0x03000007 → 0x03000008, USB-C PD 0x00000001 → 0x516 or 0x507). **The two have separate firmware lines, and the worker also has three High-urgency updates pending.** So the I07 line "the leader has the older firmware" and my chat statement that the worker has newer firmware are not supported: the versions are not comparable. The asymmetry "same load, only the leader loses power" also spans a different vendor's board, power design and adapter.
- Kernel 6.17.0-1032-nvidia and driver 610.57.04 are identical. The OS difference stands: leader `dgx-release` 7.2.3, `dgx-repo` 25.06, 812 packages upgradable; worker OTA 7.5.0, `dgx-repo` 25.10, 464 upgradable. Leader cmdline lacks `iommu.passthrough=0` and `pci=pcie_bus_safe`. Kernel metapackages are held on both.
- User has full sudo on both nodes (`sudo -l`). The leader also hosts `arxiv-trickle.service` and the NFS export of the shared folder mounted by the worker.
- Adapter swap suggestion withdrawn until the ratings and connectors of both adapters are confirmed.

## 2026-11-04 21:47 PST: leader firmware update result (user ran it 11-03, rebooted about 17:53-18:01) and node state [measured]
- `fwupdmgr get-history`: EC → 0x03000d07 **Success**; SoC → 0x02009e0f **Success**; USB-C PD → 0x00000519 **Failed**: "failed to run update on reboot: expected 0x00000519 and got 0x00000516". `get-updates` still offers PD 0x516 → 0x519. So the update most closely tied to the power hypothesis is not applied. Cause of the failure unknown. [hypothesis] The PD update may depend on the new EC or SoC, so a second attempt could work. No load test since, so nothing is known yet about the power losses.
- Leader: up since 11-03 18:01:11, idle (GPU 0 %, 3.7 W), 118 GiB available, no containers, thermal log (30 s) and hostwatch running; Velvet's `arxiv-trickle` and `herdr` running. Server not serving.
- Worker: up since 10-23, no containers, no GPU process listed, but **GPU stuck at 96 %, 18.5 W, and only 21 GiB available of 121 with almost no user or cache memory (AnonPages 0.3 GiB, Cached 1.2 GiB).** About 100 GiB is unaccounted for by processes [inferred: held by the GPU driver since I07]. A stale guard for the crashed run (`dsv4-t2-20261104T010345Z-1022354`, pid 1677530, age 1 d 4 h) is still running; `~/.cache/dsv4-t2/` holds `active-run` and `ALERT`. Worker thermal log (5 s) and hostwatch running.

## 2026-11-04 21:50 PST: nodes cleared for Velvet (collaborator), who needs the machines [measured]
- User ran `launch-dsv4.sh down`: stale worker guard gone, no containers running on either node. `gb10-reclaim` on the worker: MemAvailable 21 → 118 GiB (the memory was reclaimable, so "held by the GPU driver" in the 21:47 entry is not supported). Leader 118 GiB available, GPU idle.
- Worker GPU still reports 96 %, about 18.7 W with no process (as after I06; a new container start cleared it then). Not cleared.
- USB-C PD firmware retry not run: history unchanged, still 0x516. Left running: thermal logs and hostwatch on both nodes (negligible load), Velvet's own services. Stopped containers and the DSV4 stack not removed. The power-loss issue is unfixed.

## 2026-11-14 PST: <other model> (Velvet's model, not DSV4) leader half killed by a host OOM on 2026-11-12; worker half orphaned [measured unless tagged]
- **What happened:** 2026-11-12 11:33:29–11:34:52 PST, global OOM on the leader. The kernel killed pipewire, dbus, systemd user instances and then `VLLM::Worker_TP0` of Velvet (collaborator)'s `<other model>` (largest RSS, 5.1 GiB). vLLM logged "Worker proc VllmWorker-0 died unexpectedly", the API server shut down, container exited 0 at 11:34:58.
- **Memory at the OOM** (kernel process table, resident only; the about 100 GiB of <other model> GPU memory is not in RSS): a parallel Rust build in the user account's `~/cuda-rust` Claude session (started 10:46) had 5 `ld` at 7.0 GiB together and 6 `rustc` at 1.1 GiB; <other model> CPU side 7.6 GiB. Anonymous memory 17 GiB in total; leader MemAvailable had been about 8 GiB with <other model> loaded.
- [inferred] Cause: about 8 GiB of headroom left by a 100 GiB GPU model is not enough for a parallel Rust link. DSV4 runs with similar headroom (leader about 8–9 GiB at 1M), so heavy builds on the leader would endanger DSV4 the same way.
- **Worker:** `<other model>` still running (as of 2026-11-14), holds 102,378 MiB GPU memory, worker MemAvailable 14 GiB. Its TCPStore heartbeat to 192.168.200.10:25000 has failed with "Broken pipe" about once a second since 11-12 11:34:54: 3.05 M log lines. Docker log driver json-file with no size limit; worker root disk 91 % used (81 GiB free). Log file size not measured (needs root) [inferred: on the order of 1 GB, growing].
- Not touched: Velvet's container. Stopping it is Velvet's call.
- **2026-11-14, stopped on the user's instruction** ("stop it"): `docker stop <other model>` on the worker (exit 0, container kept, not removed). GPU process gone; MemAvailable 18 GiB right after the stop, 118 GiB after `gb10-reclaim` (same pattern as 11-04). GPU 0 %, 4.9 W.

## 2026-11-14 21:26 PST: leader USB-C PD firmware retry succeeded [measured]
- User ran `sudo fwupdmgr update --no-unreported-check`; leader shut down 21:27, up again 21:29.
- fwupd history: "DGX Spark USB-C Power Delivery Controller Firmware Update", previous 0x00000516 → current **0x00000519, Update State: Success** (last modified 2026-11-15 05:26 UTC). EC 0x03000d07 and SoC 0x02009e0f unchanged (Success, 11-04). `fwupdmgr get-updates`: no updates available.
- All three leader firmware updates are now installed. [hypothesis] The PD controller fix may address I05–I07; not tested yet. Next: check adapter, cable and power strip, then a long-prefill load test with the user near the Sparks.

## 2026-11-29 PST: report as LaTeX/PDF; repository and documentation clean-up (user request) [implementation]
- **Report:** `~/reports/report/report.tex` → `report.pdf` (6 pages, pdflatex from `texlive-latex-recommended`, installed by the user). Every number in it was found in this log or in `DSV4 report.md` (166 checked by script, percentages checked by hand). Wording corrected during the check: the 1M TTFT 866.0 → 815.1 s difference compares different prompts and is not credited to DSpark; the async cost (1.55 GiB) is for 4,096-token chunks; the GEMV median is over seven boots; fixed k < 5 is an estimate. Authors: Manisha Chand, Velvet (collaborator).
- **Repository:** README rewritten (what it is, results, requirements, installation, usage, docs, known issues). New `docs/configuration.md` (presets, all variables incl. `DSV4_CG_SIZES` and `DSV4_HF_CACHE`, which were missing, and the C3 KV sizing), `docs/architecture.md`, `docs/tools.md` (content from the old README plus every tool, grouped). Removed: `reports/DSV4 final report.md` (10-27, superseded by the PDF) and `patches/e16-upstream-rowshard/work/` (intermediate .diff/.rej files of the backport). `docs/dspark-experiment.md` status updated to the dspark-1 results; `docs/patches.md` DSpark-loader status and an `operations.md` link fixed; three broken anchors fixed. `tools/commit-snapshot.sh` now copies `report.tex` and `report.pdf` instead of the old final report (backup `.backups/commit-snapshot.sh.bak-20261129-report`). Launcher, guards and tool paths unchanged.
- 2026-11-29, user: publish only the PDF, not `report.tex`. `report.tex` removed from the repository (kept in `~/reports/report/`); `commit-snapshot.sh` copies only the PDF (backup `.backups/commit-snapshot.sh.bak-20261129-pdfonly`). The unpushed export commit 18b6c76, which contained the .tex, was discarded and the export rebuilt.
