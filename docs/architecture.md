# Architecture

```
                 Tailscale / LAN  :8888 (OpenAI API)
                          │
   ┌──────────────────────┴───────────┐        ┌──────────────────────────────────┐
   │ spark-61dd  (leader, TP rank 0)  │        │ gx10-6d0c  (worker, TP rank 1)   │
   │                                  │  CX7   │                                  │
   │  dsv4-leader   vLLM API + rank 0 │◄──────►│  dsv4-worker   vLLM rank 1       │
   │                                  │ RoCE   │                                  │
   │  dsv4-t2-guard.py   (host guard) │ NCCL + │  dsv4-t2-guard.py   (host guard) │
   │  allocator-observer.sh           │ vLLM   │  allocator-observer.sh           │
   │  dsv4-peerwatch.sh → watches W   │ ctrl   │  dsv4-leaderwatch.sh → watches L │
   └──────────────────────────────────┘        └──────────────────────────────────┘
        192.168.200.10 / 201.10                     192.168.200.11 / 201.11
```

## Launch chain

1. `start-dsv4-default.sh`: attended entry point. Prints the settings, waits for the
   phrase `START DSV4 T2`, and refuses to start while an alert is latched.
2. `launch-dsv4.sh up`: copies scripts and patches to the worker, starts the worker and
   then the leader, and checks that both ranks report the same settings.
3. `node-launch.sh`: builds the `docker run` command on each node, so JSON arguments are
   never re-quoted by a remote shell.

Each start step is fail-closed:

1. Confirmation, then the admission lock.
2. Guards and allocator observers start on both nodes and must report in.
3. Preflight: any other DSV4/vLLM containers, processes or GPU users on either node are
   listed and stopped only if the operator answers `y`.
4. ConnectX-7 link check; stopped containers from earlier runs are renamed.
5. `gb10-reclaim` on both nodes, then at least 100 GiB `MemFree` on each.
6. The boot-compaction helper starts on both nodes.
7. Worker container, then leader container; both ranks must report identical settings.
8. Wait for `/v1/models`; reclaim again after the weights load; the guards switch from
   boot rules to serving rules; the peer watches start.

## Networking

NCCL and vLLM's engine-to-worker control plane both use the ConnectX-7 link
(`VLLM_HOST_IP` is pinned to the link address). WiFi carries only the API and SSH, so a
WiFi roam does not affect inference. `cx7-nccl-env.sh` discovers the HCA names at launch.

## Patches

Patches are files bind-mounted over the stock image at container start. The image stays
the one that was validated, and each patch can be switched off per start. See
[patches.md](patches.md).

## Safety model

Both nodes share CPU and GPU memory, and running out of it can wedge a node. The safety
components act only on exact container IDs and never remove containers.

| Component | Runs on | What it does |
|---|---|---|
| `dsv4-t2-guard.py` | both | Samples `/proc` every 2 s. Latches an alert on `MemAvailable` < 6 GiB, a process in D-state > 10 s, or > 8 GiB of memory growth in 10 s under memory pressure. Uses relaxed rules during boot. Never kills anything |
| `allocator-observer.sh` | both | Read-only allocator and kernel-log recording during boot |
| `dsv4-peerwatch.sh` | leader | Runs a coordinated abort if the worker container stops or the worker is unreachable for about 1–2.5 min |
| `dsv4-leaderwatch.sh` | worker | Stops the worker container if the leader's `/health` fails 18 times, 10 s apart |
| `dsv4-abort.sh` | leader | Coordinated abort: latches alerts on both nodes, then stops only containers whose name, role and run labels match |
| `tools/boot-compact.sh` | both | During boot only: runs `gb10-reclaim` when memory pressure builds |
| `tools/run-guarded.sh` | leader | Benchmark watchdog: stops the client if `MemAvailable` < 6 GiB or memory pressure stays high on either node |
| `tools/hostwatch.sh` | both | Logs when the other node stops answering on the ConnectX-7 link, and when it returns |

A latched alert blocks the next start until a person clears it
([operations.md](operations.md#alerts)). Alerts never stop a running model.
