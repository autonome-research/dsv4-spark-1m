# Tools

All tools run on the leader from the repository root. Benchmark tools send one request at
a time and do not change the server. Output goes to `data/` (not tracked; index in
`data/README.md`).

## After every start

| Tool | Purpose |
|---|---|
| `tools/shape-warmup.py <label>` | Loads every small-token-count GPU kernel while the server is new (prevents incident I04). Run first |
| `tools/boot-4k.sh <label>` | One warm-up and three 4K requests; decode should be 26.7–27.3 tok/s with DSpark off |
| `tools/st.sh` | One-screen status: memory, containers, GPU, alerts on both nodes |

## Benchmarks

| Tool | Purpose |
|---|---|
| `tools/ctxbench.py <tokens>` | TTFT and decode at a target context length (random-word prompt, 256 tokens, temperature 0.6). For 1M use `1030000` |
| `tools/run-guarded.sh <tokens> <dir>` | One `ctxbench.py` request under the memory watchdog |
| `tools/final-bench.sh [label]` | 4K ×3, 64K ×2, 256K, 1M; about 30 min |
| `tools/natbench.py` | Decode on three natural prompts (explanation, code, story), 512 tokens |
| `tools/specstep.py` | With DSpark: milliseconds per decode step and accepted tokens per step |
| `tools/e12b_client.py` | Fixed long prompt with a hidden code; checks retrieval, greedy |
| `tools/prefixbench.py <tokens>` | Prefix cache: cold, repeated, follow-up and uncached requests |
| `tools/gemv-acc.py` | 52 fixed task prompts; accuracy and token agreement between two runs |

## Monitoring

| Tool | Purpose |
|---|---|
| `tools/hostwatch.sh` | Always-on check that the other node answers (started at boot from crontab) |
| `tools/thermlog.sh`, `tools/thermsum.py` | GPU clock, power, temperature and throttle flags; summary |
| `tools/soak.sh`, `tools/infer-probe.py` | Long-running soak monitor and periodic inference probe |
| `tools/crontab-leader.txt`, `tools/crontab-worker.txt` | The `@reboot` lines for the two monitors |

## Experiment tools

Used for specific entries in the [optimisation log](../reports/DSV4%20optimisation%20log.md);
kept so the results can be reproduced.

| Tool | Experiment |
|---|---|
| `tools/dspark-ladder.sh` | DSpark serving ladder with stop rules ([dspark-experiment.md](dspark-experiment.md)) |
| `tools/b1-profile.sh`, `tools/trace-steps.py` | Profile decode steps and break down a torch trace |
| `tools/e16-ab.sh` | Indexer mode A/B (split, row sharding, off) |
| `tools/gemv-bench.py`, `tools/test-gemv-gate.py` | GEMV kernel microbenchmark and patch-gate test |
| `tools/dg-canary.sh`, `tools/dg-load-canary.py` | Long-running kernel-load canary for incident I04 |
| `tools/idle-probe.sh`, `tools/idle-sampler.sh` | Idle-latency probe and 1 Hz host sampler |

## Repository maintenance

| Tool | Purpose |
|---|---|
| `tools/commit-snapshot.sh "message"` | Copy the report and log from `~/reports` into `reports/` and commit |
| `tools/export-github.sh "message"` | Build the redacted public copy |

## Method notes

- TTFT is the time to the first streamed token. Decode is
  `(completion_tokens − 1) / (t_last − t_first)`.
- `ctxbench.py` gives the same client across all long-context results; its 1M TTFT
  depends on the prompt, so compare prefill only within one client and prompt.
- Speed varies about 2 % between boots. Differences smaller than that are not changes.
- With DSpark, compare milliseconds per step (`specstep.py`), not tok/s: tok/s also
  depends on how many draft tokens the text lets the model accept.
