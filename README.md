# dsv4-spark-1m

Serve **DeepSeek-V4-Flash-0731 (NVFP4)** with a **1,048,576-token context** on two
**NVIDIA GB10** nodes (DGX Spark class), using vLLM with tensor parallelism over a
ConnectX-7 link.

The repository contains the two-node launcher, the vLLM and FlashInfer patches, the host
safety guards and the benchmark tools.

## Results

One request at a time, measured on two GB10 nodes. Details and method:
[report.pdf](reports/report.pdf).

| | Default (DSpark off) | `dspark-1` preset |
|---|---|---|
| 1M request, time to first token | 866.0 s | 815.1 s |
| 1M request, decode | 25.12 tok/s | 31.51 tok/s |
| Short natural prompts, decode | 27.0–27.3 tok/s | 28.6–48.0 tok/s |
| Task accuracy (52 prompts) | 41/52 | 41/52 |

The first working 1M configuration (2026-10-12) took 1,113.3 s to the first token and
decoded at 21.08 tok/s. Long-context figures are single runs. The two 1M prompts differ;
on one fixed prompt, DSpark off also reaches 813.7–820.3 s, so the prefill gain does not
come from DSpark.

## Requirements

- Two GB10 nodes connected by a ConnectX-7 cable, with passwordless SSH from the
  leader to the worker.
- Docker with the image `local/vllm-openai:46638857-fi0618` (vLLM commit `46638857`,
  FlashInfer `0.6.18.dev20260819`) and the model weights on both nodes.
- About 100 GiB of free memory on each node. No other GPU workload may run.

## Installation

Run once on **each** node:

```bash
git clone https://github.com/autonome-research/dsv4-spark-1m.git
cd dsv4-spark-1m
sudo install -m 755 setup/gb10-reclaim /usr/local/sbin/
sudo bash setup/node-prep.sh
```

`gb10-reclaim` drops the page cache and compacts memory before the model loads;
`node-prep.sh` lets the service account run it without a password.

Then adapt the site details: host names (`spark-61dd`, `gx10-6d0c`, SSH alias `gx10`), link
addresses (`192.168.200.x`, `192.168.201.x`) and the weights path (`DSV4_HF_CACHE`).
List them with:

```bash
grep -rnE "gx10|spark-61dd|192\.168\.20[01]" --include=*.sh --include=*.py .
```

## Usage

All commands run on the leader.

**Start** (default configuration, or the faster DSpark preset):

```bash
./start-dsv4-default.sh
DSV4_PRESET=dspark-1 ./start-dsv4-default.sh
```

The launcher prints its settings and waits for you to type `START DSV4 T2`. Serving starts
after about 5 minutes. Then load the GPU kernels once:

```bash
tools/shape-warmup.py after-start
```

**Check:**

```bash
curl -s localhost:8888/health -o /dev/null -w '%{http_code}\n'   # 200 when serving
./launch-dsv4.sh status
```

**Use** (OpenAI-compatible API, no key):

```python
from openai import OpenAI

client = OpenAI(base_url="http://spark-61dd:8888/v1", api_key="unused")
reply = client.chat.completions.create(
    model="deepseek-v4-flash-0731",
    messages=[{"role": "user", "content": "Hello"}],
    extra_body={"chat_template_kwargs": {"thinking": False}},
)
print(reply.choices[0].message.content)
```

**Stop:**

```bash
./launch-dsv4.sh down
```

Stopping latches an alert on both nodes. Clear it before the next start:

```bash
python3 dsv4-t2-guard.py clear --confirm "CLEAR T2 ALERTS"
ssh gx10 'python3 ~/dsv4-t2-guard.py clear --confirm "CLEAR T2 ALERTS"'
```

## Documentation

| Document | Contents |
|---|---|
| [docs/operations.md](docs/operations.md) | Runbook: start, stop, alerts, recovery, monitoring |
| [docs/configuration.md](docs/configuration.md) | Presets, all settings, KV cache sizing |
| [docs/architecture.md](docs/architecture.md) | Launch chain, networking, safety guards |
| [docs/patches.md](docs/patches.md) | What each patch changes and how it was validated |
| [docs/tools.md](docs/tools.md) | Benchmark, monitoring and experiment tools |
| [docs/dspark-experiment.md](docs/dspark-experiment.md) | DSpark speculative decoding: procedure and results |
| [reports/report.pdf](reports/report.pdf) | Report: results, what changed, reliability |
| [reports/DSV4 optimisation log.md](reports/DSV4%20optimisation%20log.md) | Full experiment log; every result tagged measured, inferred or hypothesis |

## Repository layout

```
start-dsv4-default.sh   entry point (attended start)
launch-dsv4.sh          two-node control: up, down, status, logs
node-launch.sh          per-node container start and patch selection
cx7-nccl-env.sh         NCCL settings for the ConnectX-7 link
dsv4-*.sh, *.py         host guard, peer watches, coordinated abort, allocator observer
patches/                vLLM and FlashInfer patches, with the original files
tools/                  benchmarks, monitoring, experiment tools
setup/                  one-time node setup
docs/                   documentation
reports/                report (PDF) and optimisation log
data/                   benchmark output (not tracked)
```

## Known issues

- **Leader power losses.** The leader lost power three times during long prefills
  (2026-10-30, 10-31, 11-03). Its firmware was updated on 2026-11-03 and 11-14; the fix
  has not been load-tested. Run long contexts only with someone near the nodes.
- **Prefix caching with DSpark** gives no cache hits at 256K; it is off in `dspark-1`.
- **Portability.** The patches replace whole files of vLLM commit `46638857` and must
  be ported for other versions.
- Sized for **one request at a time**; concurrency was not tested.

## Licence

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Files under `patches/`
derived from vLLM and FlashInfer keep their upstream licences. Built on
[vLLM](https://github.com/vllm-project/vllm) and
[FlashInfer](https://github.com/flashinfer-ai/flashinfer); the baseline launcher was
written by Velvet (collaborator).
