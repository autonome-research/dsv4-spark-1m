#!/usr/bin/env python3
"""Prefix-cache test: TTFT and correctness of cached long prompts (log 2026-11-03, arm C).

Usage: prefixbench.py <context_tokens> [max_new_tokens]     default 96 new tokens

Builds one long document of random filler words (unique random session tag, so earlier runs
never match) with a hidden 6-digit code at about 40 % depth, then sends, back to back:
  cold     document + question 1        (prefix cache miss: full prefill)
  repeat   the identical request         (full hit: the greedy answer must be identical)
  followup document + question 2        (shared prefix, different question)
  salted   the cold request again with a random `cache_salt` (cannot hit the cache: an
           uncached recompute, the determinism baseline for `repeat_identical`)
All at temperature 0 with ignore_eos, thinking off. For each it records TTFT, decode tok/s,
the prefix-cache hit/query token deltas from /metrics, whether the code is in the answer,
and the answer text. `repeat_identical` compares the cold and repeat (cached) answers as text,
`salted_identical` the cold and salted (uncached) answers. Only a cached mismatch where the
uncached recompute matches points at the cache; if both differ, greedy output is not
reproducible on this server anyway (log 2026-11-03). Prints one JSON line per request and a summary line.
Short and medium lengths only unless the long-context rules allow more (prompt <= 64K)."""
import json, random, sys, time, urllib.request, uuid
BASE, MODEL = "http://127.0.0.1:8888", "deepseek-v4-flash-0731"
WORDS = ("river stone lantern orbit copper meadow signal harbor ember quartz falcon thicket prism "
         "glacier tundra compass saffron basalt cinder").split()


def post(path, payload, timeout=60):
    r = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))


def metrics():
    t = urllib.request.urlopen(BASE + "/metrics", timeout=10).read().decode()
    get = lambda name: sum(float(l.split()[-1]) for l in t.splitlines() if l.startswith(name + "{"))
    return get("vllm:prefix_cache_hits_total"), get("vllm:prefix_cache_queries_total")


def filler(rng, n):
    out = []
    for i in range(n):
        out.append(rng.choice(WORDS))
        if i % 17 == 16:
            out.append(f"({i}).")
    return " ".join(out)


def build(target, rng):
    per_word = post("/tokenize", {"model": MODEL, "prompt": filler(random.Random(1), 4000)})["count"] / 4000
    n = int((target - 400) / per_word)
    code = f"{rng.randrange(10**5, 10**6)}"
    cut = int(n * 0.4)
    body = (filler(rng, cut) + f"\n\nIMPORTANT: the access code is {code}. Remember it.\n\n"
            + filler(rng, n - cut))
    doc = f"Session {uuid.uuid4().hex}. Below is a long log of random words.\n\n{body}\n\n"
    return doc, code


def ask(prompt, max_new, salt=None):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_new,
               "temperature": 0.0, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False}}
    if salt:
        payload["cache_salt"] = salt
    h0, q0 = metrics()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; usage = None; text = []
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                piece = c.get("delta", {}).get("content")
                if piece:
                    now = time.time(); first = first or now; last = now; text.append(piece)
    h1, q1 = metrics()
    ct = usage["completion_tokens"]
    return {"prompt_tokens": usage["prompt_tokens"], "ttft_s": round(first - t0, 2),
            "decode_tok_s": round((ct - 1) / (last - first), 2) if last > first else None,
            "cache_hit_tokens": int(h1 - h0), "cache_query_tokens": int(q1 - q0), "text": "".join(text)}


def main():
    target = int(sys.argv[1]); max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 96
    rng = random.Random()
    doc, code = build(target, rng)
    q1 = "Task: what is the access code given in the log above? Answer with the code, then one sentence."
    q2 = "Task: write the access code from the log above backwards, digit by digit, then explain how you did it."
    res = {}
    for name, prompt in (("cold", doc + q1), ("repeat", doc + q1), ("followup", doc + q2),
                         ("salted", doc + q1)):
        r = ask(prompt, max_new, salt=uuid.uuid4().hex if name == "salted" else None)
        r.update(name=name, code_found=code in r["text"] or code[::-1] in r["text"])
        res[name] = r
        print(json.dumps(r)); sys.stdout.flush()
    print(json.dumps({"summary": True, "target": target, "code": code,
                      "repeat_identical": res["cold"]["text"] == res["repeat"]["text"],
                      "salted_identical": res["cold"]["text"] == res["salted"]["text"],
                      "ttft_salted_s": res["salted"]["ttft_s"],
                      "hit_frac_salted": round(res["salted"]["cache_hit_tokens"] / max(1, res["salted"]["cache_query_tokens"]), 3),
                      "ttft_cold_s": res["cold"]["ttft_s"], "ttft_repeat_s": res["repeat"]["ttft_s"],
                      "ttft_followup_s": res["followup"]["ttft_s"],
                      "hit_frac_repeat": round(res["repeat"]["cache_hit_tokens"] / max(1, res["repeat"]["cache_query_tokens"]), 3),
                      "hit_frac_followup": round(res["followup"]["cache_hit_tokens"] / max(1, res["followup"]["cache_query_tokens"]), 3)}))


if __name__ == "__main__":
    main()
