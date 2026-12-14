#!/usr/bin/env python3
"""Generate llama.cpp reference outputs for the integration tests.

Starts `llama-server` (CPU only, for determinism) on a GGUF file and records,
for each prompt: the prompt token ids, the greedy continuation token ids and
the top log-probabilities at every generated position.

Usage: scripts/gen_reference.py MODEL.gguf OUT.json [--n 24] [--prompt-file F]
       [--lora ADAPTER.gguf ...] [--lora-scale S]

With --lora, llama-server applies the adapters (all at --lora-scale)
through `--lora-scaled`. Use an F32 base and F32 adapter for exact
comparisons.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request

PROMPTS = [
    "Once upon a time",
    "The quick brown fox jumps over the lazy dog. It's 12345 o'clock!\n\nHello,   world",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "Größe: 3,5 m² — 日本語のテキスト 🙂 naïve café",
]


def post(port, path, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("--prompts", nargs="*", default=PROMPTS)
    ap.add_argument("--lora", action="append", default=[],
                    help="LoRA adapter GGUF to apply (repeatable)")
    ap.add_argument("--lora-scale", type=float, default=1.0,
                    help="scale for every --lora adapter")
    args = ap.parse_args()

    lora_args = []
    if args.lora:
        lora_args = ["--lora-scaled", ",".join(f"{p}:{args.lora_scale}" for p in args.lora)]

    proc = subprocess.Popen(
        ["llama-server", "-m", args.model, "--port", str(args.port), "-ngl", "0",
         "-c", "512", "--no-webui", "-np", "1",
         # Full-precision KV cache: the default (f16) adds ~1e-2 of noise to
         # log-probabilities, which would hide real discrepancies.
         "-ctk", "f32", "-ctv", "f32", "-fa", "off"] + lora_args,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.2)
        else:
            sys.exit("llama-server did not become ready")

        cases = []
        for prompt in args.prompts:
            toks = post(args.port, "/tokenize",
                        {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
            res = post(args.port, "/completion", {
                "prompt": toks, "n_predict": args.n, "temperature": 0.0, "top_k": 1,
                "n_probs": 5, "return_tokens": True, "cache_prompt": False,
                "samplers": ["top_k"], "repeat_penalty": 1.0,
            })
            # llama-server reports no probabilities for a token that is only
            # part of a UTF-8 character, so the list can be shorter than the
            # token list. Line each entry up with the token it belongs to and
            # leave [] where there is none.
            probs = [[] for _ in res["tokens"]]
            i = 0
            for step in res.get("completion_probabilities", []):
                while i < len(res["tokens"]) and res["tokens"][i] != step["id"]:
                    i += 1
                if i == len(res["tokens"]):
                    break
                probs[i] = [[t["id"], t["logprob"]] for t in step["top_logprobs"]]
                i += 1
            cases.append({
                "prompt": prompt,
                "prompt_tokens": toks,
                "generated_tokens": res["tokens"],
                "top_logprobs": probs,
                "text": res["content"],
            })
        version = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
        json.dump({
            "generator": (version.stderr or version.stdout).strip().splitlines()[0],
            "cases": cases,
        }, open(args.out, "w"), indent=1, ensure_ascii=False)
        print(f"wrote {args.out}: {len(cases)} cases")
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
