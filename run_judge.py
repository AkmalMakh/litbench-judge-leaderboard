"""Run an LLM as a zero-shot pairwise judge on LitBench (paper protocol).

Every pair is judged twice, once with the human-preferred story in position A and
once in position B; accuracy is averaged over both orders (paper, section 4).

Backends
  ollama     local models via Ollama           --model qwen2.5:7b
  claude-cli your Claude Code login (no key)   --model haiku | sonnet | opus | claude-opus-5-5
  anthropic  Anthropic API, ANTHROPIC_API_KEY  --model claude-sonnet-5-5
  openai     OpenAI-compatible APIs            --provider openai | deepseek | openrouter
             Keys come from litbench/.env (git-ignored): OPENAI_API_KEY, DEEPSEEK_API_KEY,
             OPENROUTER_API_KEY. Any other API: --base-url ... --key-env NAME.

Examples
  python run_judge.py --name qwen2.5-7b --backend ollama --model qwen2.5:7b --n 100
  python run_judge.py --name sonnet-5.5 --backend claude-cli --model sonnet --n 50 --workers 4
  python run_judge.py --name gpt-4.1 --backend openai --model gpt-4.1 --n 100 --workers 8
  python run_judge.py --name deepseek-chat --backend openai --provider deepseek --model deepseek-chat
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from common import (ORDERS, PROVIDERS, ResultFile, build_prompt, load_env, load_pairs, parse_verdict,
                    pick_from_letter)

SYSTEM = "You are an expert judge of creative writing."
JUDGE_CWD = tempfile.mkdtemp(prefix="litbench-judge-")  # neutral cwd: no CLAUDE.md


def call_ollama(args, prompt):
    r = requests.post(
        f"{args.base_url or 'http://localhost:11434'}/api/chat",
        json={
            "model": args.model,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": args.temperature, "num_ctx": 12288, "num_predict": args.max_tokens},
            **({"think": args.reasoning == "on"} if args.reasoning else {}),
        },
        timeout=900,
    )
    r.raise_for_status()
    d = r.json()
    msg = d["message"]
    return msg.get("content", ""), {
        "input_tokens": d.get("prompt_eval_count"),
        "output_tokens": d.get("eval_count"),
        "thinking": msg.get("thinking"),
    }


def call_claude_cli(args, prompt):
    cmd = [
        "claude", "-p", "--model", args.model, "--system-prompt", SYSTEM,
        "--tools", "", "--strict-mcp-config", "--setting-sources", "project",
        "--disable-slash-commands", "--no-session-persistence", "--output-format", "json",
    ]
    if args.effort:
        cmd += ["--effort", args.effort]
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=JUDGE_CWD, timeout=900)
    if p.returncode != 0:
        raise RuntimeError(f"claude exit {p.returncode}: {(p.stderr or p.stdout)[:500]}")
    d = json.loads(p.stdout)
    if d.get("is_error"):
        raise RuntimeError(f"claude error: {str(d.get('result'))[:500]}")
    u = d.get("usage") or {}
    return d.get("result") or "", {
        "input_tokens": (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0)
        + (u.get("cache_read_input_tokens") or 0),
        "output_tokens": u.get("output_tokens"),
        "thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens"),
        "model": next(iter(d.get("modelUsage") or {}), None),
        "cost_usd": d.get("total_cost_usd"),
    }


def call_anthropic(args, prompt):
    import anthropic

    client = anthropic.Anthropic()
    kw = dict(model=args.model, max_tokens=args.max_tokens, system=SYSTEM,
              messages=[{"role": "user", "content": prompt}])
    if args.reasoning == "on":
        kw["thinking"] = {"type": "enabled", "budget_tokens": args.thinking_budget}
        kw["max_tokens"] = args.max_tokens + args.thinking_budget
    else:
        kw["temperature"] = args.temperature
    m = client.messages.create(**kw)
    text = "".join(b.text for b in m.content if b.type == "text")
    thinking = "".join(getattr(b, "thinking", "") for b in m.content if b.type == "thinking")
    return text, {"input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens,
                  "thinking": thinking or None, "model": m.model}


class FatalAPIError(Exception):
    """A request the API will never accept (bad key, model or parameter): stop the run."""


def openai_body(args, prompt):
    """Chat-completions body in each provider's dialect.

    openai     reasoning models count hidden reasoning in max_completion_tokens and take
               reasoning_effort; --reasoning off sends the lowest effort (--effort overrides).
    deepseek   its thinking switch ({"thinking": {"type": "enabled" | "disabled"}}).
    openrouter its unified reasoning switch.
    """
    body = {"model": args.model, "messages": [{"role": "system", "content": SYSTEM},
                                              {"role": "user", "content": prompt}]}
    with_thinking = args.max_tokens + args.thinking_budget
    if args.provider == "openai":
        body["max_completion_tokens"] = args.max_tokens if args.reasoning == "off" else with_thinking
        if args.reasoning:
            body["reasoning_effort"] = args.effort or ("high" if args.reasoning == "on" else "none")
    elif args.provider == "deepseek":
        body["max_tokens"] = args.max_tokens if args.reasoning == "off" else with_thinking
        if args.reasoning:
            body["thinking"] = {"type": "enabled" if args.reasoning == "on" else "disabled"}
    else:
        body["max_tokens"] = with_thinking if args.reasoning == "on" else args.max_tokens
        if args.reasoning:
            body["reasoning"] = {"enabled": args.reasoning == "on"}
    if args.temperature is not None and args.reasoning != "on" and not args.omit_temperature:
        body["temperature"] = args.temperature
    return body


def call_openai(args, prompt):
    key = os.environ[args.key_env]
    body = openai_body(args, prompt)
    url = f"{args.base_url}/chat/completions"
    r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=900)
    if r.status_code == 400 and "temperature" in body and "temperature" in r.text:
        args.omit_temperature = True  # reasoning models accept only their default temperature
        body.pop("temperature")
        r = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=900)
    if r.status_code in (400, 401, 403, 404):
        raise FatalAPIError(f"HTTP {r.status_code}: {r.text[:500]}")
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    d = r.json()
    msg = d["choices"][0]["message"]
    u = d.get("usage") or {}
    return msg.get("content") or "", {
        "input_tokens": u.get("prompt_tokens"),
        "output_tokens": u.get("completion_tokens"),
        "thinking_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "thinking": msg.get("reasoning_content") or msg.get("reasoning"),
        "model": d.get("model"),
    }


BACKENDS = {"ollama": call_ollama, "claude-cli": call_claude_cli, "anthropic": call_anthropic, "openai": call_openai}


def judge_one(args, pair, order):
    prompt = build_prompt(pair, order, args.template)
    last_err = None
    for attempt in range(args.retries):
        t0 = time.time()
        try:
            text, meta = BACKENDS[args.backend](args, prompt)
            letter = parse_verdict(text)
            return {"pair": pair["pair"], "order": order, "letter": letter,
                    "pick": pick_from_letter(letter, order), "final": True,
                    "latency_s": round(time.time() - t0, 2), "raw": text, **meta}
        except FatalAPIError:
            raise
        except Exception as e:  # noqa: BLE001 - retry any transport/API error
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 5 * 2 ** attempt))
    return {"pair": pair["pair"], "order": order, "letter": None, "pick": None, "final": False,
            "error": last_err}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="results/<name>.jsonl")
    ap.add_argument("--backend", required=True, choices=BACKENDS)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=100, help="number of pairs (fixed seeded order)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--template", default="reddit_verbose")
    ap.add_argument("--reasoning", choices=["on", "off"], help="extended thinking (API/Ollama/OpenRouter)")
    ap.add_argument("--effort", help="claude-cli --effort level, or OpenAI reasoning_effort")
    ap.add_argument("--thinking-budget", type=int, default=4000,
                    help="extra output tokens allowed for reasoning")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--provider", choices=PROVIDERS,
                    help="openai backend: which API (default: guessed from --base-url, else openai)")
    ap.add_argument("--base-url")
    ap.add_argument("--key-env")
    ap.add_argument("--retries", type=int, default=4)
    args = ap.parse_args()
    args.omit_temperature = False

    if args.backend == "openai":
        load_env()
        if not args.provider:
            url = args.base_url or ""
            args.provider = next((p for p in PROVIDERS if p in url), "openai")
        args.base_url = (args.base_url or PROVIDERS[args.provider]["base_url"]).rstrip("/")
        args.key_env = args.key_env or PROVIDERS[args.provider]["key_env"]
        if not os.environ.get(args.key_env):
            raise SystemExit(f"{args.key_env} is not set: add it to litbench/.env")

    rf = ResultFile(args.name)
    meta_path = rf.path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps({k: v for k, v in vars(args).items()}, indent=2))

    jobs = [(p, o) for p in load_pairs(args.n) for o in ORDERS if (p["pair"], o) not in rf.done]
    print(f"[{args.name}] {len(jobs)} judgments to run ({len(rf.done)} already done)", flush=True)
    t0, n_ok, n_correct = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(judge_one, args, p, o) for p, o in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
            except FatalAPIError as e:
                ex.shutdown(wait=False, cancel_futures=True)
                raise SystemExit(f"[{args.name}] stopped, the API refused the request: {e}")
            rf.write(rec)
            if rec["pick"]:
                n_ok += 1
                n_correct += rec["pick"] == "chosen"
            if i % 10 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"[{args.name}] {i}/{len(jobs)}  acc so far {n_correct / max(n_ok, 1):.3f}  "
                      f"parsed {n_ok}/{i}  {el / i:.1f}s/call  eta {(len(jobs) - i) * el / i / 60:.0f} min",
                      flush=True)
    print(f"[{args.name}] done -> {rf.path}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
