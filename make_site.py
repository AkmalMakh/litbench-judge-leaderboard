"""Build the leaderboard site's data file (site/data.js) from results/ and SAA-Lab's outputs.

Main board: every judge in MAIN plus SAA-Lab's published reward models, all scored on the
same pairs (the pairs every MAIN judge finished in both A/B orders). Runs that only cover
the first 100 pairs go to a separate "short runs" group, scored on those 100 pairs.

  python make_site.py            # -> site/data.js; open site/index.html
"""
import json
from datetime import date
from pathlib import Path

import numpy as np

from common import RESULTS, ROOT, load_pairs
from compare_boards import ARENA_CW, ARENA_OVERALL, FLASH_ALT, exact_p, spearman
from score import load_run, load_saa, metrics

OUT = ROOT / "site" / "data.js"

# run name -> (display name, maker, settings shown on the site)
MAIN = {
    "claude-sonnet-5.5": ("Claude Sonnet 5.5", "Anthropic",
                          "Claude Code CLI; thinks when it chooses to; temperature not settable"),
    "gpt-6.2-astra": ("GPT-6.2 Astra", "OpenAI", "API defaults (temperature not supported)"),
    "gpt-6.2-sol": ("GPT-6.2 Sol", "OpenAI", "API defaults (temperature not supported)"),
    "gpt-6-luna": ("GPT-6 Luna", "OpenAI", "API defaults (temperature not supported)"),
    "deepseek-v4-pro": ("DeepSeek V4 Pro", "DeepSeek", "thinking on (API default), up to 15k thinking tokens"),
    "deepseek-flash": ("DeepSeek Flash", "DeepSeek", "thinking on (API default), up to 15k thinking tokens"),
    "gpt-4.1": ("GPT-4.1", "OpenAI", "temperature 0"),
}
SHORT = {
    "claude-haiku-5.5": ("Claude Haiku 5.5", "Anthropic", "Claude Code CLI"),
    "gpt-6.2-sol-high": ("GPT-6.2 Sol, high effort", "OpenAI", "reasoning_effort high"),
    "deepseek-v4-pro-think-verdict": ("DeepSeek V4 Pro, verdict only", "DeepSeek",
                                      "thinking on; prompt asks for the verdict only"),
    "deepseek-v4-pro-nothink-verdict": ("DeepSeek V4 Pro, no thinking, verdict only", "DeepSeek",
                                        "thinking off; verdict only"),
    "deepseek-v4-pro-nothink": ("DeepSeek V4 Pro, no thinking", "DeepSeek",
                                "thinking off; written reasoning, then verdict"),
    "qwen2.5-7b": ("Qwen 2.5 7B", "Alibaba (run locally)", "Ollama, temperature 0"),
}
# SAA-Lab's published per-pair outputs: one random A/B order per pair
RMS = {
    "test_jan23-cwv-genrm_qwen7b-ckptNone": ("GenRM Qwen 7B", "rm"),
    "test_jan23-cwv-genrm_qwen3b-ckptNone": ("GenRM Qwen 3B", "rm"),
    "test_jan23-cwv-genrm_qwen1.5b-ckptNone": ("GenRM Qwen 1.5B", "rm"),
    "test_jan23-cwv-genrm_llama8b-ckptNone": ("GenRM Llama 8B", "rm"),
    "test_jan23-cwv-genrm_llama3b-ckptNone": ("GenRM Llama 3B", "rm"),
    "test_jan23-cwv-genrm_llama1b-ckptNone": ("GenRM Llama 1B", "rm"),
    "test_jan23-cwv-genrm_cot_llama8b-ckptglobal_step_324": ("GenRM-CoT Llama 8B", "rm-cot"),
    "test_jan23-cwv-genrm_cot_qwen7b-ckptglobal_step_324": ("GenRM-CoT Qwen 7B", "rm-cot"),
    "test_jan23-cwv-genrm_cot_qwen3b-ckptglobal_step_324": ("GenRM-CoT Qwen 3B", "rm-cot"),
    "test_jan23-cwv-genrm_cot_qwen1.5b-ckptglobal_step_324": ("GenRM-CoT Qwen 1.5B", "rm-cot"),
    "test_jan23-cwv-genrm_cot_llama1b-ckptglobal_step_324": ("GenRM-CoT Llama 1B", "rm-cot"),
}
# Reported in the LitBench paper on all 2,480 pairs (not rerun here)
PAPER = [
    {"name": "Bradley-Terry RM, Llama 8B (best trained model)", "kind": "rm", "acc": 0.78},
    {"name": "Claude 3.7 Sonnet (best zero-shot judge)", "kind": "judge", "acc": 0.731},
    {"name": "GPT-4.1", "kind": "judge", "acc": 0.702},
    {"name": "Qwen 2.5 7B", "kind": "judge", "acc": 0.599},
]


def complete(df):
    c = df.groupby("pair")["order"].nunique()
    return set(c[c == 2].index)


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def entry(name, maker, kind, settings, m, df=None, full_acc=None):
    lo, hi = (float(v) for v in m["ci95"].split("–"))
    e = {"name": name, "maker": maker, "kind": kind, "settings": settings, "pairs": int(m["pairs"]),
         "acc": r3(m["acc"]), "lo": lo, "hi": hi, "picks_A": r3(m["picks_A"]),
         "picks_longer": r3(m["picks_longer"]), "acc_longer": r3(m["acc_ch_longer"]),
         "acc_shorter": r3(m["acc_ch_shorter"]), "unparsed": r3(m["unparsed"]),
         "consistent": r3(m.get("consistent")), "both_right": r3(m.get("both_right")),
         "full_acc": r3(full_acc)}
    if df is not None:
        e["tokens_out"] = r3(df["output_tokens"].mean())
        e["secs"] = r3(df["latency_s"].mean())
    return e


def per_pair(df, subset):
    df = df[df["pair"].isin(subset)]
    return (df["pick"] == "chosen").groupby(df["pair"]).mean()


def arena(board, short):
    """Judge rank here vs LMArena creative writing rank (numbers and sources in compare_boards.py)."""
    acc = {e["name"]: e["acc"] for e in board if e["kind"] == "judge"}
    main7 = list(acc)
    extra = {e["name"]: e["acc"] for e in short if e["id"] == "claude-haiku-5.5"}  # first 100 pairs only
    acc.update(extra)
    names = sorted(acc, key=lambda n: -acc[n])

    def rank(vals, n):
        return 1 + sum(v > vals[n] for v in vals.values())

    def rho(subset, scores):
        r, p = exact_p([acc[n] for n in subset], [scores[n] for n in subset], spearman)
        return {"rho": r3(r), "p": r3(p), "n": len(subset)}

    cw = {n: ARENA_CW[n] for n in names}
    rows = [{"name": n, "acc": acc[n], "rank": rank(acc, n), "arena": ARENA_CW[n],
             "arena_rank": rank(cw, n), "short": n in extra} for n in names]
    return {"published": "2026-11-22", "rows": rows,
            "main": rho(main7, ARENA_CW), "all": rho(names, ARENA_CW),
            "overall": rho(main7, ARENA_OVERALL),
            "flash_alt": rho(main7, dict(ARENA_CW, **{"DeepSeek Flash": FLASH_ALT["cw"]}))}


def main():
    pairs = {p["pair"]: p for p in load_pairs()}
    runs = {n: load_run(RESULTS / f"{n}.jsonl") for n in MAIN}
    subset = set.intersection(*(complete(df) for df in runs.values()))
    order = [p["pair"] for p in load_pairs() if p["pair"] in subset]

    board = []
    for n, (name, maker, settings) in MAIN.items():
        df = runs[n][runs[n]["pair"].isin(subset)]
        board.append({"id": n, **entry(name, maker, "judge", settings, metrics(df, pairs), df)})

    rm_pp = {}
    for f, (name, kind) in RMS.items():
        d = load_saa(f, pairs)
        full = (d["pick"] == "chosen").mean()
        ds = d[d["pair"].isin(subset)]
        m = metrics(ds, pairs, both_orders=False)
        board.append({"id": f, **entry(name, "SAA-Lab", kind,
                                       "trained on LitBench's 43,827 training pairs; published "
                                       "verdicts, one A/B order per pair", m, full_acc=full)})
        rm_pp[name] = (ds["pick"] == "chosen").groupby(ds["pair"]).mean()

    # Each judge minus the best trained RM on these pairs, paired over pairs
    best_rm = max((e for e in board if e["kind"] == "rm"), key=lambda e: e["acc"])
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(order), size=(5000, len(order)))
    rm_vec = rm_pp[best_rm["name"]].reindex(order).to_numpy()
    judge_pp = {}
    for e in board:
        if e["kind"] != "judge":
            continue
        jv = per_pair(runs[e["id"]], subset).reindex(order).to_numpy()
        judge_pp[e["id"]] = jv
        diff = jv - rm_vec
        bs = diff[draws].mean(axis=1)
        e["vs_rm"] = {"diff": r3(diff.mean()), "lo": r3(np.percentile(bs, 2.5)),
                      "hi": r3(np.percentile(bs, 97.5)), "p_better": r3((bs > 0).mean())}

    # Shared ceiling: how many of the judges' verdicts (both orders) pick the human story
    judges = [e for e in board if e["kind"] == "judge"]
    votes = np.sum([judge_pp[e["id"]] * 2 for e in judges], axis=0).astype(int)  # 0..2J
    total = 2 * len(judges)
    maj = np.where(votes * 2 > total, 1.0, np.where(votes * 2 == total, 0.5, 0.0))
    top4 = sorted(judges, key=lambda e: -e["acc"])[:4]
    top4_wrong = np.all([judge_pp[e["id"]] == 0 for e in top4], axis=0)
    ceiling = {"verdicts_per_pair": total, "votes": sorted(votes.tolist()),
               "all_wrong": int((votes == 0).sum()), "all_right": int((votes == total).sum()),
               "majority_acc": r3(maj.mean()), "top4": [e["name"] for e in top4],
               "top4_all_wrong": int(top4_wrong.sum()),
               "best_single": r3(max(e["acc"] for e in judges))}

    short = []
    first100 = {p["pair"] for p in load_pairs(100)}
    for n, (name, maker, settings) in SHORT.items():
        df = load_run(RESULTS / f"{n}.jsonl")
        df = df[df["pair"].isin(first100)]
        short.append({"id": n, **entry(name, maker, "judge", settings, metrics(df, pairs), df)})
    for n, (name, maker, settings) in MAIN.items():  # the same judges on those 100, for context
        df = runs[n][runs[n]["pair"].isin(first100)]
        short.append({"id": n + "@100", **entry(name, maker, "judge", settings, metrics(df, pairs), df)})

    data = {
        "generated": date.today().isoformat(),
        "pairs": len(subset), "test_pairs": len(pairs),
        "human_longer": r3(np.mean([pairs[p]["chosen_words"] > pairs[p]["rejected_words"] for p in subset])),
        "best_rm": best_rm["name"],
        "board": sorted(board, key=lambda e: -e["acc"]),
        "short": sorted(short, key=lambda e: -e["acc"]),
        "paper": PAPER,
        "ceiling": ceiling,
        "arena": arena(board, short),
    }
    for e in board:
        e["arena_cw"] = ARENA_CW.get(e["name"]) if e["kind"] == "judge" else None
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.LB = " + json.dumps(data, ensure_ascii=False, indent=1) + ";\n")
    print(f"{OUT}: {len(board)} board rows on {len(subset)} pairs, {len(short)} short rows")
    for e in data["board"]:
        vs = e.get("vs_rm")
        print(f"  {e['name']:28s} {e['acc']:.3f} [{e['lo']:.3f}-{e['hi']:.3f}]"
              + (f"  vs {best_rm['name']}: {vs['diff']:+.3f} ({vs['lo']:+.3f}..{vs['hi']:+.3f}) p={vs['p_better']:.2f}" if vs else ""))
    print("  ceiling:", {k: v for k, v in ceiling.items() if k != "votes"})
    print("  arena:", {k: v for k, v in data["arena"].items() if k != "rows"})
    for r in data["arena"]["rows"]:
        print(f"    {r['name']:20s} ours #{r['rank']}  arena #{r['arena_rank']}")


if __name__ == "__main__":
    main()
