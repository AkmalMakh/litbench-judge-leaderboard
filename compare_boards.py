"""Compare our LitBench judge ranking with public leaderboards (Sprint 1 task).

Our score: accuracy as a judge on the 494 common LitBench pairs (Haiku: first 100 only).
LMArena: text leaderboard, Creative Writing category, style control, published 2026-11-22
(Hugging Face dataset lmarena-ai/leaderboard-dataset, text_style_control/latest). That is
how well humans like each model's *writing*, not its judging.

DeepSeek API ids map to dated builds (api-docs.deepseek.com pricing page, read 2026-12-08):
deepseek-v4-pro -> DeepSeek-V4-Pro-0813 (Arena "DeepSeek-V4-Pro (High, 20260813)");
deepseek-flash -> DeepSeek-V4.1-Flash-1017, not on Arena; nearest is the 0910 build, and
the older "DeepSeek-V4-Flash" is shown as an alternative.

  python compare_boards.py
"""
from itertools import permutations

import numpy as np

OURS = {  # judge accuracy, LitBench
    "GPT-6.2 Astra": 0.798, "Claude Sonnet 5.5": 0.779, "GPT-6.2 Sol": 0.776,
    "DeepSeek Flash": 0.760, "DeepSeek V4 Pro": 0.745, "GPT-6 Luna": 0.744, "GPT-4.1": 0.722,
    "Claude Haiku 5.5": 0.715,  # first 100 pairs only
}
ARENA_CW = {  # LMArena creative writing score, 2026-11-22
    "GPT-6.2 Astra": 1471.03, "Claude Sonnet 5.5": 1461.29, "GPT-6.2 Sol": 1435.84,
    "DeepSeek Flash": 1440.54, "DeepSeek V4 Pro": 1443.99, "GPT-6 Luna": 1409.07,
    "GPT-4.1": 1402.73, "Claude Haiku 5.5": 1359.46,
}
ARENA_OVERALL = {
    "GPT-6.2 Astra": 1466.66, "Claude Sonnet 5.5": 1472.97, "GPT-6.2 Sol": 1463.68,
    "DeepSeek Flash": 1474.37, "DeepSeek V4 Pro": 1463.60, "GPT-6 Luna": 1442.99,
    "GPT-4.1": 1414.53, "Claude Haiku 5.5": 1421.13,
}
FLASH_ALT = {"cw": 1407.56, "overall": 1435.59}  # older "DeepSeek-V4-Flash" entry


def ranks(v):
    return np.argsort(np.argsort(-np.asarray(v))) + 1.0


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return np.corrcoef(ra, rb)[0, 1]


def kendall(a, b):
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


def exact_p(a, b, stat):
    """One-sided exact permutation p: share of orderings of b at least as concordant."""
    obs = stat(a, b)
    hits = sum(stat(a, list(p)) >= obs - 1e-12 for p in permutations(b))
    return obs, hits / np.prod(range(1, len(b) + 1))


def report(label, board, names):
    a = [OURS[n] for n in names]
    b = [board[n] for n in names]
    rho, p_rho = exact_p(a, b, spearman)
    tau, p_tau = exact_p(a, b, kendall)
    print(f"{label:52s} n={len(names)}  Spearman {rho:+.3f} (p={p_rho:.3f})  Kendall {tau:+.3f} (p={p_tau:.3f})")


def main():
    main7 = [n for n in OURS if n != "Claude Haiku 5.5"]
    all8 = list(OURS)
    print("Rank table (ours vs LMArena creative writing):")
    for n, r1, r2 in zip(all8, ranks([OURS[n] for n in all8]), ranks([ARENA_CW[n] for n in all8])):
        print(f"  {n:20s} ours #{int(r1)}  arena-cw #{int(r2)}")
    report("LMArena creative writing, 7 judges on 494 pairs", ARENA_CW, main7)
    report("LMArena creative writing, + Haiku (100 pairs)", ARENA_CW, all8)
    report("LMArena overall, 7 judges", ARENA_OVERALL, main7)
    alt = dict(ARENA_CW, **{"DeepSeek Flash": FLASH_ALT["cw"]})
    report("LMArena creative writing, older Flash entry, 7 judges", alt, main7)


if __name__ == "__main__":
    main()
