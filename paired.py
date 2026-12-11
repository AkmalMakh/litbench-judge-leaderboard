"""Paired comparison of judges against SAA-Lab's published reward models.

On the pairs every listed judge finished in both orders, takes each pair's judge accuracy
(0, 0.5 or 1, averaged over the two orders) minus the reward model's (0 or 1, one order)
and bootstraps the mean difference over pairs. Pairing removes the variance shared by
both, so it separates judges from reward models with far fewer pairs than comparing two
independent confidence intervals.

  python paired.py gpt-6.2-astra gpt-6.2-sol deepseek-v4-pro
"""
import sys

import numpy as np
import pandas as pd

from common import RESULTS, load_pairs
from score import SAA_REF, load_run, load_saa


def per_pair(df):
    df = df[df["pair"].isin(df.groupby("pair")["order"].nunique().loc[lambda c: c == 2].index)]
    return (df["pick"] == "chosen").groupby(df["pair"]).mean()


def main(names, boot=5000):
    pairs = {p["pair"]: p for p in load_pairs()}
    judges = {n: per_pair(load_run(RESULTS / f"{n}.jsonl")) for n in names}
    common = set.intersection(*(set(s.index) for s in judges.values()))
    refs = {}
    for label, f in SAA_REF.items():
        d = load_saa(f, pairs)
        refs[label] = (d["pick"] == "chosen").groupby(d["pair"]).mean()
        common &= set(refs[label].index)
    idx = sorted(common)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(idx), size=(boot, len(idx)))
    rows = []
    for jn, js in judges.items():
        for rn, rs in refs.items():
            diff = js.loc[idx].to_numpy() - rs.loc[idx].to_numpy()
            bs = diff[draws].mean(axis=1)
            rows.append({"judge": jn, "vs": rn.replace(" (published)", ""), "pairs": len(idx),
                         "judge_acc": js.loc[idx].mean(), "rm_acc": rs.loc[idx].mean(),
                         "diff": diff.mean(),
                         "ci95": f"{np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f}",
                         "p_judge_better": (bs > 0).mean()})
    out = pd.DataFrame(rows)
    print(out.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main(sys.argv[1:])
