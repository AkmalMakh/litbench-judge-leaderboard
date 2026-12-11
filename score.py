"""Summarize every results/*.jsonl run against the human labels.

Metrics (per judge, over pairs judged in both orders)
  acc            paper metric: share of judgments picking the human-preferred story,
                 averaged over both A/B orders; unparsed replies count as wrong
  ci95           bootstrap 95% interval over pairs
  both_right     pairs where the judge picked the human story in BOTH orders
  consistent     pairs where the judge picked the same story in both orders
  picks_A        share of verdicts that say "A" (0.50 = no position bias)
  picks_longer   share of verdicts for the longer story (humans: ~0.51 on the full set)
  acc_ch_longer / acc_ch_shorter   accuracy when the human-preferred story is the
                 longer / shorter one; a big gap means the judge leans on length

Also scores SAA-Lab's published GenRM verdicts (one random order per pair, from
data/saa_outputs) on the same pairs, as reference rows.

  python score.py                 # each judge on all pairs it finished
  python score.py --common        # all judges restricted to the pairs every judge finished
  python score.py --common --runs gpt-6.2-sol deepseek-v4-pro --out results/summary500
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS, load_pairs

SAA = Path(__file__).parent / "data" / "saa_outputs"
SAA_REF = {
    "SAA GenRM Qwen-7B (published)": "test_jan23-cwv-genrm_qwen7b-ckptNone",
    "SAA GenRM Qwen-1.5B (published)": "test_jan23-cwv-genrm_qwen1.5b-ckptNone",
    "SAA GenRM-CoT Qwen-7B (published)": "test_jan23-cwv-genrm_cot_qwen7b-ckptglobal_step_324",
}


def load_run(path: Path) -> pd.DataFrame:
    recs = [json.loads(l) for l in path.open()]
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    df = df[df["final"].fillna(False).astype(bool)]
    return df.drop_duplicates(["pair", "order"], keep="last")


def load_saa(name: str, pairs: dict) -> pd.DataFrame:
    f = SAA / f"{name}.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    # Stories recur across pairs (3,543 stories in 2,480 pairs): key on both texts.
    by_text = {(p["chosen"].strip(), p["rejected"].strip()): p["pair"] for p in pairs.values()}
    out = []
    for _, r in df.iterrows():
        pid = by_text.get((r["chosen_body"].strip(), r["rejected_body"].strip()))
        if pid is None:
            continue
        order = "chosen_first" if r["answer"] == "A" else "rejected_first"
        letter = r["preferred"] if r["preferred"] in ("A", "B") else None
        pick = None if letter is None else ("chosen" if r["is_correct"] else "rejected")
        out.append({"pair": pid, "order": order, "letter": letter, "pick": pick})
    return pd.DataFrame(out)


def metrics(df: pd.DataFrame, pairs: dict, both_orders: bool = True, boot: int = 2000) -> dict:
    df = df.copy()
    if both_orders:
        full = df.groupby("pair")["order"].nunique()
        df = df[df["pair"].isin(full[full == 2].index)]
    if df.empty:
        return {}
    df["correct"] = (df["pick"] == "chosen").astype(float)
    ch_longer = df["pair"].map(lambda p: pairs[p]["chosen_words"] > pairs[p]["rejected_words"])
    valid = df["pick"].notna()
    picked_longer = np.where(df["pick"] == "chosen", ch_longer, ~ch_longer)

    per_pair = df.groupby("pair")["correct"].mean()
    rng = np.random.default_rng(0)
    vals = per_pair.to_numpy()
    bs = [rng.choice(vals, len(vals)).mean() for _ in range(boot)]

    m = {
        "pairs": len(per_pair),
        "acc": per_pair.mean(),
        "ci95": f"{np.percentile(bs, 2.5):.3f}–{np.percentile(bs, 97.5):.3f}",
        "picks_A": (df.loc[valid, "letter"] == "A").mean(),
        "picks_longer": picked_longer[valid.to_numpy()].mean(),
        "acc_ch_longer": df.loc[ch_longer, "correct"].mean(),
        "acc_ch_shorter": df.loc[~ch_longer, "correct"].mean(),
        "unparsed": 1 - valid.mean(),
    }
    if both_orders:
        g = df.groupby("pair")["pick"].agg(list)
        m["both_right"] = g.map(lambda x: x == ["chosen", "chosen"]).mean()
        m["consistent"] = g.map(lambda x: len(x) == 2 and x[0] == x[1] and x[0] is not None).mean()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--common", action="store_true", help="restrict to pairs every run finished")
    ap.add_argument("--runs", nargs="+", help="only these results/<name>.jsonl runs (default: all)")
    ap.add_argument("--out", default=str(RESULTS / "summary"))
    args = ap.parse_args()

    pairs = {p["pair"]: p for p in load_pairs()}
    runs = {p.stem: load_run(p) for p in sorted(RESULTS.glob("*.jsonl"))}
    if args.runs:
        missing = set(args.runs) - set(runs)
        if missing:
            raise SystemExit(f"no results for: {', '.join(sorted(missing))}")
        runs = {k: runs[k] for k in args.runs}
    runs = {k: v for k, v in runs.items() if not v.empty}

    def complete_pairs(df):
        c = df.groupby("pair")["order"].nunique()
        return set(c[c == 2].index)

    subset = None
    if args.common and runs:
        subset = set.intersection(*(complete_pairs(v) for v in runs.values()))

    rows = []
    for name, df in runs.items():
        if subset is not None:
            df = df[df["pair"].isin(subset)]
        m = metrics(df, pairs)
        if m:
            rows.append({"judge": name, **m})
    for label, f in SAA_REF.items():
        df = load_saa(f, pairs)
        if df.empty:
            continue
        if subset is not None:
            df = df[df["pair"].isin(subset)]
        m = metrics(df, pairs, both_orders=False)
        if m:
            rows.append({"judge": label + ("" if subset is not None else " [all 2480]"), **m})

    out = pd.DataFrame(rows).sort_values("acc", ascending=False)
    cols = ["judge", "pairs", "acc", "ci95", "both_right", "consistent", "picks_A", "picks_longer",
            "acc_ch_longer", "acc_ch_shorter", "unparsed"]
    out = out[[c for c in cols if c in out]]
    human_longer = np.mean([pairs[p]["chosen_words"] > pairs[p]["rejected_words"] for p in (subset or pairs)])
    title = (f"LitBench judges, {'common subset of ' + str(len(subset)) + ' pairs' if subset else 'each on its own pairs'}"
             f" (human-preferred story is longer in {human_longer:.1%} of these pairs)")
    md = f"## {title}\n\n" + out.to_markdown(index=False, floatfmt=".3f")
    Path(args.out + ".md").write_text(md + "\n")
    out.to_csv(args.out + ".csv", index=False)
    print(md)


if __name__ == "__main__":
    main()
