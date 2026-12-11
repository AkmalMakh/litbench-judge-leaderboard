"""Write every verdict on the leaderboard's pairs to one CSV, one row per story pair.

Same pairs and judges as the leaderboard (make_site.py): the pairs every main judge
finished in both A/B orders. No story text, only ids, lengths, upvotes and verdicts.

  python export_per_pair.py   # -> exports/per_pair_results.csv
"""
import csv

from common import RESULTS, ROOT, load_pairs
from make_site import MAIN, RMS, complete
from score import load_run, load_saa

OUT = ROOT / "exports" / "per_pair_results.csv"
ORDERS = ("chosen_first", "rejected_first")


def code(pick):
    """1 = picked the readers' story, 0 = picked the other one, blank = no readable verdict."""
    return {"chosen": 1, "rejected": 0}.get(pick, "")


def main():
    plist = load_pairs()
    pairs = {p["pair"]: p for p in plist}
    first100 = {p["pair"] for p in plist[:100]}
    runs = {n: load_run(RESULTS / f"{n}.jsonl") for n in MAIN}
    subset = set.intersection(*(complete(df) for df in runs.values()))
    order = [p["pair"] for p in plist if p["pair"] in subset]

    judge = {n: {(r.pair, r.order): code(r.pick) for r in df.itertuples()} for n, df in runs.items()}
    rms = {}
    for f, (name, kind) in RMS.items():
        d = load_saa(f, pairs)
        rms[name] = (kind, {r.pair: (code(r.pick), r.order) for r in d.itertuples()})
    top4 = sorted(MAIN, key=lambda n: -sum(judge[n].get((p, o)) == 1 for p in order for o in ORDERS))[:4]

    head = ["pair", "seq", "in_first100", "prompt", "chosen_comment_id", "rejected_comment_id",
            "chosen_upvotes", "rejected_upvotes", "chosen_words", "rejected_words", "readers_story_longer"]
    head += [f"{n}__{o}" for n in MAIN for o in ORDERS]
    head += [f"rm__{name}" for name in rms] + [f"rm__{name}__order" for name in rms]
    head += ["judge_votes_of_14", "top4_wrong_both_orders", "rm_plain_votes_of_6", "rm_cot_votes_of_5"]

    rows = []
    for seq, pid in enumerate(order, 1):
        p = pairs[pid]
        row = {"pair": pid, "seq": seq, "in_first100": int(pid in first100), "prompt": p["prompt"],
               "chosen_comment_id": p["chosen_comment_id"], "rejected_comment_id": p["rejected_comment_id"],
               "chosen_upvotes": p["chosen_upvotes"], "rejected_upvotes": p["rejected_upvotes"],
               "chosen_words": p["chosen_words"], "rejected_words": p["rejected_words"],
               "readers_story_longer": int(p["chosen_words"] > p["rejected_words"])}
        for n in MAIN:
            for o in ORDERS:
                row[f"{n}__{o}"] = judge[n].get((pid, o), "")
        for name, (kind, v) in rms.items():
            verdict, o = v.get(pid, ("", ""))
            row[f"rm__{name}"], row[f"rm__{name}__order"] = verdict, o
        row["judge_votes_of_14"] = sum(row[f"{n}__{o}"] == 1 for n in MAIN for o in ORDERS)
        row["top4_wrong_both_orders"] = int(all(row[f"{n}__{o}"] != 1 for n in top4 for o in ORDERS))
        row["rm_plain_votes_of_6"] = sum(row[f"rm__{nm}"] == 1 for nm, (k, _) in rms.items() if k == "rm")
        row["rm_cot_votes_of_5"] = sum(row[f"rm__{nm}"] == 1 for nm, (k, _) in rms.items() if k == "rm-cot")
        rows.append(row)

    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=head)
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT}: {len(rows)} pairs, {len(head)} columns; top four judges: {', '.join(top4)}")
    for n in MAIN:
        right = sum(r[f"{n}__{o}"] == 1 for r in rows for o in ORDERS)
        print(f"  {n:20s} {right / (2 * len(rows)):.4f}")
    print("  all 14 wrong:", sum(r["judge_votes_of_14"] == 0 for r in rows),
          " top4 wrong both ways:", sum(r["top4_wrong_both_orders"] for r in rows),
          " all 14 right:", sum(r["judge_votes_of_14"] == 14 for r in rows))


if __name__ == "__main__":
    main()
