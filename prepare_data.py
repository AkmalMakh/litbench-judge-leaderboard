"""Build data/test.jsonl: the 2,480-pair LitBench test set with metadata.

Source: SAA-Lab/LitBench-Test-IDs-Complete-Final (default config), which already
contains the rehydrated story text, so no Reddit API credentials are needed.

Each pair gets a fixed `rank` from a seeded shuffle, so `--n 200` in the runners
always means the same 200 pairs and smaller samples are nested in larger ones.
"""
import json
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "test.jsonl"
SEED = 0


def words(s: str) -> int:
    return len(s.split())


def main() -> None:
    path = hf_hub_download(
        "SAA-Lab/LitBench-Test-IDs-Complete-Final",
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    df = pd.read_parquet(path)
    assert len(df) == 2480, len(df)

    order = list(range(len(df)))
    random.Random(SEED).shuffle(order)
    rank_of = {idx: r for r, idx in enumerate(order)}

    rows = []
    for i, r in df.iterrows():
        c, rj = r["chosen_story"].strip(), r["rejected_story"].strip()
        assert c and rj and c != rj, f"bad pair {i}"
        rows.append(
            {
                "pair": int(i),
                "rank": rank_of[i],
                "prompt": r["prompt"].strip(),
                "chosen": c,
                "rejected": rj,
                "chosen_words": words(c),
                "rejected_words": words(rj),
                "chosen_upvotes": int(r["chosen_upvotes"]),
                "rejected_upvotes": int(r["rejected_upvotes"]),
                "chosen_time": str(r["chosen_timestamp"]),
                "rejected_time": str(r["rejected_timestamp"]),
                "chosen_comment_id": r["chosen_comment_id"],
                "rejected_comment_id": r["rejected_comment_id"],
            }
        )
    rows.sort(key=lambda x: x["rank"])
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    longer = sum(r["chosen_words"] > r["rejected_words"] for r in rows) / len(rows)
    print(f"wrote {len(rows)} pairs to {OUT}")
    print(f"chosen story longer in {longer:.1%} of pairs (paper debiased this to ~50%)")
    print(f"median words: chosen {pd.Series([r['chosen_words'] for r in rows]).median():.0f}, "
          f"rejected {pd.Series([r['rejected_words'] for r in rows]).median():.0f}")


if __name__ == "__main__":
    main()
