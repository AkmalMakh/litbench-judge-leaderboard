"""Score LitBench pairs with SAA-Lab's generative reward models (GenRM, no CoT).

Replicates SAA-Lab's own inference (see their test_jan23-cwv-genrm_* datasets):
the "direct" prompt below as a single user chat message, chat template applied,
answer "Preferred: A|B". Instead of sampling we read the next-token logits after
"Preferred:" and compare " A" vs " B" (same as greedy decoding, plus a margin).

  python run_genrm.py --model SAA-Lab/cwv-genrm_qwen1.5b --name genrm-qwen1.5b --n 2480
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import ORDERS, ResultFile, load_pairs, pick_from_letter

DIRECT_PROMPT = """Evaluate creative writing responses A and B.

Story A:
{story_a}

Story B:
{story_b}

Consider these aspects:
- Originality: unique concepts, unexpected elements
- Imagery: sensory language and descriptions
- Emotional impact: how the writing affects the reader
- Coherence: logical flow and narrative structure
- Technical skill: language use and style

FORMAT REQUIRED:
Preferred: [A or B]
"""


def user_prompt(pair, order):
    a, b = (pair["chosen"], pair["rejected"]) if order == "chosen_first" else (pair["rejected"], pair["chosen"])
    return DIRECT_PROMPT.format(story_a=a, story_b=b).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SAA-Lab/cwv-genrm_qwen1.5b")
    ap.add_argument("--name", default="genrm-qwen1.5b")
    ap.add_argument("--n", type=int, default=2480)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(args.device).eval()

    # Token ids for the verdict letters as they follow "Preferred:".
    ids = {}
    for L in "AB":
        full = tok.encode("Preferred: " + L, add_special_tokens=False)
        head = tok.encode("Preferred:", add_special_tokens=False)
        assert full[: len(head)] == head and len(full) == len(head) + 1, (L, full, head)
        ids[L] = full[-1]

    rf = ResultFile(args.name)
    jobs = [(p, o) for p in load_pairs(args.n) for o in ORDERS if (p["pair"], o) not in rf.done]
    print(f"[{args.name}] {len(jobs)} to score on {args.device}", flush=True)
    t0, correct = time.time(), 0
    for i, (pair, order) in enumerate(jobs, 1):
        text = tok.apply_chat_template([{"role": "user", "content": user_prompt(pair, order)}],
                                       tokenize=False, add_generation_prompt=True) + "Preferred:"
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(args.device)
        with torch.no_grad():
            logits = model(**enc, logits_to_keep=1).logits[0, -1].float()
        la, lb = logits[ids["A"]].item(), logits[ids["B"]].item()
        letter = "A" if la >= lb else "B"
        top = tok.decode(int(logits.argmax()))
        pick = pick_from_letter(letter, order)
        correct += pick == "chosen"
        rf.write({"pair": pair["pair"], "order": order, "letter": letter, "pick": pick, "final": True,
                  "margin": round(la - lb, 4), "top_token": top, "n_tokens": enc["input_ids"].shape[1]})
        if i % 25 == 0 or i == len(jobs):
            el = time.time() - t0
            print(f"[{args.name}] {i}/{len(jobs)} acc {correct / i:.3f}  {el / i:.2f}s/item  "
                  f"eta {(len(jobs) - i) * el / i / 60:.0f} min", flush=True)
            if args.device == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
