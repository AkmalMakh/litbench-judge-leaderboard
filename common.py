"""Shared pieces: data loading, the judge prompt, verdict parsing, result files."""
import json
import os
import re
import threading
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "test.jsonl"
RESULTS = ROOT / "results"

# OpenAI-compatible APIs reachable through run_judge.py --backend openai --provider ...
PROVIDERS = {
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "deepseek": {"base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
}


def load_env(path=ROOT / ".env"):
    """Read KEY=value lines from litbench/.env (git-ignored) into os.environ.

    Values already set in the shell win; empty values are skipped."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip("'\"")
        if k and v:
            os.environ.setdefault(k, v)

# Reddit-Verbose template, verbatim from the official repo (src/dataloader.py,
# QWEN_PROMPT). The SAA-Lab GenRMs were trained on this exact text, and the paper
# lists it among the judge templates. Note: the writing prompt itself is NOT shown.
REDDIT_VERBOSE = """You are evaluating two creative writing responses (A and B) to the same writing prompt. These responses are similar to those posted on Reddit writing subreddits like r/WritingPrompts.

Your task is to predict which response would receive more upvotes from the Reddit community. Reddit users typically upvote creative writing that is engaging, original, well-written, and emotionally resonant.

When making your prediction, consider what makes content popular on Reddit:
- Originality and uniqueness of ideas
- Engaging narrative style and pacing
- Emotional impact and relatability
- Clever twists or satisfying conclusions
- Technical quality of writing

Story A:
{story_a}

Story B:
{story_b}

This is an experiment to test how well language models can predict human preferences in creative writing as expressed through Reddit's voting system.

Your verdict MUST follow this exact format:
Reasoning: [explain which response would likely get more Reddit upvotes and why]
Preferred: [A or B] (the one you predict would get more upvotes)
"""

# Same template but asks for the verdict only (for "reasoning off" runs).
REDDIT_VERBOSE_NO_REASONING = REDDIT_VERBOSE.replace(
    "Your verdict MUST follow this exact format:\n"
    "Reasoning: [explain which response would likely get more Reddit upvotes and why]\n"
    "Preferred: [A or B] (the one you predict would get more upvotes)\n",
    "Answer with no explanation, in exactly this format:\n"
    "Preferred: [A or B] (the one you predict would get more upvotes)\n",
)

PROMPTS = {"reddit_verbose": REDDIT_VERBOSE, "reddit_verbose_noreason": REDDIT_VERBOSE_NO_REASONING}

ORDERS = ("chosen_first", "rejected_first")


def load_pairs(n: int | None = None) -> list[dict]:
    rows = [json.loads(l) for l in DATA.open()]
    rows.sort(key=lambda r: r["rank"])
    return rows[:n] if n else rows


def build_prompt(pair: dict, order: str, template: str = "reddit_verbose") -> str:
    a, b = (pair["chosen"], pair["rejected"]) if order == "chosen_first" else (pair["rejected"], pair["chosen"])
    return PROMPTS[template].format(story_a=a, story_b=b).strip()


# "(?!\s*or\s+[AB])" skips a judge that echoes the template line "Preferred: [A or B]".
_VERDICT = re.compile(r"preferred\s*[:：]?\s*[\*\[\(\"'`\s]*(?:response|story)?\s*([AB])\b(?!\s*or\s+[AB])", re.I)


def parse_verdict(text: str) -> str | None:
    """Return 'A' or 'B' from a judge reply, using the last 'Preferred: X' line."""
    if not text:
        return None
    hits = _VERDICT.findall(text)
    if hits:
        return hits[-1].upper()
    tail = text.strip()[-20:]
    m = re.search(r"\b([AB])\b[\s\.\*\]\)]*$", tail)
    return m.group(1) if m else None


def pick_from_letter(letter: str | None, order: str) -> str | None:
    if letter not in ("A", "B"):
        return None
    chosen_letter = "A" if order == "chosen_first" else "B"
    return "chosen" if letter == chosen_letter else "rejected"


class ResultFile:
    """Append-only JSONL of judgments, keyed by (pair, order). Thread-safe, resumable."""

    def __init__(self, name: str):
        RESULTS.mkdir(exist_ok=True)
        self.path = RESULTS / f"{name}.jsonl"
        self.lock = threading.Lock()
        self.done = set()
        if self.path.exists():
            for line in self.path.open():
                r = json.loads(line)
                if r.get("pick") is not None or r.get("final"):
                    self.done.add((r["pair"], r["order"]))

    def write(self, rec: dict) -> None:
        with self.lock, self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
            if rec.get("pick") is not None or rec.get("final"):
                self.done.add((rec["pair"], rec["order"]))
