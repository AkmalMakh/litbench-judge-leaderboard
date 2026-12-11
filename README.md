# LitBench judge leaderboard

How well do today's AI models judge creative writing? This is an independent rerun of
[LitBench](https://arxiv.org/abs/2507.00769) (Fein et al., 2025) with current judges, scored
against the trained reward models published with the paper.

**Interactive leaderboard:** https://litbench-judge-leaderboard.vercel.app

LitBench pairs two stories written for the same r/WritingPrompts prompt; the label is the
one readers upvoted more. Each judge sees both stories and names the one it expects got
more upvotes. We judged every pair twice, once with each story first, and report the mean.

## Key findings (494 pairs, December 2026)

1. **AI judges have caught up with the trained reward models.** In the 2025 paper, a
   trained reward model scored 78% and the best zero-shot judge (Claude 3.7 Sonnet) 73.1%.
   On the same 494 pairs, the top three judges score 77.6–79.8%, level with or above every
   published SAA-Lab reward model (74.1–76.1%). Only GPT-6.2 Astra comes close to a clear
   win (+3.6 points, 95% CI −0.5 to +7.8).
2. **AI judges lean on length; the trained reward models don't.** Readers preferred the
   longer story in 51.4% of these pairs. Every judge is more accurate when they did (by +4
   to +21 points) and picks the longer story 53–61% of the time. The six plain reward
   models have gaps of −4 to +2 points. On pairs where readers preferred the shorter
   story, the best judge (75.8%) and the best reward model (76.7%) are level.
3. **The top judges miss the same stories.** 16 pairs get all 14 verdicts (7 judges × 2
   orders) wrong, and 36 are wrong in both orders for all of the top four judges. A
   majority vote of the seven judges scores 79.9%, no better than the best single judge
   (79.8%).
4. **Better writers are better judges.** Our judge ranking matches LMArena's Creative
   Writing ranking with Spearman +0.86 (exact permutation p = 0.012).

## Judges tested

Every judge got the same prompt (below) and the same pairs. "Main board" means the first
500 pairs of the seeded order, scored on the 494 pairs every main judge finished in both
orders. Model ids are as the provider reported them in each response.

| Judge | Maker | Model id | Accessed through | Settings | Pairs |
|---|---|---|---|---|---|
| GPT-6.2 Astra | OpenAI | `gpt-6.2-astra` | OpenAI API | API defaults (temperature not supported) | Main board |
| Claude Sonnet 5.5 | Anthropic | `claude-sonnet-5-5` | Claude Code CLI | Thinks when it chooses to; temperature not settable | Main board |
| GPT-6.2 Sol | OpenAI | `gpt-6.2-sol` | OpenAI API | API defaults (temperature not supported) | Main board |
| DeepSeek Flash | DeepSeek | `deepseek-flash` (V4.1-Flash-1017) | DeepSeek API | Thinking on (API default), up to 15k thinking tokens | Main board |
| DeepSeek V4 Pro | DeepSeek | `deepseek-v4-pro` (V4-Pro-0813) | DeepSeek API | Thinking on (API default), up to 15k thinking tokens | Main board |
| GPT-6 Luna | OpenAI | `gpt-6-luna` | OpenAI API | API defaults (temperature not supported) | Main board |
| GPT-4.1 | OpenAI | `gpt-4.1-2025-04-14` | OpenAI API | Temperature 0 | Main board |
| Claude Haiku 5.5 | Anthropic | `claude-haiku-5-5` | Claude Code CLI | As Sonnet | First 100 |
| Qwen 2.5 7B | Alibaba | `qwen2.5:7b` | Ollama, run locally | Temperature 0 | First 100 |

Settings variants, first 100 pairs: GPT-6.2 Sol with `reasoning_effort=high`; DeepSeek V4
Pro with thinking off, and with a verdict-only prompt with thinking on and off.

**Trained reward models (reference rows).** The eleven generative reward models from the
LitBench paper (`SAA-Lab/cwv-genrm_*`: Qwen 1.5B/3B/7B and Llama 1B/3B/8B, plain and
chain-of-thought), trained on LitBench's 43,827 training pairs. We did not rerun them: we
score SAA-Lab's published per-pair verdicts (`SAA-Lab/test_jan23-cwv-genrm_*`) on the same
pairs. Those cover one random A/B order per pair and reproduce the paper's figures.

All runs took place on 7–8 December 2026.

## Results: 494 pairs

| Judge | Acc. | 95% CI | Same verdict both orders | Picks longer | Acc. when preferred story is longer / shorter |
|---|---|---|---|---|---|
| GPT-6.2 Astra | **0.798** | 0.76–0.83 | 0.93 | 0.55 | 0.84 / 0.76 |
| Claude Sonnet 5.5 | 0.779 | 0.75–0.82 | 0.94 | 0.55 | 0.82 / 0.74 |
| GPT-6.2 Sol | 0.776 | 0.74–0.81 | 0.92 | 0.56 | 0.82 / 0.73 |
| SAA GenRM Llama-3B (best reward model on these pairs) | 0.761 | 0.72–0.80 | n/a | 0.51 | 0.76 / 0.76 |
| DeepSeek Flash | 0.760 | 0.73–0.79 | 0.76 | 0.53 | 0.78 / 0.74 |
| SAA GenRM Qwen-7B (best reward model on all 2,480) | 0.747 | 0.71–0.79 | n/a | 0.52 | 0.76 / 0.74 |
| DeepSeek V4 Pro | 0.745 | 0.71–0.78 | 0.75 | 0.53 | 0.77 / 0.72 |
| GPT-6 Luna | 0.744 | 0.71–0.78 | 0.86 | 0.55 | 0.79 / 0.70 |
| GPT-4.1 | 0.722 | 0.69–0.75 | 0.76 | 0.61 | 0.83 / 0.61 |

Intervals are 95% bootstrap intervals over pairs. Paired against GenRM Llama-3B on the
same pairs: Astra +3.6 points (95% CI −0.5 to +7.8, judge better in 96% of resamples),
Sonnet +1.8 (−2.3 to +6.2), Sol +1.5 (−2.7 to +5.7), GPT-4.1 −4.0 (−7.9 to +0.1). All
eleven reward models are on the leaderboard site; full table in `results/summary500.md`.

**Harness check.** On the first 100 pairs we get GPT-4.1 at 71.5% (paper: 70.2%) and
Qwen 2.5 7B at 59.0% (paper: 59.9%).

## Compared with LMArena

LMArena's Creative Writing score (text leaderboard, style control, published 2026-11-22,
Hugging Face dataset `lmarena-ai/leaderboard-dataset`) measures how much people like each
model's own *writing*. `compare_boards.py` holds the numbers.

| Model | Our rank (judge accuracy) | LMArena creative writing (rank of these 8) |
|---|---|---|
| GPT-6.2 Astra | 1 (79.8%) | 1471 (1) |
| Claude Sonnet 5.5 | 2 (77.9%) | 1461 (2) |
| GPT-6.2 Sol | 3 (77.6%) | 1436 (5) |
| DeepSeek Flash | 4 (76.0%) | 1441 (4) |
| DeepSeek V4 Pro | 5 (74.5%) | 1444 (3) |
| GPT-6 Luna | 6 (74.4%) | 1409 (6) |
| GPT-4.1 | 7 (72.2%) | 1403 (7) |
| Claude Haiku 5.5 | 8 (71.5%, first 100 pairs) | 1359 (8) |

Spearman +0.86 on the seven main judges (exact permutation p = 0.012; Kendall +0.71), +0.90
with Haiku. Against LMArena's overall score it is +0.75 (p = 0.03); with seven models the
difference between the two is not meaningful, and general capability likely drives both.
`deepseek-flash` (V4.1-Flash-1017) is not on LMArena, so we use its nearest build (0910);
the older V4-Flash entry gives +0.82. EQ-Bench's Creative Writing and Judgemark boards list
too few of these models to compare.

## Related work since LitBench (checked 2026-12-08)

Semantic Scholar lists 56 papers citing LitBench. Numbers below were checked against each
paper's text, except the last two rows, which are summaries we have not rechecked.

| Paper | What it found | Bearing on these results |
|---|---|---|
| LitBench, EACL 2026 version (Fein et al.) | Judges "approaching the accuracy of specialized reward models"; test set pruned because 65.25% of chosen stories were longer; an RM trained without pruning was length-biased; CoT GenRMs drop to 72%. | Anticipates finding 1 in words; covers reward-model length bias, not judge length bias |
| RM-NLHF (Wang et al., arXiv 2601.07349) | LitBench column: GPT-5 76.2%, Claude 3.7 Sonnet 76.3%, o3 72.0%; their 32B GenRM 74.9%. | Partial support for finding 1; protocols differ |
| UniCreative (Wei et al., 2604.05517) | AC-GenRM (Qwen3-8B trained on LitBench) reaches 0.807 (evaluation split unclear). | A newer trained model may beat the best judge, so finding 1 is stated against SAA-Lab's published models only |
| Scaling Laws for GenRMs (Raychev, Lile, Rafailov, 2610.30765) | No-reasoning Qwen3-32B GenRM agrees 79% with LitBench labels on held-out training data; thinking judges beat answer-only ones. | Reasoning helps trained judges |
| WritingPreferenceBench (Ying et al., 2510.14616) | Reasoning GenRMs 81.8%, zero-shot judges 53.9% on expert labels. | Different labels; reasoning helps |
| Democratic ICAI (Kingslin et al., 2606.28294) | GPT-4o and GPT-5 judges on 2,000 held-out LitBench pairs, 59–72%. | Older judges, lower numbers |
| Nine Judges, Two Effective Votes (2605.29800); Agreement Overstates Evidence (2609.22512) | Judge errors correlate; majority vote no better than the best judge (NLI, RewardBench). | Same pattern as finding 3, other tasks |
| Is the Judge Its Twin? (2609.32196); Dynalize (2610.26496) | Post-training makes small judges more length-swayed; RL against an SAA verifier found length inflation. | Nearby on length, not the same question |

As far as we can tell, nobody had split *judge* accuracy by whether readers preferred the
longer story (finding 2), and correlated judge misses had not been reported for creative
writing (finding 3). Finding 1 was partly anticipated; the new part is testing current
judges against SAA-Lab's own models on the same pairs, in both orders, with paired
intervals.

## Method

- **Data.** LitBench's test set: 2,480 pairs of stories posted under the same
  r/WritingPrompts prompt, labelled by upvotes and balanced so the upvoted story is the
  longer one about half the time. `SAA-Lab/LitBench-Test` holds Reddit ids only;
  `SAA-Lab/LitBench-Test-IDs-Complete-Final` has the rehydrated text, which we use. A fixed
  seeded order means the first N pairs are always the same N.
- **Prompt.** The Reddit-Verbose template, verbatim from the official LitBench code
  (`src/dataloader.py`): predict which story got more upvotes, explain why, name A or B.
  The writing prompt is not shown to the judge, as in the paper. The paper tuned a
  template per model family; we use one template for all.
- **Both orders.** Each pair is judged with the readers' story as A and as B; accuracy is
  the mean. An unreadable answer counts as wrong. Calls that failed on rate limits were
  retried; pairs still missing a verdict from any main judge were dropped for every model.
- **Claude through the CLI.** Claude models ran through the Claude Code CLI, which adds
  about 900 tokens of fixed context and cannot set temperature.
- **Length gap.** Accuracy on pairs where the readers' story is longer, minus accuracy
  where it is shorter.

## Smaller runs (first 100 pairs)

| Judge | Acc. | 95% CI | Same verdict both orders | Picks "A" | Picks longer |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 | 0.790 | 0.71–0.86 | 0.92 | 0.52 | 0.61 |
| GPT-6.2 Sol, `reasoning_effort=high` | 0.790 | 0.72–0.86 | 0.92 | 0.53 | 0.65 |
| GPT-6.2 Astra | 0.785 | 0.71–0.86 | 0.95 | 0.53 | 0.64 |
| GPT-6.2 Sol | 0.785 | 0.71–0.86 | 0.95 | 0.51 | 0.65 |
| GPT-6 Luna | 0.765 | 0.69–0.84 | 0.89 | 0.45 | 0.64 |
| DeepSeek Flash | 0.760 | 0.70–0.83 | 0.74 | 0.63 | 0.59 |
| DeepSeek V4 Pro | 0.755 | 0.68–0.83 | 0.85 | 0.58 | 0.60 |
| Claude Haiku 5.5 | 0.715 | 0.64–0.79 | 0.89 | 0.53 | 0.64 |
| GPT-4.1 | 0.715 | 0.64–0.79 | 0.83 | 0.57 | 0.70 |
| Qwen 2.5 7B (local) | 0.590 | 0.52–0.67 | 0.78 | 0.59 | 0.67 |

With 100 pairs the interval is about ±8 points; read these as directions.

**Reasoning on and off (DeepSeek V4 Pro).** Thinking on: 0.755 with a written explanation,
0.750 verdict only. Thinking off: 0.685 with a written explanation (picks "A" 77% of the
time, same verdict in both orders 0.47), 0.735 verdict only. Thinking never lowered
accuracy; the worst setting is a written explanation without thinking, mostly through
position bias. GPT-6.2 Sol cannot turn reasoning fully off, so it gives no on/off contrast.

## Files

| Path | What it is |
|---|---|
| `results/<run>.jsonl` | Every judge call: pair, A/B order, verdict, raw answer, tokens, latency. |
| `results/<run>.meta.json` | The exact settings of each run. |
| `results/summary500.md`, `summary.md` | Score tables for the 494-pair board and the 100-pair runs. |
| `exports/per_pair_results.csv` | One row per board pair: Reddit comment ids, upvotes, word counts, each main judge's verdict in both orders, each reward model's verdict and order, and vote counts. Verdicts: 1 = picked the readers' story, 0 = picked the other, blank = no readable answer. No story text. |
| `site/` | The leaderboard page (static; `make_site.py` writes `site/data.js`). |

## Reproduce

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pandas pyarrow huggingface_hub requests tqdm tabulate torch transformers
.venv/bin/python prepare_data.py                 # downloads the test set -> data/test.jsonl
.venv/bin/python run_judge.py --name gpt-4.1 --backend openai --model gpt-4.1 --n 100 --workers 8
.venv/bin/python score.py --common               # score every run on shared pairs
.venv/bin/python export_per_pair.py              # -> exports/per_pair_results.csv
.venv/bin/python make_site.py                    # -> site/data.js
```

API keys go in a `.env` file next to the scripts (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`,
optionally `OPENROUTER_API_KEY`); it is git-ignored.

| Script | What it does |
|---|---|
| `run_judge.py` | An LLM as zero-shot judge, both A/B orders. Backends: `ollama`, `claude-cli`, `anthropic`, `openai` (OpenAI, DeepSeek or OpenRouter via `--provider`). Resumable. |
| `run_genrm.py` | Scores SAA-Lab's generative reward models locally (prompt checked byte-identical to SAA-Lab's own inference). |
| `score.py` | Accuracy, bootstrap CI, position bias, A/B consistency, length bias; adds the published reward-model verdicts. |
| `paired.py` | Paired bootstrap of each judge against each reward model on the same pairs. |
| `compare_boards.py` | Rank agreement with LMArena (Spearman, Kendall, exact permutation p). |
| `export_per_pair.py` | Writes `exports/per_pair_results.csv`. |
| `make_site.py` | Builds the leaderboard's data file. |
| `list_models.py` | Lists the models an API key can use. |

## Limitations

- 494 of the 2,480 test pairs, so differences of a few points are within noise; the paired
  comparisons are the sharper test.
- Upvotes are a noisy label: they also reflect when a story was posted and who saw it.
  Some shared misses may be pairs where careful readers would side with the judges.
- Choosing the best of eleven reward models on these pairs flatters the reward models
  slightly; their published verdicts cover one A/B order each.
- One prompt for all judges; per-model prompt tuning could change the order.

## Credits

LitBench: Fein, Russo, Xiang, Jolly, Rafailov and Haber, 2025. [Paper](https://arxiv.org/abs/2507.00769) ·
[code](https://github.com/drfein/LitBench) ·
[datasets and reward models](https://huggingface.co/SAA-Lab). This project is not
affiliated with the LitBench authors. The stories come from Reddit via the LitBench
release and keep their original terms.
