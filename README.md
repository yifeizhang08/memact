# Constraint-Guided Action Generation from Long-Term Memory

Course project (CU Boulder): do explicit, symbolically checked constraints make the tool calls a personalized LLM agent derives from long-term memory more reliable?

## Repo layout

```
dataset/        case generator: constraint library + generate.py
eval/           standalone checker + metrics + sanity baselines
data/v0/        generated cases (dev 200 / test 600) + stats.md
pipeline/       retrieval, prompts, LLM backends, constraint compiler + checker
scripts/        run.py (all methods), blanca_job.sh (Slurm), summarize.py
results/        model predictions & metrics (git-ignored)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running on CURC Blanca

Step-by-step guide: [`docs/BLANCA_SETUP.md`](docs/BLANCA_SETUP.md) (group `blanca-clearlab2`).

CPU-only pipeline check without a GPU (mock LLM; the numbers it prints are meaningless):

```bash
python scripts/run.py --method proposed --backend mock --k 0 --limit 50 --out /tmp/mock
```

## Methods (`scripts/run.py --method ...`)

| method | what it does |
|---|---|
| `llm_only` | request + retrieved memories → tool call |
| `req_prompt` | list the requirements in natural language first, then the tool call (one LLM call) |
| `extract_only` | LLM extracts JSON constraints → actor sees them, no verification |
| `proposed` | extraction → Pydantic validation + compilation → feasibility check (conflict → clarify, no slot → abstain) → act → verify → up to B repairs; unverified → abstain |
| `oracle_constraints` | `proposed` with gold constraints instead of extracted ones |

`--oracle_retrieval` swaps in gold memories; `--k` sets retrieval top-k. Every run writes `results/<tag>.{preds,log}.jsonl` and `.metrics.json`. For the Know test, run `python eval/know_metrics.py --data data/v0/test.jsonl --log results/<tag>.log.jsonl`.

## Regenerate the dataset

```bash
python dataset/generate.py --n 800 --seed 0 --out data/v0
```

Gold labels come from exhaustive enumeration on a 15-minute grid and are cross-checked with Z3 (when `z3-solver` is installed). See `data/v0/stats.md` for the composition.

| bucket | share | expected behavior |
|---|---|---|
| plain_feasible | 45% | act |
| request_override | 12% | act |
| superseded | 13% | act |
| memory_conflict | 15% | clarify |
| no_slot | 15% | abstain |

30% of cases carry a conditional exception. Template-level split: phrasings 0–1 go to dev, phrasings 2–3 go to test.

## Evaluate

```bash
python eval/evaluate.py --data data/v0/test.jsonl --baselines          # sanity baselines
python eval/evaluate.py --data data/v0/test.jsonl --pred results/x.jsonl
```

Prediction format: one JSON object per line.

```json
{"case_id": "sched_00012", "behavior": "act",
 "action": {"tool": "create_event", "date": "2026-12-08", "start_time": "14:00",
            "duration_min": 45, "location": "zoom", "event_type": "team", "attendees": ["Lena"]}}
{"case_id": "sched_00013", "behavior": "clarify"}
```

| baseline (test, n=600) | task success |
|---|---|
| random free slot | 23.8% |
| earliest free slot | 9.2% |
| oracle (gold) | 100% |

## Results (v2, test split, n = 600, Qwen3-14B)

| setting | task success | hard-rule sat. (executed) | clarify | abstain | LLM calls |
|---|---|---|---|---|---|
| LLM-only | 0.193 | 0.217 | 0.045 | 0.225 | 1.00 |
| Requirement prompting | 0.217 | 0.228 | 0.048 | 0.278 | 1.00 |
| Extraction only | 0.262 | 0.293 | 0.200 | 0.105 | 2.00 |
| **Proposed** (extract → verify → repair, B = 2) | **0.695** | 0.872 | 0.117 | 0.375 | 2.56 |
| Oracle constraints | 0.768 | 1.000 | 0.150 | 0.382 | 1.51 |

Full breakdowns (by bucket and by number of constraints) are in `results/v2/summary.md`. Run 1 (`results/`, not committed) had a JSON-list parsing bug that dropped every extracted constraint; v2 includes that fix, corrected repair feedback, allowed dates listed in all prompts, and tolerance for hard/soft-mislabeled extractions.

## Roadmap

- [x] Dataset v0 (template-based, 6 hard + 3 soft constraint types)
- [x] All 5 settings implemented (`scripts/run.py`)
- [x] Run on Blanca with Qwen3-14B (single model, per instructor)
- [ ] LLM paraphrasing of memories + manual review
- [x] Know-test metrics (`eval/know_metrics.py`), Recall@k
- [ ] Solver-proposed candidates + soft-preference ranking (currently a single proposal per round)
- [ ] Extraction prompt tuned on dev (location rules, hard vs soft, request overrides)
