# Constraint-Guided Action Generation from Long-Term Memory

Course project (CU Boulder): do explicit, symbolically checked constraints make the tool calls a personalized LLM agent derives from long-term memory more reliable?

## Repo layout

```
dataset/        case generator: constraint library + generate.py
eval/           standalone checker + metrics + sanity baselines
data/v0/        generated cases (dev 200 / test 600) + stats.md
pipeline/       retrieval → extraction → compilation → verification → repair  (TODO)
scripts/        experiment runners (TODO)
results/        model predictions & metrics (git-ignored)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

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

## Roadmap

- [x] Dataset v0 (template-based, 6 hard + 3 soft constraint types)
- [ ] LLM-only baseline (Qwen3-8B)
- [ ] Proposed pipeline: extraction → checker → bounded repair
- [ ] Requirement-prompting / extraction-only baselines, oracle constraints
- [ ] LLM paraphrasing of memories + manual review
- [ ] Llama-3.1-8B-Instruct, Ministral-3-8B-Instruct-2512
- [ ] Know-test metrics (constraint extraction P/R/F1), Recall@k
