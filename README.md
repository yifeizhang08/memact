# memact: Constraint-Guided Action Generation from Long-Term Memory

Course project, University of Colorado Boulder (Yifei Zhang).

A personalized LLM agent can retrieve what a user said earlier ("no meetings before 10", "I need 30 minutes between meetings") and still produce a tool call that breaks it. This project tests whether separating **requirement interpretation** (done by the LLM) from **action verification** (done by deterministic code) makes memory-grounded tool calls more reliable.

The pipeline retrieves memories, has the LLM extract typed constraints, checks whether the constraints can be satisfied at all (contradiction → clarify, full calendar → abstain), verifies every proposed `create_event` call, and returns violated constraints to the model for up to two repairs. An unverified call is never executed.

The paper is in [`paper/`](paper/).

## Results

600 test cases, Qwen3-14B (non-thinking, greedy), one run. Task success means the right decision (act, clarify, or abstain) and, if the agent acts, no gold hard rule broken.

| setting | task success [95% CI] | hard-rule sat. (executed) | LLM calls |
|---|---|---|---|
| LLM-only | 19.3 [16.0, 22.5] | 21.7 | 1.00 |
| Requirement prompting | 21.7 [18.5, 24.8] | 22.8 | 1.00 |
| Extraction only (no verification) | 26.2 [22.7, 29.8] | 29.3 | 2.00 |
| **Proposed** (extract → verify → repair, B = 2) | **69.5** [65.7, 73.2] | 87.2 | 2.56 |
| ↳ + oracle retrieval | 75.3 [71.8, 78.7] | 91.9 | 2.52 |
| ↳ + verified candidates (LLM chooses) | 85.0 [82.2, 87.7] | 83.5 | 1.83 |
| ↳ + symbolic selection (checker chooses) | 85.5 [82.5, 88.3] | 82.5 | 1.00 |
| Oracle constraints | 76.8 [73.3, 80.0] | 100.0 | 1.51 |

Main findings:
- Verification, not structure alone, gives most of the gain (26.2 → 69.5).
- Baseline errors concentrate on rules that must be checked against the calendar (overlaps, gaps, daily cap); simple thresholds are mostly respected.
- The full pipeline is limited mainly by proposing a valid slot. When the checker supplies verified candidates, task success reaches about 85%, and the remaining errors come from retrieval and extraction.

Limitations: one synthetic domain (calendar scheduling, one tool), template-based memories, one model, one run. The candidate-based variants assume an action space small enough to enumerate. See the paper's Limitations section.

## Repository layout

```
dataset/      constraint library (constraints.py) and case generator (generate.py)
data/v0/      generated cases: dev.jsonl (200), test.jsonl (600), stats.md
pipeline/     retrieval, prompts, LLM backends (vLLM / transformers / mock), constraint compiler and checker
eval/         evaluate.py (task metrics, sanity baselines), know_metrics.py (extraction P/R/F1)
scripts/      run.py (all methods), blanca_job.sh (Slurm), summarize.py, analyze.py, solver_select.py
results/      v2: main settings; v3: verified candidates and symbolic selection; v3_oracleR: oracle retrieval
              (summaries and metrics are tracked; predictions and logs stay local)
docs/         BLANCA_SETUP.md: environment and job setup on CURC Blanca
paper/        paper.tex, custom.bib, acl.sty (local approximation of the ACL style)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # vLLM needs a GPU; the rest runs on CPU
```

On CURC Blanca, follow [`docs/BLANCA_SETUP.md`](docs/BLANCA_SETUP.md).

## Reproducing

**Dataset** (CPU, a few seconds; gold labels are cross-checked with Z3 when `z3-solver` is installed):

```bash
python dataset/generate.py --n 800 --seed 0 --out data/v0
python eval/evaluate.py --data data/v0/test.jsonl --baselines   # random / earliest free slot / oracle
```

**Main settings** (GPU):

```bash
python scripts/run.py --method llm_only            # also: req_prompt, extract_only, proposed, oracle_constraints
python scripts/run.py --method proposed --oracle_retrieval
python scripts/run.py --method candidates           # checker supplies verified candidates, LLM chooses
python scripts/summarize.py results                 # markdown table -> results/summary.md
```

On Blanca, run all main settings as one job:

```bash
sbatch --export=ALL,OUT=results/v2 scripts/blanca_job.sh
sbatch --export=ALL,OUT=results/v3,METHODS=candidates scripts/blanca_job.sh
sbatch --export=ALL,OUT=results/v3_oracleR,METHODS=proposed,EXTRA_ARGS=--oracle_retrieval scripts/blanca_job.sh
```

**Analyses** (CPU, from the logs):

```bash
python scripts/analyze.py --results results/v2 --out results/v2/analysis.json   # CIs, Know-Act, violations, attribution
python scripts/solver_select.py --log results/v2/proposed_Qwen3-14B_k10_B2.log.jsonl --out results/v3
python eval/know_metrics.py --data data/v0/test.jsonl --log results/v2/proposed_Qwen3-14B_k10_B2.log.jsonl
```

**Pipeline check without a GPU** (mock LLM; its numbers are meaningless):

```bash
python scripts/run.py --method proposed --backend mock --k 0 --limit 50 --out /tmp/mock
```

## Methods in `scripts/run.py`

| method | description |
|---|---|
| `llm_only` | request + retrieved memories → decision and tool call |
| `req_prompt` | list the requirements in prose first, then decide (one call) |
| `extract_only` | LLM extracts JSON constraints, which are shown to the actor without any checking |
| `proposed` | extract → compile (Pydantic) → feasibility check → propose → verify → repair (≤ B rounds); unverified → abstain |
| `oracle_constraints` | `proposed` with gold constraints |
| `candidates` | `proposed`, but the checker lists all verified options and the LLM picks one |

Flags: `--k` (retrieval top-k, 0 = all memories), `--oracle_retrieval`, `--repair_budget`, `--backend vllm|hf|mock`, `--model`, `--limit`.

## Note on run history

`results/v2` is the reported run. An earlier run (not tracked) had a JSON-parsing bug that dropped all extracted constraints and misreported out-of-week dates as format errors; both are fixed, and all settings were rerun with the same configuration. Details are in the paper's appendix.
