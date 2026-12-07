"""Ablation without extra LLM calls: replace LLM proposal + repair by symbolic selection.

For each case: feasibility under the given constraints -> clarify / abstain; otherwise enumerate
all candidate calls that pass verification and pick the one with the highest soft-preference
utility under the SAME constraints (ties -> earliest). Constraints are either the extracted ones
from a run's log (no new LLM calls) or the gold ones.

python scripts/solver_select.py --log results/v2/proposed_Qwen3-14B_k10_B2.log.jsonl --out results/v2
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.checker import feasibility, candidate_calls, with_constraints
from eval.evaluate import score_action, evaluate


def select(case, cons):
    f = feasibility(case, cons)
    if f == "conflict":
        return {"behavior": "clarify"}
    if f == "no_slot":
        return {"behavior": "abstain"}
    cc = with_constraints(case, cons)
    best, best_u = None, -1.0
    for call in candidate_calls(case):
        r = score_action(cc, call)
        if not r["hard_ok"]:
            continue
        u = r["utility"] if r["utility"] is not None else 0.0
        if u > best_u + 1e-9:
            best, best_u = call, u
    return {"behavior": "act", "action": best} if best else {"behavior": "abstain"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v0/test.jsonl")
    ap.add_argument("--log", required=True, help="a proposed/extract_only log with 'extracted'")
    ap.add_argument("--out", default="results/v2")
    a = ap.parse_args()
    cases = [json.loads(l) for l in open(a.data)]
    logs = {json.loads(l)["case_id"]: json.loads(l) for l in open(a.log)}
    res = {}
    for name, get in [("solver_select_extracted", lambda c: logs[c["case_id"]].get("extracted", [])),
                      ("solver_select_oracle", lambda c: c["gold_constraints"])]:
        preds = {c["case_id"]: select(c, get(c)) for c in cases}
        with open(os.path.join(a.out, f"{name}.preds.jsonl"), "w") as f:
            for c in cases:
                f.write(json.dumps({"case_id": c["case_id"], **preds[c["case_id"]]}) + "\n")
        m = evaluate(cases, preds)
        # regret vs gold-best utility on successful acted cases
        reg = []
        for c in cases:
            p = preds[c["case_id"]]
            if p["behavior"] == "act" and c["gold_expected_behavior"] == "act" and c["gold_best_utility"] is not None:
                r = score_action(c, p["action"])
                if r["hard_ok"] and r["utility"] is not None:
                    reg.append(c["gold_best_utility"] - r["utility"])
        m["mean_soft_regret_vs_gold_best"] = sum(reg) / len(reg) if reg else None
        m["n_regret"] = len(reg)
        json.dump(m, open(os.path.join(a.out, f"{name}.metrics.json"), "w"), indent=1)
        res[name] = m
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
