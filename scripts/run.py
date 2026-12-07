"""Run one experimental setting on a data split and write predictions + logs.

Methods (report §4.3):
  llm_only        generate the action directly from request + retrieved memories
  req_prompt      list requirements in natural language first, then act (single call)
  extract_only    LLM extracts structured constraints -> given to the actor, NO verification
  proposed        extraction -> compile -> feasibility check -> act -> verify -> bounded repair
  oracle_constraints   same as proposed, but with gold constraints instead of extracted ones

Examples:
  python scripts/run.py --method llm_only --limit 100
  python scripts/run.py --method proposed --limit 100 --repair_budget 2
  python scripts/run.py --method proposed --backend mock --k 0 --limit 50     # CPU smoke test
"""
from __future__ import annotations
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import prompts
from pipeline.llm import make_backend
from pipeline.retrieval import Retriever, oracle_retrieve, recall_at_k
from pipeline.checker import (extract_json, compile_constraints, verify, feasibility, explain,
                              candidate_calls)
from eval.evaluate import evaluate


def parse_decision(text):
    obj = extract_json(text, want=dict)
    if not isinstance(obj, dict) or obj.get("behavior") not in ("act", "clarify", "abstain"):
        return {"behavior": "abstain", "parse_failed": True}
    if obj["behavior"] == "act" and not isinstance(obj.get("action"), dict):
        return {"behavior": "abstain", "parse_failed": True}
    return {k: obj[k] for k in ("behavior", "action") if k in obj}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["llm_only", "req_prompt", "extract_only", "proposed", "oracle_constraints", "candidates"])
    ap.add_argument("--data", default="data/v0/test.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="first N cases (0 = all)")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "mock"])
    ap.add_argument("--model", default="Qwen/Qwen3-14B")
    ap.add_argument("--dtype", default="auto", help="use 'half' on V100 / T4 (no bf16)")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--k", type=int, default=10, help="retrieval top-k; 0 = give all memories")
    ap.add_argument("--oracle_retrieval", action="store_true")
    ap.add_argument("--repair_budget", type=int, default=2)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cases = [json.loads(l) for l in open(args.data)]
    if args.limit:
        cases = cases[: args.limit]
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.method}_{args.model.split('/')[-1]}_k{args.k}{'_oracleR' if args.oracle_retrieval else ''}"
    if args.method in ("proposed", "oracle_constraints", "candidates"):
        tag += f"_B{args.repair_budget}"
    t0 = time.time()

    kw = {} if args.backend == "mock" else {"dtype": args.dtype, "max_model_len": args.max_model_len}
    llm = make_backend(args.backend, args.model, **kw)

    # ---------- retrieval (shared by all methods)
    retr = None if args.oracle_retrieval else Retriever(k=args.k)
    mems = {c["case_id"]: (oracle_retrieve(c) if args.oracle_retrieval else retr.retrieve(c))
            for c in cases}
    logs = {c["case_id"]: {"case_id": c["case_id"], "recall_at_k": recall_at_k(c, mems[c["case_id"]]),
                           "retrieved": [m["id"] for m in mems[c["case_id"]]], "llm_calls": 0}
            for c in cases}
    preds = {}

    def gen(convs, cs, stage):
        for c in cs:
            logs[c["case_id"]]["llm_calls"] += 1
        return llm.generate(convs, [{"case": c, "stage": stage} for c in cs])

    # ---------- single-call baselines
    if args.method in ("llm_only", "req_prompt"):
        build = prompts.llm_only if args.method == "llm_only" else prompts.req_prompt
        outs = gen([build(c, mems[c["case_id"]]) for c in cases], cases, "act")
        for c, o in zip(cases, outs):
            preds[c["case_id"]] = parse_decision(o)
            logs[c["case_id"]]["raw"] = [o]

    # ---------- structured methods
    else:
        cons = {}
        if args.method == "oracle_constraints":
            for c in cases:
                cons[c["case_id"]] = c["gold_constraints"]
        else:
            outs = gen([prompts.extract(c, mems[c["case_id"]]) for c in cases], cases, "extract")
            for c, o in zip(cases, outs):
                raw = extract_json(o, want=list)
                compiled, errs = compile_constraints(raw if raw is not None else "unparsed")
                cons[c["case_id"]] = compiled
                logs[c["case_id"]].update(extract_raw=o, extracted=compiled, compile_errors=errs)

        verify_on = args.method != "extract_only"
        todo = []
        for c in cases:
            if verify_on:
                try:
                    f = feasibility(c, cons[c["case_id"]])
                except Exception as e:                       # never let one case kill the run
                    logs[c["case_id"]]["error"] = f"feasibility: {type(e).__name__}: {e}"
                    preds[c["case_id"]] = {"behavior": "abstain", "error": True}; continue
                logs[c["case_id"]]["feasibility"] = f
                if f == "conflict":
                    preds[c["case_id"]] = {"behavior": "clarify"}; continue
                if f == "no_slot":
                    preds[c["case_id"]] = {"behavior": "abstain"}; continue
            todo.append(c)

        if args.method == "candidates":
            convs = {}
            for c in todo:
                cands = [x for x in candidate_calls(c) if verify(c, x, cons[c["case_id"]])[0]]
                logs[c["case_id"]]["n_candidates_shown"] = len(cands)
                convs[c["case_id"]] = prompts.act_with_candidates(c, mems[c["case_id"]], cons[c["case_id"]], cands)
        else:
            convs = {c["case_id"]: prompts.act_with_constraints(c, mems[c["case_id"]], cons[c["case_id"]])
                     for c in todo}
        for c in todo:
            logs[c["case_id"]]["raw"] = []
        rnd = 0
        while todo:
            outs = gen([convs[c["case_id"]] for c in todo], todo, "act" if rnd == 0 else "repair")
            nxt = []
            for c, o in zip(todo, outs):
                cid = c["case_id"]
                logs[cid]["raw"].append(o)
                d = parse_decision(o)
                if not verify_on:
                    preds[cid] = d; continue
                if d["behavior"] != "act":
                    # feasibility check says a valid action exists -> ask the model to act
                    viol_txt = ["the requirements are satisfiable and a free slot exists; you must book it"]
                    ok = False
                else:
                    try:
                        ok, viol, _ = verify(c, d["action"], cons[cid])
                        viol_txt = explain(viol, cons[cid], c)
                    except Exception as e:                   # never let one case kill the run
                        logs[cid]["error"] = f"verify: {type(e).__name__}: {e}"
                        preds[cid] = {"behavior": "abstain", "error": True}; continue
                logs[cid].setdefault("checks", []).append({"round": rnd, "ok": ok, "violations": viol_txt})
                if ok:
                    preds[cid] = d
                elif rnd < args.repair_budget:
                    convs[cid] = prompts.repair(convs[cid], o, viol_txt); nxt.append(c)
                else:
                    preds[cid] = {"behavior": "abstain", "unverified": True}   # never execute unverified
            todo, rnd = nxt, rnd + 1

    # ---------- write
    with open(os.path.join(args.out, f"{tag}.preds.jsonl"), "w") as f:
        for c in cases:
            f.write(json.dumps({"case_id": c["case_id"], **preds[c["case_id"]]}) + "\n")
    with open(os.path.join(args.out, f"{tag}.log.jsonl"), "w") as f:
        for c in cases:
            f.write(json.dumps(logs[c["case_id"]], ensure_ascii=False) + "\n")
    m = evaluate(cases, preds)
    m["mean_recall_at_k"] = sum(l["recall_at_k"] for l in logs.values()) / len(logs)
    m["mean_llm_calls"] = sum(l["llm_calls"] for l in logs.values()) / len(logs)
    m["wall_time_sec"] = round(time.time() - t0, 1)
    m["args"] = vars(args)
    with open(os.path.join(args.out, f"{tag}.metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
