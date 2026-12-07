"""Paper analyses for one results directory (default results/v2).

python scripts/analyze.py --results results/v2 --data data/v0/test.jsonl --out results/v2/analysis.json
"""
from __future__ import annotations
import argparse, collections, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.evaluate import evaluate, score_action
from eval.know_metrics import key

METHODS = ["llm_only_Qwen3-14B_k10", "req_prompt_Qwen3-14B_k10", "extract_only_Qwen3-14B_k10",
           "proposed_Qwen3-14B_k10_B2", "oracle_constraints_Qwen3-14B_k10_B2"]
SHORT = dict(zip(METHODS, ["llm_only", "req_prompt", "extract_only", "proposed", "oracle"]))


def load(path):
    return {json.loads(l)["case_id"]: json.loads(l) for l in open(path)}


def success(case, p):
    exp = case["gold_expected_behavior"]
    if p.get("behavior") == "act" and "action" in p:
        return exp == "act" and score_action(case, p["action"])["hard_ok"]
    return p.get("behavior") == exp


def bootstrap(cases, sa, sb=None, n=2000, seed=0):
    rng = random.Random(seed)
    ids = list(cases)
    out = []
    for _ in range(n):
        smp = [rng.choice(ids) for _ in ids]
        a = sum(sa[i] for i in smp) / len(smp)
        out.append(a - (sum(sb[i] for i in smp) / len(smp) if sb else 0))
    out.sort()
    return round(out[int(0.025 * n)], 3), round(out[int(0.975 * n)], 3)


def gold_hard(case):
    return collections.Counter(key(c) for c in case["gold_constraints"]
                               if c["strength"] == "hard" and not c.get("overridden_by_request"))


def pred_hard(cons):
    return collections.Counter(key(c) for c in cons
                               if c["strength"] == "hard" and not c.get("overridden_by_request"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/v2")
    ap.add_argument("--data", default="data/v0/test.jsonl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cases = load(a.data)
    R = {}
    preds = {m: load(f"{a.results}/{m}.preds.jsonl") for m in METHODS}
    logs = {m: load(f"{a.results}/{m}.log.jsonl") for m in METHODS}
    succ = {m: {cid: success(c, preds[m][cid]) for cid, c in cases.items()} for m in METHODS}

    # 1. main metrics + 95% bootstrap CIs
    main_t = {}
    for m in METHODS:
        ev = evaluate(list(cases.values()), preds[m])
        ev["ci95"] = bootstrap(cases, succ[m])
        ev["mean_llm_calls"] = sum(l["llm_calls"] for l in logs[m].values()) / len(cases)
        ev["recall_at_k"] = sum(l["recall_at_k"] for l in logs[m].values()) / len(cases)
        main_t[SHORT[m]] = ev
    R["main"] = main_t
    P, L = "proposed_Qwen3-14B_k10_B2", "llm_only_Qwen3-14B_k10"
    R["paired_diff_ci95"] = {
        "proposed-llm_only": bootstrap(cases, succ[P], succ[L]),
        "proposed-extract_only": bootstrap(cases, succ[P], succ["extract_only_Qwen3-14B_k10"]),
        "oracle-proposed": bootstrap(cases, succ["oracle_constraints_Qwen3-14B_k10_B2"], succ[P])}

    # 2. behavior matrix
    R["behavior"] = {SHORT[m]: {f"{e}->{b}": n for (e, b), n in sorted(collections.Counter(
        (c["gold_expected_behavior"], preds[m][cid].get("behavior")) for cid, c in cases.items()).items())}
        for m in METHODS}

    # 3. violation rates per executed action, by rule type
    vio = {}
    for m in METHODS:
        cnt, acted = collections.Counter(), 0
        for cid, c in cases.items():
            p = preds[m][cid]
            if p.get("behavior") == "act" and "action" in p:
                acted += 1
                types = {g["id"]: g["type"] for g in c["gold_constraints"]}
                for v in set(score_action(c, p["action"])["violated"]):
                    cnt[types.get(v, v)] += 1
        vio[SHORT[m]] = {"acted": acted, "invalid": sum(1 for cid, c in cases.items()
                         if preds[m][cid].get("behavior") == "act" and "action" in preds[m][cid]
                         and not score_action(c, preds[m][cid]["action"])["hard_ok"]),
                         "rate": {k: round(v / max(1, acted), 3) for k, v in cnt.most_common()},
                         "count": dict(cnt.most_common())}
    R["violations"] = vio

    # 4. Know / Act / Utilization + extraction errors (structured settings)
    know = {}
    for m in ["extract_only_Qwen3-14B_k10", P]:
        tp = fp = fn = 0
        per = collections.defaultdict(lambda: [0, 0, 0])
        err = collections.Counter()
        know_ok = {}
        for cid, c in cases.items():
            ext = logs[m][cid].get("extracted", [])
            g = collections.Counter(key(x) for x in c["gold_constraints"] if not x.get("overridden_by_request"))
            p = collections.Counter(key(x) for x in ext if not x.get("overridden_by_request"))
            inter = g & p
            tp += sum(inter.values()); fp += sum((p - inter).values()); fn += sum((g - inter).values())
            for k, v in inter.items(): per[k[0]][0] += v
            for k, v in (p - inter).items(): per[k[0]][1] += v
            for k, v in (g - inter).items(): per[k[0]][2] += v
            know_ok[cid] = (g == p)
            # error categories for gold constraints not matched
            for gc in c["gold_constraints"]:
                kg = key(gc)
                same = [x for x in ext if x["type"] == gc["type"]]
                if gc.get("overridden_by_request"):
                    if any(not x.get("overridden_by_request") and x["type"] == gc["type"] for x in ext):
                        err["override_missed"] += 1
                    continue
                if any(key(x) == kg and not x.get("overridden_by_request") for x in same):
                    continue
                if not same:
                    err["missing"] += 1
                elif any(x["strength"] != gc["strength"] for x in same):
                    err["strength"] += 1
                elif any(x.get("overridden_by_request") for x in same):
                    err["false_override"] += 1
                elif all((x.get("condition") or {}).get("value") == (gc.get("condition") or {}).get("value") for x in same):
                    err["value"] += 1
                else:
                    err["condition"] += 1
            for x in ext:
                if x["type"] not in {gc["type"] for gc in c["gold_constraints"]}:
                    err["spurious_type"] += 1
        Pr = tp / max(1, tp + fp); Rc = tp / max(1, tp + fn)
        n_know = sum(know_ok.values())
        act_given_know = sum(succ[m][cid] for cid in cases if know_ok[cid]) / max(1, n_know)
        know[SHORT[m]] = {"precision": round(Pr, 3), "recall": round(Rc, 3),
                          "f1": round(2 * Pr * Rc / max(1e-9, Pr + Rc), 3),
                          "know_acc": round(n_know / len(cases), 3),
                          "act_acc": round(sum(succ[m].values()) / len(cases), 3),
                          "utilization": round(act_given_know, 3),
                          "act_given_not_know": round(sum(succ[m][cid] for cid in cases if not know_ok[cid])
                                                      / max(1, len(cases) - n_know), 3),
                          "per_type_f1": {t: round(2 * x / max(1, 2 * x + y + z), 3) for t, (x, y, z) in sorted(per.items())},
                          "errors": dict(err.most_common())}
    R["know_act"] = know

    # 5. repair statistics
    rep = {}
    for m in [P, "oracle_constraints_Qwen3-14B_k10_B2"]:
        first, after, nfail, unv, errs = 0, 0, 0, 0, 0
        rounds = collections.Counter()
        for cid, l in logs[m].items():
            ch = l.get("checks", [])
            if l.get("error"): errs += 1
            if preds[m][cid].get("unverified"): unv += 1
            if not ch: continue
            rounds[len(ch)] += 1
            if ch[0]["ok"]: first += 1
            else:
                nfail += 1
                if any(x["ok"] for x in ch[1:]): after += 1
        n = sum(rounds.values())
        rep[SHORT[m]] = {"reached_proposal": n, "first_try_pass": first, "first_try_rate": round(first / max(1, n), 3),
                         "initial_fail": nfail, "repaired": after, "repair_rate": round(after / max(1, nfail), 3),
                         "unverified_abstain": unv, "rounds": dict(sorted(rounds.items())), "case_errors": errs}
    R["repair"] = rep

    # 6. stage attribution of proposed failures (RQ2)
    att = collections.Counter()
    for cid, c in cases.items():
        if succ[P][cid]:
            continue
        l = logs[P][cid]
        if l["recall_at_k"] < 1.0:
            att["retrieval"] += 1
        elif pred_hard(l.get("extracted", [])) != gold_hard(c):
            att["extraction"] += 1
        elif c["gold_expected_behavior"] != "act":
            att["conflict_or_feasibility"] += 1
        else:
            att["proposal_repair"] += 1
    att_o = collections.Counter()
    for cid, c in cases.items():
        if not succ["oracle_constraints_Qwen3-14B_k10_B2"][cid]:
            att_o["proposal_repair" if c["gold_expected_behavior"] == "act" else "other"] += 1
    R["attribution"] = {"proposed": dict(att), "oracle": dict(att_o),
                        "proposed_failures": sum(1 for v in succ[P].values() if not v)}

    # 7. by bucket / complexity / conditional (task success)
    def by(f):
        out = {}
        for m in METHODS:
            g = collections.defaultdict(list)
            for cid, c in cases.items():
                g[f(c)].append(succ[m][cid])
            out[SHORT[m]] = {str(k): round(sum(v) / len(v), 3) for k, v in sorted(g.items(), key=lambda x: str(x[0]))}
        return out
    R["by_bucket"] = by(lambda c: c["bucket"])
    R["by_n_constraints"] = by(lambda c: c["difficulty"]["n_constraints"])
    R["by_conditional"] = by(lambda c: c["difficulty"]["conditional"])
    R["bucket_sizes"] = dict(collections.Counter(c["bucket"] for c in cases.values()))
    R["nc_sizes"] = dict(sorted(collections.Counter(c["difficulty"]["n_constraints"] for c in cases.values()).items()))
    R["recall_by_bucket"] = {b: round(sum(logs[P][cid]["recall_at_k"] for cid, c in cases.items() if c["bucket"] == b)
                                      / R["bucket_sizes"][b], 3) for b in R["bucket_sizes"]}

    txt = json.dumps(R, indent=1)
    if a.out:
        open(a.out, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
