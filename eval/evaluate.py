"""Schema-based checker + metric computation + two non-LLM sanity baselines.

Prediction format (one JSON per line, keyed by case_id):
    {"case_id": "...", "behavior": "act" | "clarify" | "abstain",
     "action": {create_event tool call, as in gold_best_actions}  # if behavior == act
    }

Usage:
    python evaluate.py --data data/test.jsonl --pred preds.jsonl
    python evaluate.py --data data/test.jsonl --baselines      # random / naive sanity check
"""
from __future__ import annotations
import argparse, json, random, collections

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DATES = ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]


def parse(call):
    h, m = map(int, str(call["start_time"]).split(":")[:2])
    d = DATES.index(call["date"]) if call["date"] in DATES else -1    # -1 = outside the week
    return {"day": d, "start": h * 60 + m,
            "duration": int(call["duration_min"]), "location": call["location"],
            "event_type": call["event_type"]}


def check_one(g, a, cal):
    """Evaluate one gold constraint (schema dict) on parsed action a."""
    cond = g.get("condition")
    if cond and cond["operator"] == "!=" and a[cond["field"]] == cond["value"]:
        return True                                   # exception active -> constraint inactive
    t, v = g["type"], g["value"]
    s, e = a["start"], a["start"] + a["duration"]
    same_day = [ev for ev in cal if ev["day"] == a["day"]]
    if t == "earliest_start":   return s >= v
    if t == "latest_end":       return e <= v
    if t == "no_day":           return DAYS[a["day"]] not in v
    if t == "buffer":           return all(e + v <= ev["start"] or ev["end"] + v <= s for ev in same_day)
    if t == "max_per_day":      return len(same_day) + 1 <= v
    if t == "location_in":      return a["location"] in v
    # preference types that an extractor marked as HARD: enforce them literally
    if t == "prefer_afternoon": return s >= v
    if t == "prefer_day":       return DAYS[a["day"]] == v
    if t == "prefer_location":  return a["location"] == v
    raise ValueError(t)


def soft_score(g, a, cal=()):
    t, v = g["type"], g["value"]
    if t == "prefer_afternoon":
        return 1.0 if a["start"] >= v else max(0.0, 1 - (v - a["start"]) / 240)
    if t == "prefer_day":      return float(DAYS[a["day"]] == v)
    if t == "prefer_location": return float(a["location"] == v)
    # a rule type that an extractor marked as SOFT: 1 if satisfied, else 0
    return float(check_one(g, a, list(cal)))


def score_action(case, call):
    """Return dict(valid, hard_ok, violated, utility)."""
    try:
        a = parse(call)
    except Exception:
        return {"valid": False, "hard_ok": False, "violated": ["parse_error"], "utility": 0.0}
    req = case["request_struct"]
    cal = case["calendar_state"]
    violated = []
    # task-level requirements (from the request + calendar state)
    if a["day"] < 0 or DAYS[a["day"]] not in req["days"]:
        return {"valid": True, "hard_ok": False, "violated": ["request_day"], "utility": 0.0}
    if a["duration"] != req["duration"]:            violated.append("request_duration")
    if a["start"] % 15 or a["start"] < 420 or a["start"] + a["duration"] > 1200:
        violated.append("time_window")
    if any(not (a["start"] + a["duration"] <= ev["start"] or ev["end"] <= a["start"])
           for ev in cal if ev["day"] == a["day"]):
        violated.append("calendar_overlap")
    hard = [g for g in case["gold_constraints"] if g["strength"] == "hard"
            and not g.get("overridden_by_request")]
    soft = [g for g in case["gold_constraints"] if g["strength"] == "soft"]
    for g in hard:
        if not check_one(g, a, cal):
            violated.append(g["id"])
    util = None
    if soft:
        util = sum(soft_score(g, a, cal) for g in soft) / len(soft)
    return {"valid": True, "hard_ok": not violated, "violated": violated, "utility": util}


def evaluate(cases, preds):
    m = collections.Counter()
    utils, regrets = [], []
    by_bucket = collections.defaultdict(lambda: collections.Counter())
    by_kind = collections.defaultdict(lambda: collections.Counter())
    by_cond = collections.defaultdict(lambda: collections.Counter())
    for c in cases:
        p = preds.get(c["case_id"], {"behavior": "abstain"})
        exp = c["gold_expected_behavior"]
        ok = False
        if p["behavior"] == "act" and "action" in p:
            r = score_action(c, p["action"])
            m["acted"] += 1
            m["hard_ok"] += r["hard_ok"]
            ok = (exp == "act") and r["hard_ok"]
            if ok and r["utility"] is not None:
                utils.append(r["utility"])
                regrets.append((c["gold_best_utility"] or 0) - r["utility"])
        else:
            m[p["behavior"]] += 1
            ok = p["behavior"] == exp
        m["task_success"] += ok
        b = by_bucket[c["difficulty"]["n_constraints"]]
        b["n"] += 1; b["ok"] += ok
        kb = by_kind[c.get("bucket", "?")]
        kb["n"] += 1; kb["ok"] += ok
        cb = by_cond[c["difficulty"]["conditional"]]
        cb["n"] += 1; cb["ok"] += ok
    n = len(cases)
    out = {
        "n": n,
        "task_success_rate": m["task_success"] / n,
        "hard_constraint_satisfaction_rate": m["hard_ok"] / max(1, m["acted"]),
        "act_rate": m["acted"] / n,
        "clarify_rate": m["clarify"] / n,
        "abstain_rate": m["abstain"] / n,
        "mean_soft_utility": sum(utils) / len(utils) if utils else None,
        "mean_soft_regret": sum(regrets) / len(regrets) if regrets else None,
        "task_success_by_n_constraints": {k: round(v["ok"] / v["n"], 3)
                                          for k, v in sorted(by_bucket.items())},
        "task_success_by_bucket": {k: round(v["ok"] / v["n"], 3) for k, v in sorted(by_kind.items())},
        "task_success_by_conditional": {str(k): round(v["ok"] / v["n"], 3)
                                        for k, v in sorted(by_cond.items())},
    }
    return out


# ------------------------------------------------------------ sanity baselines
def free_slots(case):
    req, cal = case["request_struct"], case["calendar_state"]
    for d in [DAYS.index(x) for x in req["days"]]:
        for s in range(420, 1200 - req["duration"] + 1, 15):
            if all(s + req["duration"] <= ev["start"] or ev["end"] <= s
                   for ev in cal if ev["day"] == d):
                h, mm = divmod(s, 60)
                yield {"tool": "create_event", "date": DATES[d], "start_time": f"{h:02d}:{mm:02d}",
                       "duration_min": req["duration"], "location": "zoom",
                       "event_type": req["event_type"], "attendees": [req["attendee"]]}


def baseline_preds(cases, kind, seed=0):
    rng = random.Random(seed)
    preds = {}
    for c in cases:
        slots = list(free_slots(c))
        if not slots:
            preds[c["case_id"]] = {"behavior": "abstain"}; continue
        a = slots[0] if kind == "naive_earliest" else rng.choice(slots)
        a["location"] = rng.choice(["zoom", "office", "cafe"]) if kind == "random" else "zoom"
        preds[c["case_id"]] = {"behavior": "act", "action": a}
    return preds


def oracle_preds(cases):
    preds = {}
    for c in cases:
        if c["gold_expected_behavior"] == "act":
            preds[c["case_id"]] = {"behavior": "act", "action": c["gold_best_actions"][0]}
        else:
            preds[c["case_id"]] = {"behavior": c["gold_expected_behavior"]}
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pred")
    ap.add_argument("--baselines", action="store_true")
    args = ap.parse_args()
    cases = [json.loads(l) for l in open(args.data)]
    if args.baselines:
        for name, p in [("random_free_slot", baseline_preds(cases, "random")),
                        ("naive_earliest", baseline_preds(cases, "naive_earliest")),
                        ("oracle(gold)", oracle_preds(cases))]:
            print(name, json.dumps(evaluate(cases, p), indent=1))
    if args.pred:
        preds = {json.loads(l)["case_id"]: json.loads(l) for l in open(args.pred)}
        print(json.dumps(evaluate(cases, preds), indent=1))


if __name__ == "__main__":
    main()
