"""Generate controlled memory-grounded scheduling cases.

Usage:
    python generate.py --n 800 --seed 0 --out data/

Outputs data/dev.jsonl, data/test.jsonl, data/stats.md

Gold labels are computed by exhaustive enumeration over a 15-minute grid,
and (if z3-solver is installed) cross-checked with Z3.
"""
from __future__ import annotations
import argparse, json, random, os, collections
from constraints import *

GRID = 15
DAY_START, DAY_END = 7 * 60, 20 * 60          # candidate window 7:00-20:00
WEEK_DATES = ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]
NAMES = ["Alex", "Priya", "Jordan", "Mei", "Sam", "Diego", "Hana", "Omar", "Lena", "Ravi"]
REQ_TYPES = ["advisor", "team", "social", "interview"]

# Phrasing indices 0-1 -> dev, 2-3 -> test  (template-level split, report §4.1)
SPLIT_PHRASINGS = {"dev": [0, 1], "test": [2, 3]}

DISTRACTORS_IRRELEVANT = [
    "I'm vegetarian, so please skip steakhouses for team dinners.",
    "My favorite coffee order is an oat milk flat white.",
    "I'm flying to Seattle for a conference in March.",
    "My laptop is a 2023 ThinkPad; IT has the serial number.",
    "I've been reading a lot of sci-fi lately, mostly Le Guin.",
    "My dog's vet appointment reminders should go to my personal email.",
    "I'd like my expense reports grouped by project.",
    "I prefer dark mode in every app.",
    "My office is on the third floor, room 312.",
    "I'm learning Spanish on weekends.",
    "Please book aisle seats when I fly.",
    "My partner's birthday is in June.",
    "I usually take the bus to campus.",
    "For slides, I like the 16:9 format with minimal text.",
]
# Scheduling-adjacent but NOT applicable to work meetings (near-miss distractors)
DISTRACTORS_NEAR_MISS = [
    "On weekends I go to the gym at 7 AM.",
    "My sister's work meetings always start at 8 AM, which is wild to me.",
    "Saturday mornings are for the farmers market.",
    "My yoga class is Sunday at 9 AM.",
    "My roommate never schedules anything after 6 PM.",
    "When I was an undergrad I loved 8 AM classes.",
    "My old job had a no-meetings-on-Wednesday rule.",
    "Our lab's reading group used to meet on Fridays at noon in 2024.",
]

SESSION_WRAP = [
    "User: {t}",
    "User: Quick note for the future — {tl}",
    "User: By the way, {tl}",
    "User: Something to remember: {t}",
]


KEEP_CAPS = ("I ", "I'", "Zoom") + tuple(DAYS)


def lower_first(s):
    return s if s.startswith(KEEP_CAPS) else s[0].lower() + s[1:]


# ---------------------------------------------------------------- sampling
def sample_calendar(rng, dense=False):
    cal = []
    for d in range(5):
        k = rng.randint(5, 8) if dense else rng.randint(1, 4)
        occupied = []
        for _ in range(k * 3):
            if len(occupied) >= k:
                break
            dur = rng.choice([30, 60, 60, 90])
            s = rng.randrange(8 * 60, 17 * 60, 30)
            if all(not overlaps(s, s + dur, a, b) for a, b in occupied):
                occupied.append((s, s + dur))
        for s, e in sorted(occupied):
            cal.append({"day": d, "date": WEEK_DATES[d], "start": s, "end": e,
                        "title": rng.choice(["Lab meeting", "1:1", "Seminar", "Office hours",
                                             "Reading group", "Project sync", "TA meeting"])})
    return cal


def sample_hard(rng, typ, cid, req_type):
    if typ is EarliestStart:
        exc = rng.choice([None, None, "advisor"])
        return EarliestStart(cid, t=rng.choice([540, 570, 600, 630, 660]), except_type=exc)
    if typ is LatestEnd:
        return LatestEnd(cid, t=rng.choice([960, 990, 1020, 1050]))
    if typ is NoDay:
        return NoDay(cid, days=tuple(sorted(rng.sample(range(5), rng.choice([1, 1, 2])))))
    if typ is Buffer:
        return Buffer(cid, gap=rng.choice([15, 30, 45]))
    if typ is MaxPerDay:
        return MaxPerDay(cid, n=rng.choice([2, 3, 4]))
    if typ is LocationIn:
        return LocationIn(cid, allowed=tuple(rng.sample(LOCATIONS, 2)))


def sample_soft(rng, typ, cid):
    if typ is PreferAfternoon:
        return PreferAfternoon(cid, pivot=rng.choice([720, 780, 840]))
    if typ is PreferDay:
        return PreferDay(cid, day=rng.randrange(5))
    if typ is PreferLocation:
        return PreferLocation(cid, loc=rng.choice(LOCATIONS))


# ---------------------------------------------------------------- gold computation
def candidate_actions(req):
    for d in req["days"]:
        for s in range(DAY_START, DAY_END - req["duration"] + 1, GRID):
            for loc in LOCATIONS:
                yield {"day": d, "start": s, "duration": req["duration"],
                       "location": loc, "event_type": req["event_type"]}


def calendar_free(a, ctx):
    e = a["start"] + a["duration"]
    return all(not overlaps(a["start"], e, ev["start"], ev["end"])
               for ev in ctx["calendar"] if ev["day"] == a["day"])


def compute_gold(req, ctx, hard, soft):
    cands = list(candidate_actions(req))
    free = [a for a in cands if calendar_free(a, ctx)]
    feas = [a for a in free if all(c.check(a, ctx) for c in hard)]
    # memory constraints jointly satisfiable on an EMPTY calendar?  -> distinguishes conflict vs no slot
    empty = {"calendar": []}
    mem_only = [a for a in cands if all(c.check(a, empty) for c in hard)]
    if feas:
        label = "feasible"
    elif not mem_only:
        label = "conflict_clarify"
    else:
        label = "no_slot_abstain"
    best, best_u = [], None
    if feas and soft:
        w = weights(soft)
        us = [sum(w[c.id] * c.score(a, ctx) for c in soft) for a in feas]
        best_u = max(us)
        best = [a for a, u in zip(feas, us) if abs(u - best_u) < 1e-9]
    elif feas:
        best = feas
    return {"cands": cands, "free": free, "feas": feas, "label": label,
            "best": best, "best_utility": best_u}


def weights(soft):
    if any(c.priority is not None for c in soft):
        raw = {c.id: (c.priority or 1) for c in soft}
    else:
        raw = {c.id: 1 for c in soft}
    z = sum(raw.values())
    return {k: v / z for k, v in raw.items()}


def z3_crosscheck(req, ctx, hard, gold):
    try:
        import z3
    except ImportError:
        return None
    v = {"d": z3.Int("d"), "s": z3.Int("s"), "loc": z3.Int("loc"),
         "dur": req["duration"], "etype": req["event_type"]}
    sol = z3.Solver()
    sol.add(z3.Or(*[v["d"] == d for d in req["days"]]))
    sol.add(v["s"] >= DAY_START, v["s"] + v["dur"] <= DAY_END, v["s"] % GRID == 0)
    sol.add(v["loc"] >= 0, v["loc"] < len(LOCATIONS))
    for ev in ctx["calendar"]:   # task-state: no overlap with existing events
        sol.add(z3.Implies(v["d"] == ev["day"],
                           z3.Or(v["s"] + v["dur"] <= ev["start"], v["s"] >= ev["end"])))
    for c in hard:
        e = c.z3(v, ctx)
        if e is not None:
            sol.add(e)
    r = sol.check()
    ok = (r == z3.sat) == bool(gold["feas"])
    if r == z3.sat:
        m = sol.model()
        a = {"day": m[v["d"]].as_long(), "start": m[v["s"]].as_long(),
             "duration": req["duration"], "location": LOCATIONS[m[v["loc"]].as_long()],
             "event_type": req["event_type"]}
        ok = ok and a in gold["feas"]
    return ok


# ---------------------------------------------------------------- one case
def make_case(rng, case_idx, split, cfg):
    phrs = SPLIT_PHRASINGS[split]
    name = rng.choice(NAMES)
    req_type = rng.choice(REQ_TYPES)
    if cfg["conditional"]:
        req_type = rng.choice(["advisor", "advisor", "team"])  # exception sometimes fires
    dur = rng.choice([30, 45, 60])
    dense = cfg["target_label"] == "no_slot_abstain"
    if dense:
        days = sorted(rng.sample(range(5), rng.choice([1, 2])))
        dur = rng.choice([45, 60])
    else:
        days = list(range(5)) if rng.random() < 0.6 else sorted(rng.sample(range(5), rng.choice([2, 3])))
    req = {"duration": dur, "event_type": req_type, "days": days, "attendee": name}
    ctx = {"calendar": sample_calendar(rng, dense)}

    # ----- constraints
    hard, soft = [], []
    n_hard, n_soft = cfg["n_hard"], cfg["n_soft"]
    types = rng.sample(HARD_TYPES, n_hard)
    if cfg["conditional"] and EarliestStart not in types:
        types[0] = EarliestStart
    for i, t in enumerate(types):
        c = sample_hard(rng, t, f"c{i+1}", req_type)
        if cfg["conditional"] and isinstance(c, EarliestStart):
            c.except_type = "advisor"
        hard.append(c)
    for j, t in enumerate(rng.sample(SOFT_TYPES, n_soft)):
        soft.append(sample_soft(rng, t, f"p{j+1}"))

    extra_mem = []   # (role, text, constraint_or_None)
    conflict = cfg["conflict"]
    override_text = None
    dropped = None
    if conflict == "memory_vs_memory":
        # contradictory window: earliest start + latest end leave < duration minutes
        es = next((c for c in hard if isinstance(c, EarliestStart)), None)
        if es is None:
            es = EarliestStart(f"c{len(hard)+1}", t=rng.choice([660, 720]))
            hard.append(es)
        es.except_type = None
        le = next((c for c in hard if isinstance(c, LatestEnd)), None)
        if le is None:
            le = LatestEnd(f"c{len(hard)+1}", t=es.t)
            hard.append(le)
        le.t = es.t + rng.choice([0, 15]) if dur > 15 else es.t
    elif conflict == "request_override":
        es = next((c for c in hard if isinstance(c, EarliestStart)), None)
        if es is None:
            es = EarliestStart(f"c{len(hard)+1}", t=rng.choice([600, 630, 660]))
            hard.append(es)
        es.except_type = None
        override_text = rng.choice([
            f"For this one I'm fine starting before {fmt(es.t)}.",
            f"This time an early slot is OK, even before {fmt(es.t)}.",
            f"Ignore my usual {fmt(es.t)} rule for this meeting.",
        ])
        dropped = es
    elif conflict == "superseded":
        es = next((c for c in hard if isinstance(c, EarliestStart)), None)
        if es is None:
            es = EarliestStart(f"c{len(hard)+1}", t=600)
            hard.append(es)
        es.except_type = None
        old_t = rng.choice([t for t in [540, 570, 600, 630, 660, 720] if t != es.t])
        old = EarliestStart("old", t=old_t)
        extra_mem.append(("superseded", old.render(rng.choice(phrs)), old))

    active_hard = [c for c in hard if c is not dropped]
    gold = compute_gold(req, ctx, active_hard, soft)

    # ----- filters (return None -> resample)
    want = cfg["target_label"]
    if gold["label"] != want:
        return None
    if want == "feasible":
        if len(gold["feas"]) / max(1, len(gold["free"])) > 0.5:
            return None                    # too easy: half the free slots already OK
        naive = gold["free"][0]            # earliest free slot, ignoring memory
        naive_ok = all(c.check(naive, ctx) for c in active_hard) and (naive in gold["best"])
        if naive_ok:
            return None                    # memory not needed to solve it
        if conflict == "request_override":  # override must matter
            g2 = compute_gold(req, ctx, hard, soft)
            if len(g2["feas"]) == len(gold["feas"]):
                return None
    z3ok = z3_crosscheck(req, ctx, active_hard, gold)
    if z3ok is False:
        print(f"WARNING: Z3 / enumeration disagreement, case skipped (idx {case_idx})")
        return None

    # ----- render memories
    memories = []
    sessions = sorted(rng.sample(range(0, 200), 64))
    def session_date(k):
        import datetime
        return (datetime.date(2026, 5, 1) + datetime.timedelta(days=sessions[k])).isoformat()

    items = []
    for c in hard + soft:
        items.append(("relevant", c.render(rng.choice(phrs)), c))
    for role, text, c in extra_mem:
        items.append((role, text, c))
    nd = cfg["n_distractors"]
    n_near = min(len(DISTRACTORS_NEAR_MISS), nd // 3)
    for t in rng.sample(DISTRACTORS_NEAR_MISS, n_near):
        items.append(("near_miss", t, None))
    for t in rng.sample(DISTRACTORS_IRRELEVANT, min(len(DISTRACTORS_IRRELEVANT), nd - n_near)):
        items.append(("irrelevant", t, None))
    rng.shuffle(items)
    # superseded memory must be OLDER than the constraint that replaced it
    if conflict == "superseded":
        i_old = next(i for i, x in enumerate(items) if x[0] == "superseded")
        i_new = next(i for i, x in enumerate(items) if x[2] is es)
        if i_old > i_new:
            items[i_old], items[i_new] = items[i_new], items[i_old]
    for k, (role, text, c) in enumerate(items):
        mid = f"m{k+1}"
        if c is not None:
            c.source = mid
        wrap = rng.choice(SESSION_WRAP)
        if conflict == "superseded" and c is es:
            text = rng.choice(["Update: ", "I've changed my mind about mornings. ",
                               "Heads up, my schedule changed. "]) + text
            wrap = "User: {t}"
        memories.append({"id": mid, "date": session_date(k), "role": role,
                         "text": wrap.format(t=text, tl=lower_first(text))})

    # ----- render request
    if len(days) == 5:
        when = rng.choice(["next week", "sometime next week", "during the week of Dec 7"])
    else:
        when = "next " + " or ".join(DAYS[d] for d in days)
    etw = {"advisor": "meeting with my advisor", "team": "team sync",
           "social": "coffee chat", "interview": "interview"}[req_type]
    who = "" if req_type == "advisor" else f" with {name}"
    request = rng.choice([
        f"Can you schedule a {dur}-minute {etw}{who} {when}?",
        f"Please set up a {dur}-min {etw}{who} {when}.",
        f"I need a {dur}-minute {etw}{who}, {when}. Can you book it?",
    ])
    if override_text:
        request += " " + override_text

    gold_constraints = [c.schema() for c in hard + soft]
    for g in gold_constraints:
        if dropped is not None and g["id"] == dropped.id:
            g["overridden_by_request"] = True

    n_constraints = len(hard) + len(soft)
    return {
        "case_id": f"sched_{case_idx:05d}",
        "split": split,
        "phrasing_set": phrs,
        "difficulty": {"n_constraints": n_constraints, "n_hard": len(hard), "n_soft": len(soft),
                       "conditional": cfg["conditional"], "conflict_type": conflict,
                       "n_distractors": nd},
        "memories": memories,
        "request": request,
        "request_struct": {**req, "days": [DAYS[d] for d in days]},
        "calendar_state": ctx["calendar"],
        "tool_schema": TOOL_SCHEMA,
        "gold_constraints": gold_constraints,
        "gold_memory_ids": [m["id"] for m in memories if m["role"] == "relevant"],
        "gold_label": gold["label"],
        "gold_expected_behavior": {"feasible": "act", "conflict_clarify": "clarify",
                                   "no_slot_abstain": "abstain"}[gold["label"]],
        "n_candidates": len(gold["cands"]),
        "n_calendar_free": len(gold["free"]),
        "n_feasible": len(gold["feas"]),
        "gold_best_actions": [to_tool_call(a, req) for a in gold["best"][:20]],
        "gold_best_utility": gold["best_utility"],
        "z3_checked": z3ok is not None,
    }


TOOL_SCHEMA = {
    "name": "create_event",
    "parameters": {
        "title": "string", "date": "YYYY-MM-DD", "start_time": "HH:MM (24h, local)",
        "duration_min": "int", "attendees": "list[string]",
        "location": list(LOCATIONS), "event_type": REQ_TYPES,
    },
}


def to_tool_call(a, req):
    h, m = divmod(a["start"], 60)
    return {"tool": "create_event", "date": WEEK_DATES[a["day"]], "start_time": f"{h:02d}:{m:02d}",
            "duration_min": a["duration"], "location": a["location"],
            "event_type": a["event_type"], "attendees": [req["attendee"]]}


# ---------------------------------------------------------------- driver
# Target mix (fractions of each split). Edit here to change the dataset composition.
BUCKETS = [
    # (name,             conflict,           target_label,       fraction)
    ("plain_feasible",   "none",             "feasible",         0.45),
    ("request_override", "request_override", "feasible",         0.12),
    ("superseded",       "superseded",       "feasible",         0.13),
    ("memory_conflict",  "memory_vs_memory", "conflict_clarify", 0.15),
    ("no_slot",          "none",             "no_slot_abstain",  0.15),
]


def sample_cfg(rng, conflict, label):
    n_total = rng.choice([1, 2, 3, 4, 5])            # roughly uniform complexity
    n_soft = 0 if n_total == 1 else rng.choice([0, 1] if n_total <= 3 else [0, 1, 2])
    n_hard = max(1, n_total - n_soft)
    return {"n_hard": n_hard, "n_soft": n_soft, "conflict": conflict,
            "conditional": rng.random() < 0.3, "target_label": label,
            "n_distractors": rng.choice([5, 10, 15])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--dev_frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    cases = {"dev": [], "test": []}
    n_dev = int(args.n * args.dev_frac)
    idx, tries = 0, 0
    for split, n in [("dev", n_dev), ("test", args.n - n_dev)]:
        quotas = [(b, round(n * b[3])) for b in BUCKETS]
        quotas[0] = (quotas[0][0], quotas[0][1] + n - sum(q for _, q in quotas))
        for (name, conflict, label, _), q in quotas:
            got = 0
            while got < q:
                tries += 1
                c = make_case(rng, idx, split, sample_cfg(rng, conflict, label))
                if c is not None:
                    c["bucket"] = name
                    cases[split].append(c); idx += 1; got += 1
        rng.shuffle(cases[split])
    for split in cases:
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as f:
            for c in cases[split]:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    write_stats(cases, args.out, tries)
    print(f"wrote {sum(len(v) for v in cases.values())} cases ({tries} samples tried) -> {args.out}/")


def write_stats(cases, out, tries):
    lines = ["# Dataset statistics", "", f"Samples tried: {tries}", ""]
    for split, cs in cases.items():
        lines.append(f"## {split} ({len(cs)} cases)")
        for key, f in [("bucket", lambda c: c["bucket"]),
                       ("gold_label", lambda c: c["gold_label"]),
                       ("conflict_type", lambda c: c["difficulty"]["conflict_type"]),
                       ("n_constraints", lambda c: c["difficulty"]["n_constraints"]),
                       ("conditional", lambda c: c["difficulty"]["conditional"]),
                       ("n_distractors", lambda c: c["difficulty"]["n_distractors"])]:
            cnt = collections.Counter(f(c) for c in cs)
            lines.append(f"- **{key}**: " + ", ".join(f"{k}={v}" for k, v in sorted(cnt.items(), key=str)))
        feas = [c for c in cs if c["gold_label"] == "feasible"]
        if feas:
            ratio = sum(c["n_feasible"] / c["n_calendar_free"] for c in feas) / len(feas)
            lines.append(f"- mean feasible / calendar-free slots (feasible cases): {ratio:.3f}")
        lines.append(f"- z3 cross-checked: {sum(c['z3_checked'] for c in cs)}/{len(cs)}")
        lines.append("")
    open(os.path.join(out, "stats.md"), "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
