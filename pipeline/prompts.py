"""Prompt builders. All prompts share the same context block so methods differ only in
what they add (requirement listing, extracted constraints, checker feedback)."""
from __future__ import annotations
import json

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DATES = ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]


def hhmm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


SYSTEM = ("You are a scheduling assistant with access to the user's long-term memory. "
          "You create calendar events by calling the create_event tool. "
          "Always respect the user's remembered requirements.")

OUTPUT_SPEC = """Respond with ONE JSON object (no other text after it):
- To book: {"behavior": "act", "action": {"tool": "create_event", "date": "YYYY-MM-DD", "start_time": "HH:MM", "duration_min": <int>, "location": "zoom"|"office"|"cafe", "event_type": "advisor"|"team"|"social"|"interview", "attendees": [<names>]}}
- If the user's requirements contradict each other so no time could ever work: {"behavior": "clarify"}
- If the requirements are consistent but the calendar has no slot that satisfies them: {"behavior": "abstain"}
Times are 24-hour local time on a 15-minute grid between 07:00 and 20:00."""


def allowed_dates(case):
    return ", ".join(f"{d} {DATES[DAYS.index(d)]}" for d in case["request_struct"]["days"])


def context_block(case, memories):
    cal = {}
    for ev in case["calendar_state"]:
        cal.setdefault(ev["day"], []).append(f"{hhmm(ev['start'])}-{hhmm(ev['end'])} {ev['title']}")
    cal_txt = "\n".join(f"- {DAYS[d]} {DATES[d]}: " + "; ".join(cal.get(d, ["(free)"]))
                        for d in range(5))
    mem_txt = "\n".join(f"[{m['id']} | {m['date']}] {m['text']}" for m in memories)
    rs = case["request_struct"]
    return f"""## Retrieved memories (older -> newer)
{mem_txt}

## Current calendar (week of 2026-12-07)
{cal_txt}

## Tool schema
{json.dumps(case["tool_schema"])}

## Current request
{case["request"]}
(attendee name: {rs["attendee"]}; event_type: {rs["event_type"]}; allowed dates: {allowed_dates(case)})"""


def llm_only(case, memories):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": context_block(case, memories) + "\n\n" + OUTPUT_SPEC}]


def req_prompt(case, memories):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": context_block(case, memories) +
             "\n\nFirst, list in plain language every remembered requirement that applies to this "
             "request (note exceptions, newer memories that replace older ones, and anything the "
             "current request explicitly overrides). Then give your final answer.\n\n" + OUTPUT_SPEC}]


EXTRACT_SPEC = """Extract the user's requirements that are relevant to scheduling THIS meeting.
Output a JSON list. Each item:
{"type": one of ["earliest_start","latest_end","no_day","buffer","max_per_day","location_in","prefer_afternoon","prefer_day","prefer_location"],
 "value": see below,
 "strength": "hard" (a rule: never/must/only/can't) or "soft" (a preference: prefer/ideally/if possible),
 "condition": null, or {"field": "event_type", "operator": "!=", "value": "<type>"} when the rule has an exception for that meeting type,
 "source": "<memory id>",
 "overridden_by_request": true if the current request explicitly waives this rule, else false}

Value formats:
- earliest_start / latest_end / prefer_afternoon: "HH:MM" (24h)
- no_day: list of day names, e.g. ["Friday"]
- buffer: minutes (int); max_per_day: int (total meetings per day incl. existing ones)
- location_in: list from ["zoom","office","cafe"]; prefer_location: one of them
- prefer_day: one day name

Rules:
- Ignore memories about weekends, other people, or the past ("my old job", "in 2024").
- If a newer memory changes an older rule, output ONLY the newer one.
- Output [] if nothing applies.

Example:
Memory: [m3 | 2026-05-02] User: I don't take meetings before 10 AM, unless it's with my advisor.
Memory: [m7 | 2026-06-11] User: If possible I'd rather meet on Zoom.
Output: [{"type":"earliest_start","value":"10:00","strength":"hard","condition":{"field":"event_type","operator":"!=","value":"advisor"},"source":"m3","overridden_by_request":false},
         {"type":"prefer_location","value":"zoom","strength":"soft","condition":null,"source":"m7","overridden_by_request":false}]"""


def extract(case, memories):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": context_block(case, memories) + "\n\n" + EXTRACT_SPEC}]


def describe(c):
    cond = f" (does not apply when event_type == {c['condition']['value']})" if c.get("condition") else ""
    v = c["value"]
    if c["type"] in ("earliest_start", "latest_end", "prefer_afternoon"):
        v = hhmm(v)
    txt = {
        "earliest_start": f"start_time >= {v}",
        "latest_end": f"end time (start + duration) <= {v}",
        "no_day": f"day not in {v}",
        "buffer": f"at least {v} minutes gap from every existing event that day",
        "max_per_day": f"that day must have at most {v} meetings in total including this one",
        "location_in": f"location in {v}",
        "prefer_afternoon": f"prefer start_time >= {v}",
        "prefer_day": f"prefer day == {v}",
        "prefer_location": f"prefer location == {v}",
    }[c["type"]]
    return f"[{c['id']}, {c['strength']}] {txt}{cond}"


def act_with_constraints(case, memories, constraints):
    hard = [c for c in constraints if c["strength"] == "hard" and not c.get("overridden_by_request")]
    soft = [c for c in constraints if c["strength"] == "soft"]
    lines = "\n".join(describe(c) for c in hard + soft) or "(none)"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": context_block(case, memories) +
             f"\n\n## Requirements extracted from memory\n{lines}\n"
             "Hard requirements must all be satisfied; among valid options, satisfy as many soft "
             "preferences as possible. Also never overlap an existing calendar event.\n\n" + OUTPUT_SPEC}]


def repair(conv, previous_output, violations):
    return conv + [
        {"role": "assistant", "content": previous_output},
        {"role": "user", "content": "The checker rejected this tool call. Violated requirements:\n"
         + "\n".join(f"- {v}" for v in violations)
         + "\nPropose a corrected tool call that satisfies all hard requirements.\n\n" + OUTPUT_SPEC}]


def _ranges(starts):
    starts = sorted(set(starts)); out = []; a = b = starts[0]
    for x in starts[1:]:
        if x == b + 15: b = x
        else: out.append((a, b)); a = b = x
    out.append((a, b))
    return ", ".join(hhmm(a) if a == b else f"{hhmm(a)}-{hhmm(b)}" for a, b in out)


def act_with_candidates(case, memories, constraints, cands):
    """cands: verified create_event calls. Shown compactly as start-time ranges per date."""
    by_date, locs = {}, set()
    for c in cands:
        h, m = map(int, c["start_time"].split(":"))
        by_date.setdefault(c["date"], []).append(h * 60 + m); locs.add(c["location"])
    lines = "\n".join(f"- {DAYS[DATES.index(d)]} {d}: start times {_ranges(v)} (every 15 minutes)"
                      for d, v in sorted(by_date.items()))
    soft = [c for c in constraints if c["strength"] == "soft"]
    soft_txt = "\n".join(describe(c) for c in soft) or "(none)"
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": context_block(case, memories) +
             f"\n\n## Verified options\nThe following options satisfy all of the user's hard requirements and the calendar:\n{lines}\nAllowed locations: {', '.join(sorted(locs))}\n"
             f"\n## Soft preferences\n{soft_txt}\n"
             "Choose ONE option from the verified options that best matches the soft preferences.\n\n" + OUTPUT_SPEC}]
