"""Parse LLM output -> validate with Pydantic -> compile to the typed constraint schema ->
verify tool calls and check joint feasibility.

The verifier re-uses eval/evaluate.py's predicate semantics, but it only ever sees the
*predicted* constraints (never gold), so the method gets no information about the gold labels.
"""
from __future__ import annotations
import json, re
from typing import Any, Literal, Optional
from pydantic import BaseModel, ValidationError, field_validator

from eval.evaluate import check_one, score_action, DAYS

TYPE_FIELD_OP = {
    "earliest_start": ("start", ">="), "latest_end": ("end", "<="),
    "no_day": ("day", "not_in"), "buffer": ("gap_to_existing_events", ">="),
    "max_per_day": ("meetings_per_day", "<="), "location_in": ("location", "in"),
    "prefer_afternoon": ("start", ">="), "prefer_day": ("day", "=="),
    "prefer_location": ("location", "=="),
}
LOCS = ["zoom", "office", "cafe"]


# --------------------------------------------------------------- JSON extraction
def extract_json(text: str, want=None) -> Any:
    """Return the LAST top-level JSON value in `text` (optionally of type `want`, e.g. list).

    Scans left to right with raw_decode so a list of dicts is returned as the list,
    not as one of its inner dicts.
    """
    if text is None:
        return None
    try:
        obj = json.loads(text.strip())
        if want is None or isinstance(obj, want):
            return obj
    except Exception:
        pass
    dec = json.JSONDecoder()
    found, i = [], 0
    while i < len(text):
        if text[i] in "[{":
            try:
                obj, end = dec.raw_decode(text, i)
                found.append(obj)
                i = end
                continue
            except Exception:
                pass
        i += 1
    if want is not None:
        typed = [o for o in found if isinstance(o, want)]
        if typed:
            return typed[-1]
    return found[-1] if found else None


# --------------------------------------------------------------- Pydantic schema
class Condition(BaseModel):
    field: Literal["event_type"]
    operator: Literal["!="]
    value: Literal["advisor", "team", "social", "interview"]


class ExtractedConstraint(BaseModel):
    type: Literal[tuple(TYPE_FIELD_OP)]  # type: ignore
    value: Any
    strength: Literal["hard", "soft"]
    condition: Optional[Condition] = None
    source: Optional[str] = None
    overridden_by_request: bool = False

    @field_validator("condition", mode="before")
    @classmethod
    def _empty_cond(cls, v):
        return None if v in ({}, "", "null") else v


def _to_minutes(v) -> int:
    if isinstance(v, (int, float)):
        return int(v) if v > 24 else int(v * 60)
    s = str(v).strip().upper().replace(".", "")
    m = re.match(r"^(\d{1,2})(?::(\d{2}))?\s*(AM|PM)?$", s)
    if not m:
        raise ValueError(f"bad time {v!r}")
    h, mm, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap == "PM" and h < 12:
        h += 12
    if ap == "AM" and h == 12:
        h = 0
    return h * 60 + mm


WEEKEND = ("Sat", "Sun")


def _norm_day(d) -> Optional[str]:
    """Normalize a weekday name; weekend days return None (outside the scheduling domain)."""
    d = str(d).strip().capitalize().rstrip("s")
    if d[:3] in WEEKEND:
        return None
    for full in DAYS:
        if full.startswith(d[:3]):
            return full
    raise ValueError(f"bad day {d!r}")


def compile_constraints(raw) -> tuple[list[dict], list[str]]:
    """raw: parsed JSON (list). Returns (compiled constraints in eval schema, errors)."""
    out, errs = [], []
    if not isinstance(raw, list):
        return [], ["extraction output is not a JSON list"]
    for i, item in enumerate(raw):
        try:
            c = ExtractedConstraint.model_validate(item)
            t, v = c.type, c.value
            if t in ("earliest_start", "latest_end", "prefer_afternoon"):
                v = _to_minutes(v)
            elif t == "no_day":
                v = [d for d in (_norm_day(x) for x in (v if isinstance(v, list) else [v])) if d]
                if not v:
                    continue                    # weekend-only rule: irrelevant for weekday scheduling
            elif t == "prefer_day":
                v = _norm_day(v[0] if isinstance(v, list) else v)
                if v is None:
                    continue
            elif t in ("buffer", "max_per_day"):
                v = int(re.sub(r"[^\d]", "", str(v)))
            elif t == "location_in":
                v = [str(x).lower() for x in (v if isinstance(v, list) else [v])]
                assert all(x in LOCS for x in v), v
            elif t == "prefer_location":
                v = str(v[0] if isinstance(v, list) else v).lower()
                assert v in LOCS, v
            field, op = TYPE_FIELD_OP[t]
            out.append({"id": f"x{i+1}", "type": t, "scope": "create_event",
                        "field": field, "operator": op, "value": v,
                        "condition": c.condition.model_dump() if c.condition else None,
                        "strength": c.strength, "priority": None, "source": c.source,
                        "overridden_by_request": c.overridden_by_request})
        except (ValidationError, ValueError, AssertionError, TypeError, IndexError) as e:
            errs.append(f"item {i}: {type(e).__name__}: {str(e)[:120]}")
    return out, errs


# --------------------------------------------------------------- verification
def with_constraints(case, constraints):
    c2 = dict(case)
    c2["gold_constraints"] = constraints       # evaluator reads this key
    return c2


def verify(case, call, constraints):
    """Check a proposed tool call against task rules + predicted constraints."""
    r = score_action(with_constraints(case, constraints), call)
    return r["hard_ok"], r["violated"], r["utility"]


def candidate_calls(case):
    rs = case["request_struct"]
    for d in rs["days"]:
        di = DAYS.index(d)
        for s in range(420, 1200 - rs["duration"] + 1, 15):
            for loc in LOCS:
                yield {"tool": "create_event", "date": f"2026-12-{7 + di:02d}",
                       "start_time": f"{s // 60:02d}:{s % 60:02d}", "duration_min": rs["duration"],
                       "location": loc, "event_type": rs["event_type"], "attendees": [rs["attendee"]]}


def feasibility(case, constraints) -> str:
    """'sat' | 'conflict' | 'no_slot' under the predicted hard constraints (exhaustive search;
    equivalent to a Z3 sat check on this finite domain)."""
    hard_case = with_constraints(case, constraints)
    empty = dict(hard_case, calendar_state=[])
    any_mem_ok = False
    for call in candidate_calls(case):
        if score_action(hard_case, call)["hard_ok"]:
            return "sat"
        if not any_mem_ok and score_action(empty, call)["hard_ok"]:
            any_mem_ok = True
    return "no_slot" if any_mem_ok else "conflict"


VIOLATION_TEXT = {
    "request_duration": "duration_min does not match the request",
    "time_window": "start_time must be on a 15-minute grid between 07:00 and 20:00",
    "calendar_overlap": "overlaps an existing calendar event",
    "parse_error": "the tool call could not be parsed (check field names and formats)",
}


def explain(violations, constraints, case=None):
    from pipeline.prompts import describe, allowed_dates
    by_id = {c["id"]: c for c in constraints}
    out = []
    for v in violations:
        if v == "request_day":
            out.append("the date must be one of the requested days: " +
                       (allowed_dates(case) if case else "see the request"))
        else:
            out.append(VIOLATION_TEXT.get(v) or describe(by_id[v]))
    return out
