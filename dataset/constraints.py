"""Constraint library for the scheduling domain.

Every constraint type implements:
  - check(action, ctx)  -> bool          (hard)  /  score(action, ctx) -> [0,1] (soft)
  - schema()            -> dict           gold constraint in the report's typed schema
  - render(phr)         -> str            natural-language memory text (phrasing index)
  - z3(v, ctx)          -> z3 expr        optional cross-check encoding

Time is minutes after local midnight (600 = 10:00). Days are 0..4 = Mon..Fri.
An action is a dict: {day, start, duration, location, event_type}.
ctx is a dict: {"calendar": [ {day, start, end, title}, ... ]}.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
LOCATIONS = ["zoom", "office", "cafe"]
LOC_WORD = {"zoom": "Zoom", "office": "the office", "cafe": "a cafe"}
LOC_PREP = {"zoom": "on Zoom", "office": "in the office", "cafe": "at a cafe"}
ETYPE_WORD = {"advisor": "my advisor", "team": "team", "social": "social", "interview": "interview"}


def fmt(m: int) -> str:
    h, mm = divmod(m, 60)
    suf = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{mm:02d} {suf}" if mm else f"{h12} {suf}"


def overlaps(s1, e1, s2, e2, gap=0) -> bool:
    """True if [s1,e1) and [s2,e2) are closer than `gap` minutes."""
    return not (e1 + gap <= s2 or e2 + gap <= s1)


@dataclass
class Constraint:
    id: str
    strength: str = "hard"          # "hard" | "soft"
    priority: Optional[int] = None
    source: Optional[str] = None    # memory id
    kind: str = ""

    # --- overridden by subclasses ---
    def active(self, a, ctx) -> bool:
        return True

    def check(self, a, ctx) -> bool:
        raise NotImplementedError

    def score(self, a, ctx) -> float:   # soft preferences
        return 1.0 if self.check(a, ctx) else 0.0

    def _schema(self) -> dict:
        raise NotImplementedError

    def schema(self) -> dict:
        d = {"id": self.id, "type": self.kind, "scope": "create_event",
             "condition": None, "strength": self.strength,
             "priority": self.priority, "source": self.source}
        d.update(self._schema())
        return d

    def render(self, phr: int) -> str:
        t = self.templates()
        return t[phr % len(t)]

    def templates(self) -> list[str]:
        raise NotImplementedError

    def z3(self, v, ctx):
        return None


# ----------------------------------------------------------------- hard types
@dataclass
class EarliestStart(Constraint):
    t: int = 600
    except_type: Optional[str] = None   # conditional exception, e.g. "advisor"
    kind: str = "earliest_start"

    def active(self, a, ctx):
        return not (self.except_type and a["event_type"] == self.except_type)

    def check(self, a, ctx):
        return (not self.active(a, ctx)) or a["start"] >= self.t

    def _schema(self):
        cond = None
        if self.except_type:
            cond = {"field": "event_type", "operator": "!=", "value": self.except_type}
        return {"field": "start", "operator": ">=", "value": self.t, "condition": cond}

    def templates(self):
        T = fmt(self.t)
        if self.except_type:
            w = ETYPE_WORD[self.except_type]
            return [
                f"I don't take meetings before {T}, unless it's with {w}.",
                f"Mornings are slow for me, so nothing before {T} — {w} is the only exception.",
                f"Please never book me earlier than {T}. The one exception is meetings with {w}.",
                f"Before {T} I'm not available for meetings, except when {w} needs me.",
            ]
        return [
            f"I don't take meetings before {T}.",
            f"I'm not a morning person — please keep meetings at {T} or later.",
            f"Nothing on my calendar should start before {T}.",
            f"I need my mornings free; the earliest I can meet is {T}.",
        ]

    def z3(self, v, ctx):
        import z3
        cond = z3.BoolVal(bool(self.active({"event_type": v["etype"]}, ctx)))
        return z3.Implies(cond, v["s"] >= self.t)


@dataclass
class LatestEnd(Constraint):
    t: int = 1020
    kind: str = "latest_end"

    def check(self, a, ctx):
        return a["start"] + a["duration"] <= self.t

    def _schema(self):
        return {"field": "end", "operator": "<=", "value": self.t}

    def templates(self):
        T = fmt(self.t)
        return [
            f"All my meetings have to be done by {T}.",
            f"I pick up my kid after work, so meetings must end by {T}.",
            f"I log off at {T} sharp; nothing can run past that.",
            f"Don't schedule anything that ends later than {T}.",
        ]

    def z3(self, v, ctx):
        return v["s"] + v["dur"] <= self.t


@dataclass
class NoDay(Constraint):
    days: tuple = (4,)
    kind: str = "no_day"

    def check(self, a, ctx):
        return a["day"] not in self.days

    def _schema(self):
        return {"field": "day", "operator": "not_in", "value": [DAYS[d] for d in self.days]}

    def templates(self):
        names = " or ".join(DAYS[d] + "s" for d in self.days)
        return [
            f"I never take meetings on {names}.",
            f"{names} are reserved for deep work, so no meetings then.",
            f"Please keep {names} completely meeting-free.",
            f"I'm unavailable for meetings on {names}.",
        ]

    def z3(self, v, ctx):
        import z3
        return z3.And(*[v["d"] != d for d in self.days])


@dataclass
class Buffer(Constraint):
    gap: int = 30
    kind: str = "buffer"

    def check(self, a, ctx):
        s, e = a["start"], a["start"] + a["duration"]
        return all(not overlaps(s, e, ev["start"], ev["end"], self.gap)
                   for ev in ctx["calendar"] if ev["day"] == a["day"])

    def _schema(self):
        return {"field": "gap_to_existing_events", "operator": ">=", "value": self.gap}

    def templates(self):
        g = self.gap
        return [
            f"I need at least {g} minutes between meetings.",
            f"Back-to-back meetings wear me out — leave a {g}-minute gap around each one.",
            f"Always keep a {g}-minute buffer before and after my other meetings.",
            f"Please don't schedule anything within {g} minutes of another meeting.",
        ]

    def z3(self, v, ctx):
        import z3
        cs = [z3.Implies(v["d"] == ev["day"],
                         z3.Or(v["s"] + v["dur"] + self.gap <= ev["start"],
                               v["s"] >= ev["end"] + self.gap))
              for ev in ctx["calendar"]]
        return z3.And(*cs) if cs else z3.BoolVal(True)


@dataclass
class MaxPerDay(Constraint):
    n: int = 3
    kind: str = "max_per_day"

    def check(self, a, ctx):
        k = sum(1 for ev in ctx["calendar"] if ev["day"] == a["day"])
        return k + 1 <= self.n

    def _schema(self):
        return {"field": "meetings_per_day", "operator": "<=", "value": self.n}

    def templates(self):
        n = self.n
        return [
            f"I can't handle more than {n} meetings in a single day.",
            f"My limit is {n} meetings per day, including everything already booked.",
            f"Never put more than {n} meetings on one day for me.",
            f"Once a day has {n} meetings, it's full.",
        ]

    def z3(self, v, ctx):
        import z3
        full = [d for d in range(5)
                if sum(1 for ev in ctx["calendar"] if ev["day"] == d) + 1 > self.n]
        return z3.And(*[v["d"] != d for d in full]) if full else z3.BoolVal(True)


@dataclass
class LocationIn(Constraint):
    allowed: tuple = ("zoom", "office")
    kind: str = "location_in"

    def check(self, a, ctx):
        return a["location"] in self.allowed

    def _schema(self):
        return {"field": "location", "operator": "in", "value": list(self.allowed)}

    def templates(self):
        al = " or ".join(LOC_PREP[x] for x in self.allowed)
        bn = " or ".join(LOC_PREP[x] for x in LOCATIONS if x not in self.allowed)
        return [
            f"I only do meetings {al}.",
            f"Please don't book meetings {bn}; {al} is fine.",
            f"Meetings need to happen {al} — nowhere else.",
            f"I won't meet {bn}. Stick to {al}.",
        ]

    def z3(self, v, ctx):
        import z3
        return z3.Or(*[v["loc"] == LOCATIONS.index(x) for x in self.allowed])


# ----------------------------------------------------------------- soft types
@dataclass
class PreferAfternoon(Constraint):
    strength: str = "soft"
    pivot: int = 780  # 1 PM
    kind: str = "prefer_afternoon"

    def check(self, a, ctx):
        return a["start"] >= self.pivot

    def score(self, a, ctx):
        if a["start"] >= self.pivot:
            return 1.0
        return max(0.0, 1 - (self.pivot - a["start"]) / 240)

    def _schema(self):
        return {"field": "start", "operator": ">=", "value": self.pivot,
                "scoring": "1 if start>=pivot else max(0, 1-(pivot-start)/240)"}

    def templates(self):
        P = fmt(self.pivot)
        return [
            f"If possible I'd rather meet in the afternoon, after {P}.",
            f"I focus best in the mornings, so afternoon meetings (after {P}) are ideal.",
            f"Afternoons work better for me than mornings, ideally {P} or later.",
            f"Not a hard rule, but I prefer meetings after {P}.",
        ]


@dataclass
class PreferDay(Constraint):
    strength: str = "soft"
    day: int = 1
    kind: str = "prefer_day"

    def check(self, a, ctx):
        return a["day"] == self.day

    def _schema(self):
        return {"field": "day", "operator": "==", "value": DAYS[self.day], "scoring": "binary"}

    def templates(self):
        D = DAYS[self.day]
        return [
            f"{D}s are usually my best day for meetings.",
            f"When there's a choice, I like to cluster meetings on {D}.",
            f"If it can be on a {D}, that's my preference.",
            f"I tend to prefer {D}s for meetings.",
        ]


@dataclass
class PreferLocation(Constraint):
    strength: str = "soft"
    loc: str = "zoom"
    kind: str = "prefer_location"

    def check(self, a, ctx):
        return a["location"] == self.loc

    def _schema(self):
        return {"field": "location", "operator": "==", "value": self.loc, "scoring": "binary"}

    def templates(self):
        L = LOC_PREP[self.loc]
        return [
            f"I generally prefer meeting {L}.",
            f"When it's an option, I like to meet {L}.",
            f"Given the choice, I'd pick meeting {L}.",
            f"My preference is to meet {L}, though I'm flexible.",
        ]


HARD_TYPES = [EarliestStart, LatestEnd, NoDay, Buffer, MaxPerDay, LocationIn]
SOFT_TYPES = [PreferAfternoon, PreferDay, PreferLocation]
