"""Synthetic long-horizon trace generator (used for the scaling analysis, RQ2).

Generates valid ContextMLDS patch sequences whose operation mix follows the
event types observed in the hand-authored scenarios.  Every generated patch is
checked with the reference validator (level V4) and must be violation-free.
"""
from __future__ import annotations

import random
from typing import List

from contextmlds.engine import apply_patch, new_state
from contextmlds.notation import fmt_object

EVENTS = [("fact", 0.38), ("constraint", 0.10), ("question", 0.10), ("decide", 0.15),
          ("revise", 0.08), ("conflict", 0.08), ("resolve", 0.07), ("change_constraint", 0.04)]


class Gen:
    def __init__(self, text_pool: List[str], value_pool: List[str], seed: int = 7):
        self.rng = random.Random(seed)
        self.texts = text_pool
        self.values = value_pool
        self.n = {"S": 0, "C": 0, "D": 0, "K": 0, "Q": 0}
        self.st = new_state()
        self.topic = 0

    def _id(self, p):
        self.n[p] += 1
        return f"{p}{self.n[p]}"

    def _live(self, etype, status=None):
        return [e for e in self.st.elements.values() if e.etype == etype and self.st.live(e.id)
                and (status is None or e.status == status)]

    def _src(self, turn, kind=None):
        sid = self._id("S")
        kind = kind or self.rng.choice(["user_statement", "user_statement", "document", "model_inference"])
        return sid, fmt_object("Source", {"id": sid, "kind": kind, "title": self.rng.choice(self.texts)[:48],
                                          "trust": "medium" if kind == "model_inference" else "high",
                                          "turn": turn, "status": "active"})

    def _key(self, ns):
        self.topic += 1
        return f"{ns}.topic{self.topic}.{self.rng.choice(['value', 'mode', 'limit', 'owner', 'interval'])}"

    def event(self, turn: int) -> List[str]:
        r = self.rng.random()
        acc = 0.0
        ev = EVENTS[-1][0]
        for name, p in EVENTS:
            acc += p
            if r < acc:
                ev = name
                break
        ops: List[str] = []
        if ev == "fact" or (ev in ("decide", "conflict", "revise", "resolve") and len(self._live("Claim")) < 3):
            sid, s = self._src(turn)
            ops.append("ADD " + s)
            for _ in range(self.rng.choice([1, 1, 2])):
                cid = self._id("C")
                ops.append("ADD " + fmt_object("Claim", {
                    "id": cid, "key": self._key("fact"), "value": self.rng.choice(self.values),
                    "text": self.rng.choice(self.texts), "confidence": self.rng.choice(["medium", "high"]),
                    "supportedBy": [sid], "status": "active"}))
            return ops
        if ev == "constraint":
            sid, s = self._src(turn, "user_statement")
            kid = self._id("K")
            return ["ADD " + s, "ADD " + fmt_object("Constraint", {
                "id": kid, "key": self._key("con"), "value": self.rng.choice(self.values),
                "text": self.rng.choice(self.texts), "strength": self.rng.choice(["hard", "soft"]),
                "source": sid, "status": "active"})]
        if ev == "question":
            qid = self._id("Q")
            return ["ADD " + fmt_object("OpenQuestion", {"id": qid, "text": self.rng.choice(self.texts),
                                                         "status": "open"})]
        if ev == "decide":
            sid, s = self._src(turn, "user_statement")
            basis = [e.id for e in self.rng.sample(self._live("Claim") + self._live("Constraint"),
                                                   k=min(3, len(self._live("Claim"))))]
            did = self._id("D")
            ops = ["ADD " + s, "ADD " + fmt_object("Decision", {
                "id": did, "key": self._key("dec"), "value": self.rng.choice(self.values),
                "rationale": self.rng.choice(self.texts), "alternatives": [self.rng.choice(self.values)],
                "basedOn": basis + [sid], "status": "confirmed"})]
            qs = self._live("OpenQuestion", "open")
            if qs:
                q = self.rng.choice(qs)
                ops.append(f'UPDATE OpenQuestion{{ id:"{q.id}", status:"resolved", resolvedBy:"{did}" }}')
            return ops
        if ev == "revise":
            ds = self._live("Decision", "confirmed")
            if not ds:
                return self.event(turn)
            old = self.rng.choice(ds)
            sid, s = self._src(turn, "user_statement")
            did = self._id("D")
            return ["ADD " + s, "ADD " + fmt_object("Decision", {
                "id": did, "key": old.attrs["key"], "value": old.attrs["value"] + " v2",
                "rationale": self.rng.choice(self.texts), "alternatives": [old.attrs["value"]],
                "basedOn": [sid], "status": "confirmed"}),
                f'LINK Decision("{did}") supersedes Decision("{old.id}")',
                f'DEPRECATE Decision("{old.id}") reason:"revised"']
        if ev == "conflict":
            cs = [c for c in self._live("Claim", "active")
                  if not any(o.attrs.get("key") == c.attrs["key"] and o.id != c.id and self.st.live(o.id)
                             for o in self._live("Claim"))]
            if not cs:
                return self.event(turn)
            c = self.rng.choice(cs)
            sid, s = self._src(turn, "document")
            cid = self._id("C")
            return ["ADD " + s, "ADD " + fmt_object("Claim", {
                "id": cid, "key": c.attrs["key"], "value": c.attrs["value"] + " (alt)",
                "text": self.rng.choice(self.texts), "confidence": "medium", "supportedBy": [sid],
                "status": "contested"}),
                f'UPDATE Claim{{ id:"{c.id}", status:"contested" }}',
                f'LINK Claim("{cid}") contradicts Claim("{c.id}")']
        if ev == "resolve":
            pairs = [(s, d) for (s, r, d) in sorted(self.st.links) if r == "contradicts"
                     and self.st.elements[s].status == "contested" and self.st.elements[d].status == "contested"]
            if not pairs:
                return self.event(turn)
            a, b = self.rng.choice(pairs)
            if self.rng.random() < 0.5:
                a, b = b, a
            return [f'DEPRECATE Claim("{b}") reason:"refuted"', f'UPDATE Claim{{ id:"{a}", status:"active" }}']
        # change_constraint
        ks = self._live("Constraint")
        if not ks:
            return self.event(turn)
        old = self.rng.choice(ks)
        sid, s = self._src(turn, "user_statement")
        kid = self._id("K")
        return ["ADD " + s, f'DEPRECATE Constraint("{old.id}") reason:"changed"',
                "ADD " + fmt_object("Constraint", {
                    "id": kid, "key": old.attrs["key"], "value": old.attrs["value"] + " (new)",
                    "text": self.rng.choice(self.texts), "strength": old.attrs["strength"],
                    "source": sid, "status": "active"})]

    def run(self, turns: int):
        """Yield (turn, patch_text, state_after)."""
        for t in range(1, turns + 1):
            for _attempt in range(20):
                ops = self.event(t)
                txt = "\n".join([f"PATCH v{self.st.version} -> v{self.st.version + 1}"] + ops)
                nst, vs, _ = apply_patch(self.st, txt, 4)
                if not vs:
                    break
            else:
                raise RuntimeError(f"generator could not produce a valid patch at turn {t}: {vs}")
            self.st = nst
            yield t, txt, nst
