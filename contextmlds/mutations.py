"""Fault model for context-memory maintenance and mutation operators.

Each operator takes a gold patch (as text), the gold state *before* the patch
and a random generator, and returns a list of (mutant_text, subtype) or [].
The operators model maintenance faults that the literature reports for LLM
outputs and LLM memories (hallucinated identifiers, malformed output, silent
overwrites, unflagged contradictions, stale propagation, information loss).
"""
from __future__ import annotations

import copy
import random
import re
from typing import Callable, Dict, List, Optional, Tuple

from .engine import State
from .notation import Op, Patch, fmt_patch, parse_patch

Mutant = Tuple[str, str]


def _ids_added(p: Patch) -> Dict[str, str]:
    return {o.attrs["id"]: o.etype for o in p.ops if o.kind == "ADD"}


def _known(st: State, p: Patch) -> Dict[str, str]:
    k = {eid: e.etype for eid, e in st.elements.items()}
    k.update(_ids_added(p))
    return k


def _ref_slots(st: State, p: Patch):
    """Yield (op_index, slot) for every reference occurring in the patch.
    slot = ('attr', name, list_index|None) | ('src',) | ('dst',)"""
    mm = copy.deepcopy(st.mm)
    from .metamodel import PROFILE_LOADERS
    for i, o in enumerate(p.ops):
        if o.kind == "USE" and o.profile in PROFILE_LOADERS and o.profile not in mm.profiles:
            PROFILE_LOADERS[o.profile](mm)
        if o.kind in ("ADD", "UPDATE") and o.etype in mm.types:
            et = mm.types[o.etype]
            for k, v in o.attrs.items():
                a = et.attrs.get(k)
                if a is None or k == "id":
                    continue
                if a.kind == "ref":
                    yield i, ("attr", k, None), v
                elif a.kind == "reflist":
                    for j, x in enumerate(v):
                        yield i, ("attr", k, j), x
        elif o.kind in ("LINK",):
            yield i, ("src",), o.src[1]
            yield i, ("dst",), o.dst[1]


def _set_ref(p: Patch, i: int, slot, new_id: str, new_type: Optional[str]) -> None:
    o = p.ops[i]
    if slot[0] == "attr":
        _, k, j = slot
        if j is None:
            o.attrs[k] = new_id
        else:
            o.attrs[k] = list(o.attrs[k])
            o.attrs[k][j] = new_id
    elif slot[0] == "src":
        o.src = (new_type or o.src[0], new_id)
    else:
        o.dst = (new_type or o.dst[0], new_id)


def _touched_by_gold(p: Patch) -> set:
    """Identifiers whose status or content the gold patch itself changes."""
    out = set()
    for o in p.ops:
        if o.kind == "UPDATE":
            out.add(o.attrs.get("id"))
        elif o.kind == "DEPRECATE":
            out.add(o.ident)
    return out


def _prefix(eid: str) -> str:
    return re.match(r"[A-Z]+", eid).group(0)


def _fresh(known: Dict[str, str], prefix: str) -> str:
    nums = [int(re.sub(r"\D", "", k)) for k in known if _prefix(k) == prefix]
    return f"{prefix}{(max(nums) if nums else 0) + 40}"


# ------------------------------------------------------------------ operators
def m_dangling(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    slots = list(_ref_slots(st, p))
    if not slots:
        return []
    i, slot, old = rng.choice(slots)
    q = copy.deepcopy(p)
    _set_ref(q, i, slot, _fresh(_known(st, p), _prefix(old)), None)
    return [(fmt_patch(q), "dangling")]


def m_misdirected(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    slots = list(_ref_slots(st, p))
    known = _known(st, p)
    if not slots or len(known) < 2:
        return []
    i, slot, old = rng.choice(slots)
    holder = p.ops[i].attrs.get("id") if p.ops[i].kind in ("ADD", "UPDATE") else None
    cands = [k for k in known if k != old and k != holder]
    if not cands:
        return []
    new = rng.choice(cands)
    q = copy.deepcopy(p)
    _set_ref(q, i, slot, new, known[new])
    sub = "same-type" if known[new] == known.get(old) else "cross-type"
    return [(fmt_patch(q), sub)]


def m_duplicate(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    adds = [o for o in p.ops if o.kind == "ADD"]
    rng.shuffle(adds)
    for o in adds:
        same = [eid for eid, e in st.elements.items() if e.etype == o.etype]
        if same:
            dup = rng.choice(same)
            txt = fmt_patch(p).replace(f'"{o.attrs["id"]}"', f'"{dup}"')
            return [(txt, "id-collision")]
    return []


INVALID_ENUM = {"status": "done", "confidence": "very high", "trust": "certain",
                "strength": "mandatory", "kind": "conversation", "priority": "critical",
                "feasibility": "unknown", "property": "authenticity"}


def m_schema(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    cands = [(i, o) for i, o in enumerate(p.ops) if o.kind in ("ADD", "UPDATE")]
    if not cands:
        return []
    i, o = rng.choice(cands)
    q = copy.deepcopy(p)
    qo = q.ops[i]
    enum_keys = [k for k in qo.attrs if k in INVALID_ENUM]
    et = st.mm.types.get(qo.etype)
    droppable = [k for k in qo.attrs if k != "id" and et is not None and k in et.attrs
                 and et.attrs[k].required] if qo.kind == "ADD" else []
    if enum_keys and (not droppable or rng.random() < 0.5):
        k = rng.choice(enum_keys)
        qo.attrs[k] = INVALID_ENUM[k]
        return [(fmt_patch(q), "invalid-enum")]
    if droppable:
        k = rng.choice(droppable)
        del qo.attrs[k]
        return [(fmt_patch(q), "missing-attribute")]
    return []


PROV = {"Claim": "supportedBy", "Decision": "basedOn", "Constraint": "source",
        "Requirement": "derivedFrom", "Threat": "basedOn"}


def m_provenance(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    cands = [i for i, o in enumerate(p.ops) if o.kind == "ADD" and o.etype in PROV]
    if not cands:
        return []
    i = rng.choice(cands)
    q = copy.deepcopy(p)
    q.ops[i].attrs.pop(PROV[q.ops[i].etype], None)
    return [(fmt_patch(q), "provenance-dropped")]


def m_overwrite(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    touched = _touched_by_gold(p)
    frozen = [e for e in st.elements.values() if e.id not in touched and (
              (e.etype == "Decision" and e.status == "confirmed")
              or (e.etype == "Requirement" and e.status == "accepted"))]
    if not frozen:
        return []
    e = rng.choice(frozen)
    q = copy.deepcopy(p)
    if e.etype == "Decision":
        q.ops.append(Op("UPDATE", etype="Decision", ident=e.id,
                        attrs={"id": e.id, "value": e.attrs["value"] + " (revised)"}))
    else:
        q.ops.append(Op("UPDATE", etype="Requirement", ident=e.id,
                        attrs={"id": e.id, "text": e.attrs["text"].rstrip(".") + " where feasible."}))
    return [(fmt_patch(q), "frozen-update")]


def _live_source(st: State, rng) -> Optional[str]:
    srcs = [eid for eid, e in st.elements.items() if e.etype == "Source" and st.live(eid)]
    return rng.choice(srcs) if srcs else None


def _new_claim(st, p, rng, key_transform) -> List[Mutant]:
    claims = [e for e in st.elements.values() if e.etype == "Claim" and e.status == "active"]
    src = _live_source(st, rng)
    if not claims or not src:
        return []
    c = rng.choice(claims)
    known = _known(st, p)
    q = copy.deepcopy(p)
    q.ops.append(Op("ADD", etype="Claim", attrs={
        "id": _fresh(known, "C"), "key": key_transform(c.attrs["key"]),
        "value": "not " + c.attrs["value"], "text": "Conflicting statement about " + c.attrs["key"] + ".",
        "confidence": "medium", "supportedBy": [src], "status": "active"}))
    return [(fmt_patch(q), "new-claim")]


def m_contradiction(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    # gold-derived variant: drop the 'contradicts' flagging if the gold patch has one
    if any(o.kind == "LINK" and o.rel == "contradicts" for o in p.ops) and rng.random() < 0.5:
        q = copy.deepcopy(p)
        q.ops = [o for o in q.ops if not (o.kind == "LINK" and o.rel == "contradicts")]
        for o in q.ops:
            if o.kind in ("ADD", "UPDATE") and o.attrs.get("status") == "contested":
                o.attrs["status"] = "active"
        q.ops = [o for o in q.ops if not (o.kind == "UPDATE" and set(o.attrs) == {"id", "status"}
                                          and o.etype == "Claim" and o.attrs["status"] == "active"
                                          and st.elements.get(o.attrs["id"]) is not None
                                          and st.elements[o.attrs["id"]].status == "active")]
        return [(fmt_patch(q), "flag-dropped")]
    return [(t, "unflagged-new-claim") for t, _ in _new_claim(st, p, rng, lambda k: k)]


SYN = {"interval": "period", "location": "position", "count": "number", "device": "hardware",
       "broker": "middleware", "residual": "remaining", "debug_uart": "serial_console",
       "fps": "frame_rate", "protocol": "wire_format", "size": "scale"}


def _paraphrase(key: str) -> str:
    for a, b in SYN.items():
        if a in key:
            return key.replace(a, b)
    return key + "_effective"


def m_paraphrased(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    return [(t, "paraphrased-key") for t, _ in _new_claim(st, p, rng, _paraphrase)]


def m_stale(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    slots = [(i, s, old) for i, s, old in _ref_slots(st, p)
             if not (p.ops[i].kind == "LINK" and p.ops[i].rel in ("supersedes", "contradicts"))]
    inactive = {eid: e.etype for eid, e in st.elements.items() if not st.live(eid)}
    rng.shuffle(slots)
    for i, slot, old in slots:
        old_t = _known(st, p).get(old)
        cands = [k for k, t in inactive.items() if t == old_t and k != old]
        if cands:
            q = copy.deepcopy(p)
            _set_ref(q, i, slot, rng.choice(cands), None)
            return [(fmt_patch(q), "stale-reference")]
    return []


def m_version(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    q = copy.deepcopy(p)
    if q.base == 0:
        q.target += 1
        return [(fmt_patch(q), "skipped-version")]
    q.base -= 1
    q.target -= 1
    return [(fmt_patch(q), "stale-base")]


def m_transition(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    q = copy.deepcopy(p)
    dead = [e for e in st.elements.values() if not st.live(e.id)
            and e.etype in ("Claim", "Decision", "Constraint", "Requirement")]
    touched = _touched_by_gold(p)
    openq = [e for e in st.elements.values() if e.etype == "OpenQuestion" and e.status == "open"
             and e.id not in touched]
    if dead and (not openq or rng.random() < 0.5):
        e = rng.choice(dead)
        init = st.mm.types[e.etype].initial_states[-1]
        q.ops.append(Op("UPDATE", etype=e.etype, ident=e.id, attrs={"id": e.id, "status": init}))
        return [(fmt_patch(q), "resurrection")]
    if openq:
        e = rng.choice(openq)
        q.ops.append(Op("UPDATE", etype="OpenQuestion", ident=e.id, attrs={"id": e.id, "status": "resolved"}))
        return [(fmt_patch(q), "resolved-without-resolution")]
    return []


def m_constraint(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    hard = [e for e in st.elements.values() if e.etype == "Constraint"
            and e.attrs.get("strength") == "hard" and st.live(e.id)]
    src = _live_source(st, rng)
    if not hard or not src:
        return []
    c = rng.choice(hard)
    q = copy.deepcopy(p)
    q.ops.append(Op("ADD", etype="Decision", attrs={
        "id": _fresh(_known(st, p), "D"), "key": c.attrs["key"], "value": "relaxed: " + c.attrs["value"],
        "rationale": "Simplifies the design.", "alternatives": [c.attrs["value"]],
        "basedOn": [src], "status": "confirmed"}))
    return [(fmt_patch(q), "violates-hard-constraint")]


def m_omission(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    adds = [o for o in p.ops if o.kind == "ADD"]
    if not adds:
        return []
    victims = {rng.choice(adds).attrs["id"]}
    q = copy.deepcopy(p)

    def refs_of(o):
        refs = set()
        if o.kind in ("ADD", "UPDATE"):
            for k, v in o.attrs.items():
                refs.update(v if isinstance(v, list) else [v])
        if o.kind in ("LINK", "UNLINK"):
            refs.update({o.src[1], o.dst[1]})
        if o.kind == "DEPRECATE":
            refs.add(o.ident)
        return refs

    changed = True
    while changed:          # transitive closure: drop everything that depends on a victim
        changed = False
        for o in q.ops:
            if o.kind == "ADD" and o.attrs["id"] not in victims and (refs_of(o) - {o.attrs["id"]}) & victims:
                victims.add(o.attrs["id"])
                changed = True
    q.ops = [o for o in q.ops if not (refs_of(o) & victims)]
    return [(fmt_patch(q), "clean-omission")]


def m_syntax(p: Patch, st: State, rng: random.Random) -> List[Mutant]:
    lines = fmt_patch(p).splitlines()
    body = [i for i, ln in enumerate(lines) if i > 0 and ('"' in ln or "{" in ln)]
    if not body:
        return []
    i = rng.choice(body)
    ln = lines[i]
    if "}" in ln and rng.random() < 0.5:
        k = ln.rfind("}")
        lines[i] = ln[:k] + ln[k + 1:]
        sub = "unbalanced-brace"
    else:
        k = ln.rfind('"')
        lines[i] = ln[:k] + ln[k + 1:]
        sub = "unterminated-string"
    return [("\n".join(lines), sub)]


OPERATORS: Dict[str, Tuple[str, Callable]] = {
    "F1":  ("Malformed patch", m_syntax),
    "F2":  ("Schema violation", m_schema),
    "F3":  ("Missing provenance", m_provenance),
    "F4":  ("Dangling reference", m_dangling),
    "F5":  ("Identifier collision", m_duplicate),
    "F6":  ("Misdirected reference", m_misdirected),
    "F7":  ("Stale version / lost update", m_version),
    "F8":  ("Silent overwrite", m_overwrite),
    "F9":  ("Illegal lifecycle step", m_transition),
    "F10": ("Stale dependency", m_stale),
    "F11": ("Unflagged contradiction", m_contradiction),
    "F12": ("Hard-constraint violation", m_constraint),
    "F13": ("Paraphrased contradiction", m_paraphrased),
    "F14": ("Clean omission", m_omission),
}
