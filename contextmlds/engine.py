"""Patch semantics and invariant checking for ContextMLDS.

`apply_patch` implements the operational semantics of a patch on a memory
state M_t and reports violations of the invariant catalogue, grouped into
cumulative validation levels:

  V1  syntax + schema   (per element, comparable to JSON-Schema validation)
  V2  + referential integrity
  V3  + lifecycle, immutability, provenance and version-chain rules
  V4  + key-based consistency (contradiction / constraint conflicts)

The same code serves as (a) an optional external gatekeeper and (b) the
oracle that defines what an in-window SELF_CHECK is expected to report.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .metamodel import MetaModel, PROFILE_LOADERS, core_profile
from .notation import Op, ParseError, Patch, fmt_object, fmt_value, parse_patch

LEVEL_OF = {"P": 1, "S": 1, "R": 2, "L": 3, "K": 4, "W": 5}

CATALOGUE = {
    "P1": "patch is syntactically well-formed",
    "S1": "element and relation types are declared in an active profile",
    "S2": "only declared attributes are used",
    "S3": "required attributes are present",
    "S4": "attribute values conform to their declared datatype / enumeration",
    "S5": "identifiers match the prefix of their element type",
    "S6": "reference lists respect their minimum multiplicity",
    "S7": "activated profiles exist",
    "R1": "identifiers are unique (no ADD of an existing id)",
    "R2": "UPDATE/DEPRECATE/LINK targets exist",
    "R3": "reference attributes resolve to existing elements",
    "R4": "references and links respect the admissible target types",
    "R5": "declared reference types match the referenced element",
    "R6": "links are irreflexive and UNLINK removes an existing link",
    "L1": "status values follow the lifecycle state machine",
    "L2": "frozen attributes of confirmed/accepted elements are not overwritten",
    "L3": "superseded decisions are superseded by a live decision",
    "L4": "new references do not point to inactive elements",
    "L5": "resolved questions name their resolution",
    "L6": "patches extend the current version (v_n -> v_n+1)",
    "K1": "live claims with equal key and different value are linked by 'contradicts' and contested",
    "K2": "live decisions with equal key agree on their value",
    "K3": "live decisions agree with active hard constraints of equal key",
}

# Advisory (non-blocking) checks, reported at level 5 only.
ADVISORY = {
    "W1": "a newly introduced key closely resembles an existing live key (possible paraphrase)",
}


def _key_tokens(key: str):
    import re as _re
    return [t for t in _re.split(r"[._]", key.lower()) if t]


def similar_keys(a: str, b: str, threshold: float = 0.5) -> bool:
    """Deterministic near-key heuristic: same subject token and token Jaccard >= threshold."""
    ta, tb = _key_tokens(a), _key_tokens(b)
    if not ta or not tb or ta[0] != tb[0] or a == b:
        return False
    sa, sb = set(ta), set(tb)
    return len(sa & sb) / len(sa | sb) >= threshold


@dataclass
class Violation:
    code: str
    message: str

    @property
    def level(self) -> int:
        return LEVEL_OF[self.code[0]]

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclass
class Element:
    etype: str
    attrs: Dict[str, Any]
    since: int

    @property
    def id(self) -> str:
        return self.attrs["id"]

    @property
    def status(self) -> str:
        return self.attrs.get("status", "")


@dataclass
class State:
    mm: MetaModel
    version: int = 0
    elements: Dict[str, Element] = field(default_factory=dict)
    links: Set[Tuple[str, str, str]] = field(default_factory=set)

    def copy(self) -> "State":
        return copy.deepcopy(self)

    def live(self, eid: str) -> bool:
        e = self.elements.get(eid)
        if e is None:
            return False
        return e.status not in self.mm.types[e.etype].inactive_states


def new_state(profiles: Optional[List[str]] = None) -> State:
    mm = core_profile()
    for p in profiles or []:
        if p != "ctx.core@1.0":
            PROFILE_LOADERS[p](mm)
    return State(mm=mm)


# ------------------------------------------------------------------ schema
def _check_value(attr, v) -> Optional[str]:
    k = attr.kind
    if k == "str" and not isinstance(v, str):
        return "string expected"
    if k == "int" and not isinstance(v, int):
        return "integer expected"
    if k == "enum" and (not isinstance(v, str) or v not in attr.enum):
        return f"value {fmt_value(v)} not in {{{', '.join(attr.enum)}}}"
    if k == "ref" and not isinstance(v, str):
        return "identifier expected"
    if k in ("reflist", "strlist"):
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            return "list of strings expected"
    return None


def _schema_check(mm: MetaModel, op: Op, out: List[Violation]) -> bool:
    """Per-operation checks that need no state (V1). Returns False if the
    operation is unusable."""
    ok = True
    if op.kind == "USE":
        if op.profile not in PROFILE_LOADERS and not op.profile.startswith("ctx.core@"):
            out.append(Violation("S7", f"unknown profile {op.profile}"))
            return False
        return True
    if op.kind in ("ADD", "UPDATE", "DEPRECATE"):
        et = mm.types.get(op.etype)
        if et is None:
            out.append(Violation("S1", f"unknown element type {op.etype}"))
            return False
        ident = op.ident if op.kind == "DEPRECATE" else op.attrs.get("id")
        if not isinstance(ident, str):
            out.append(Violation("S3", f"{op.kind} {op.etype} without id"))
            return False
        if not et.id_pattern.match(ident):
            out.append(Violation("S5", f"id {ident} does not match {op.etype} prefix {et.prefix}"))
            ok = False
        if op.kind == "DEPRECATE":
            return ok
        for k, v in op.attrs.items():
            a = et.attrs.get(k)
            if a is None:
                out.append(Violation("S2", f"{op.etype}.{k} is not declared"))
                ok = False
                continue
            msg = _check_value(a, v)
            if msg:
                out.append(Violation("S4", f"{op.etype}.{k}: {msg}"))
                ok = False
            elif a.kind in ("reflist", "strlist") and len(v) < a.min_items:
                out.append(Violation("S6", f"{op.etype}.{k} needs >= {a.min_items} item(s)"))
                ok = False
        if op.kind == "ADD":
            if "status" not in op.attrs:          # default value, as for MOF/Ecore attributes
                op.attrs["status"] = et.initial_states[0]
            for k, a in et.attrs.items():
                if a.required and k not in op.attrs:
                    out.append(Violation("S3", f"{op.etype}.{k} is required"))
                    ok = False
        return ok
    # LINK / UNLINK
    if op.rel not in mm.relations:
        out.append(Violation("S1", f"unknown relation {op.rel}"))
        return False
    for decl, ident in (op.src, op.dst):
        et = mm.types.get(decl)
        if et is None:
            out.append(Violation("S1", f"unknown element type {decl}"))
            return False
        if not et.id_pattern.match(ident):
            out.append(Violation("S5", f"id {ident} does not match {decl} prefix {et.prefix}"))
            ok = False
    return ok


# ------------------------------------------------------------------ apply
def _refs_of(mm: MetaModel, etype: str, attrs: Dict[str, Any]):
    et = mm.types[etype]
    for k, v in attrs.items():
        a = et.attrs.get(k)
        if a is None:
            continue
        if a.kind == "ref" and isinstance(v, str):
            yield k, v, a
        elif a.kind == "reflist" and isinstance(v, list):
            for x in v:
                yield k, x, a


def apply_patch(state: State, patch_text: str, level: int = 4, lenient: bool = True
                ) -> Tuple[State, List[Violation], Optional[Patch]]:
    """Apply a patch to a copy of `state`; return (new_state, violations, patch).
    Violations above `level` are filtered out.  The caller decides whether to
    commit (gatekeeper policy fail-on-error)."""
    vs: List[Violation] = []
    try:
        patch = parse_patch(patch_text, lenient)
    except ParseError as e:
        return state, [Violation("P1", str(e))], None

    st = state.copy()
    if patch.base != state.version or patch.target != state.version + 1:
        vs.append(Violation("L6", f"patch v{patch.base}->v{patch.target} does not extend v{state.version}"))
    new_version = state.version + 1
    introduced: List[Tuple[str, str, str]] = []   # (holder, rel/attr, target) introduced in this patch
    touched: Set[str] = set()

    for op in patch.ops:
        if op.kind == "USE":
            if _schema_check(st.mm, op, vs) and op.profile not in st.mm.profiles:
                PROFILE_LOADERS[op.profile](st.mm)
            continue
        if not _schema_check(st.mm, op, vs):
            continue
        mm = st.mm
        if op.kind == "ADD":
            et = mm.types[op.etype]
            ident = op.attrs["id"]
            if ident in st.elements:
                vs.append(Violation("R1", f"id {ident} already exists"))
                continue
            status = op.attrs.get("status")
            if status is not None and status not in et.initial_states:
                vs.append(Violation("L1", f"{ident} cannot start in state {status}"))
            for k, tgt, a in _refs_of(mm, op.etype, op.attrs):
                if tgt not in st.elements:
                    vs.append(Violation("R3", f"{ident}.{k} -> {tgt} does not resolve"))
                elif st.elements[tgt].etype not in a.targets:
                    vs.append(Violation("R4", f"{ident}.{k} -> {tgt} ({st.elements[tgt].etype}) not admissible"))
                else:
                    introduced.append((ident, k, tgt))
            st.elements[ident] = Element(op.etype, dict(op.attrs), new_version)
            touched.add(ident)
        elif op.kind == "UPDATE":
            ident = op.attrs["id"]
            e = st.elements.get(ident)
            if e is None:
                vs.append(Violation("R2", f"UPDATE target {ident} does not exist"))
                continue
            if e.etype != op.etype:
                vs.append(Violation("R5", f"{ident} is a {e.etype}, not a {op.etype}"))
                continue
            et = mm.types[e.etype]
            if "status" in op.attrs and op.attrs["status"] != e.status:
                if op.attrs["status"] not in et.transitions.get(e.status, ()):
                    vs.append(Violation("L1", f"{ident}: transition {e.status} -> {op.attrs['status']} not allowed"))
            if e.status in et.frozen_in:
                for k in et.frozen_attrs:
                    if k in op.attrs and op.attrs[k] != e.attrs.get(k):
                        vs.append(Violation("L2", f"{ident}.{k} is frozen while {e.status}"))
            for k, tgt, a in _refs_of(mm, e.etype, {k: v for k, v in op.attrs.items() if k != "id"}):
                if tgt not in st.elements:
                    vs.append(Violation("R3", f"{ident}.{k} -> {tgt} does not resolve"))
                elif st.elements[tgt].etype not in a.targets:
                    vs.append(Violation("R4", f"{ident}.{k} -> {tgt} ({st.elements[tgt].etype}) not admissible"))
                else:
                    old = e.attrs.get(k)
                    if not (isinstance(old, list) and tgt in old) and old != tgt:
                        introduced.append((ident, k, tgt))
            e.attrs.update({k: v for k, v in op.attrs.items()})
            touched.add(ident)
        elif op.kind == "DEPRECATE":
            e = st.elements.get(op.ident)
            if e is None:
                vs.append(Violation("R2", f"DEPRECATE target {op.ident} does not exist"))
                continue
            if e.etype != op.etype:
                vs.append(Violation("R5", f"{op.ident} is a {e.etype}, not a {op.etype}"))
                continue
            et = mm.types[e.etype]
            if et.terminal_state not in et.transitions.get(e.status, ()):
                vs.append(Violation("L1", f"{op.ident}: transition {e.status} -> {et.terminal_state} not allowed"))
            e.attrs["status"] = et.terminal_state
            touched.add(op.ident)
        else:  # LINK / UNLINK
            (sd, s), (dd, d) = op.src, op.dst
            bad = False
            for decl, ident in ((sd, s), (dd, d)):
                if ident not in st.elements:
                    vs.append(Violation("R2", f"{op.kind} endpoint {ident} does not exist"))
                    bad = True
                elif st.elements[ident].etype != decl:
                    vs.append(Violation("R5", f"{ident} is a {st.elements[ident].etype}, not a {decl}"))
                    bad = True
            if bad:
                continue
            rel = mm.relations[op.rel]
            if st.elements[s].etype not in rel.sources or st.elements[d].etype not in rel.targets:
                vs.append(Violation("R4", f"{op.rel}({st.elements[s].etype} -> {st.elements[d].etype}) not admissible"))
                continue
            if rel.irreflexive and s == d:
                vs.append(Violation("R6", f"{op.rel} link from {s} to itself"))
                continue
            t = (s, op.rel, d)
            if op.kind == "LINK":
                if t not in st.links:
                    st.links.add(t)
                    introduced.append((s, op.rel, d))
            else:
                if t not in st.links:
                    vs.append(Violation("R6", f"UNLINK of non-existent link {s} {op.rel} {d}"))
                else:
                    st.links.discard(t)
            touched.update((s, d))

    st.version = new_version
    _state_checks(st, introduced, touched, vs)
    if level >= 5:
        _advisory_checks(state, patch, vs)
    return st, [v for v in vs if v.level <= level], patch


def _advisory_checks(pre: State, patch: Patch, vs: List[Violation]) -> None:
    """W1: flag new keys that resemble live keys of the state before the patch."""
    old_keys = sorted({e.attrs.get("key") for e in pre.elements.values()
                       if pre.mm.types[e.etype].keyed and pre.live(e.id) and e.attrs.get("key")})
    for op in patch.ops:
        if op.kind != "ADD" or not isinstance(op.attrs.get("key"), str):
            continue
        k = op.attrs["key"]
        if k in old_keys:
            continue
        near = [o for o in old_keys if similar_keys(k, o)]
        if near:
            vs.append(Violation("W1", f"new key '{k}' resembles live key(s) {', '.join(near)}"))


def _state_checks(st: State, introduced, touched, vs: List[Violation]) -> None:
    mm = st.mm
    # L4: newly introduced dependencies must not point to inactive elements
    for holder, how, tgt in introduced:
        if how in ("supersedes", "contradicts"):
            continue
        if tgt in st.elements and not st.live(tgt):
            vs.append(Violation("L4", f"{holder} {how} -> {tgt} which is {st.elements[tgt].status}"))
        if how in mm.relations and holder in st.elements and not st.live(holder):
            vs.append(Violation("L4", f"new '{how}' link from {holder} which is {st.elements[holder].status}"))
    # L3: superseded decisions need a live superseding decision
    for e in st.elements.values():
        if e.etype == "Decision" and e.status == "superseded":
            sup = [s for (s, r, d) in st.links if r == "supersedes" and d == e.id and st.live(s)]
            if not sup:
                vs.append(Violation("L3", f"{e.id} is superseded but no live decision supersedes it"))
    # L5: resolved questions carry their resolution
    for eid in touched:
        e = st.elements.get(eid)
        if e and e.etype == "OpenQuestion" and e.status == "resolved" and not e.attrs.get("resolvedBy"):
            vs.append(Violation("L5", f"{eid} resolved without resolvedBy"))
    # K1-K3: key-based consistency
    by_key: Dict[str, List[Element]] = {}
    for e in st.elements.values():
        if mm.types[e.etype].keyed and st.live(e.id):
            by_key.setdefault(e.attrs.get("key", ""), []).append(e)
    linked = {(s, d) for (s, r, d) in st.links if r == "contradicts"}
    for key, es in by_key.items():
        claims = [e for e in es if e.etype == "Claim"]
        for i in range(len(claims)):
            for j in range(i + 1, len(claims)):
                a, b = claims[i], claims[j]
                if a.attrs.get("value") == b.attrs.get("value"):
                    continue
                flagged = ((a.id, b.id) in linked or (b.id, a.id) in linked) and \
                          a.status == "contested" and b.status == "contested"
                if not flagged:
                    vs.append(Violation("K1", f"{a.id} and {b.id} disagree on '{key}' without a flagged contradiction"))
        decs = [e for e in es if e.etype == "Decision"]
        for i in range(len(decs)):
            for j in range(i + 1, len(decs)):
                if decs[i].attrs.get("value") != decs[j].attrs.get("value"):
                    vs.append(Violation("K2", f"{decs[i].id} and {decs[j].id} decide '{key}' differently"))
        hard = [e for e in es if e.etype == "Constraint" and e.attrs.get("strength") == "hard"]
        for d in decs:
            for c in hard:
                if d.attrs.get("value") != c.attrs.get("value"):
                    vs.append(Violation("K3", f"{d.id} violates hard constraint {c.id} on '{key}'"))


# ------------------------------------------------------------------ views
TYPE_ORDER = ["Goal", "Source", "Concept", "Constraint", "Claim", "Decision", "OpenQuestion",
              "Requirement", "Asset", "Threat", "Control"]


def _sort_key(e: Element):
    t = TYPE_ORDER.index(e.etype) if e.etype in TYPE_ORDER else 99
    num = int("".join(ch for ch in e.id if ch.isdigit()) or 0)
    return (t, num)


def snapshot(st: State, active_only: bool = False) -> str:
    """Serialise M_t in the ContextMLDS concrete syntax."""
    lines = [f"CONTEXT_MLDS v{st.version} PROFILES {', '.join(st.mm.profiles)}"]
    for e in sorted(st.elements.values(), key=_sort_key):
        if active_only and not st.live(e.id):
            continue
        lines.append(fmt_object(e.etype, e.attrs))
    for (s, r, d) in sorted(st.links):
        if active_only and not (st.live(s) and st.live(d)):
            continue
        lines.append(f'{st.elements[s].etype}("{s}") {r} {st.elements[d].etype}("{d}")')
    return "\n".join(lines)


def self_check_report(vs: List[Violation], checked_level: int = 4) -> str:
    """Deterministic rendering of the SELF_CHECK block that the protocol asks
    the model to emit after each patch."""
    codes = sorted(c for c in CATALOGUE if LEVEL_OF[c[0]] <= checked_level)
    if not vs:
        return f"SELF_CHECK PASS [{' '.join(codes)}]"
    return "SELF_CHECK FAIL\n" + "\n".join(f"- {v}" for v in vs)


def replay(scenario, level: int = 4):
    """Replay a scenario's gold patches; return list of (state, violations)."""
    st = new_state([p for p in scenario.profiles if p != "ctx.core@1.0"])
    out = []
    for t in scenario.turns:
        nst, vs, _ = apply_patch(st, t.patch_text, level)
        out.append((nst, vs))
        st = nst
    return out
