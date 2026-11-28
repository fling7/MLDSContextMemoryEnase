"""Textual notation for ContextMLDS patches and snapshots (M1 concrete syntax).

Patch grammar (one operation per line, optional leading '- '):

    PATCH v<n> -> v<m>
    USE PROFILE <name>@<version>
    ADD <Type>{ key:value, ... }
    UPDATE <Type>{ id:"X", key:value, ... }
    DEPRECATE <Type>("X") [reason:"..."]
    LINK <Type>("A") <relation> <Type>("B")
    UNLINK <Type>("A") <relation> <Type>("B")

Values: "string" | integer | [value, ...]
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class ParseError(Exception):
    pass


@dataclass
class Op:
    kind: str                         # ADD UPDATE DEPRECATE LINK UNLINK USE
    etype: Optional[str] = None
    attrs: Dict[str, Any] = field(default_factory=dict)
    ident: Optional[str] = None
    rel: Optional[str] = None
    src: Optional[Tuple[str, str]] = None   # (declared type, id)
    dst: Optional[Tuple[str, str]] = None
    reason: Optional[str] = None
    profile: Optional[str] = None


@dataclass
class Patch:
    base: int
    target: int
    ops: List[Op]


# ---------------------------------------------------------------- values
class _Null:
    """Marker for an explicit null literal (lenient mode): the attribute is treated as absent."""


NULL = _Null()


def _parse_value(s: str, i: int, lenient: bool = False) -> Tuple[Any, int]:
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s):
        raise ParseError("value expected")
    c = s[i]
    if c == '"':
        j = i + 1
        buf = []
        while j < len(s):
            if s[j] == "\\" and j + 1 < len(s):
                buf.append(s[j + 1]); j += 2; continue
            if s[j] == '"':
                return "".join(buf), j + 1
            buf.append(s[j]); j += 1
        raise ParseError("unterminated string")
    if c == "[":
        j = i + 1
        items: List[Any] = []
        while True:
            while j < len(s) and s[j].isspace():
                j += 1
            if j < len(s) and s[j] == "]":
                return items, j + 1
            v, j = _parse_value(s, j, lenient)
            if v is not NULL:
                items.append(v)
            while j < len(s) and s[j].isspace():
                j += 1
            if j < len(s) and s[j] == ",":
                j += 1
                continue
            if j < len(s) and s[j] == "]":
                return items, j + 1
            raise ParseError("',' or ']' expected in list")
    m = re.match(r"-?[0-9]+(?![A-Za-z_])", s[i:])
    if m:
        return int(m.group(0)), i + len(m.group(0))
    if lenient:
        # LLM-friendly literals: ref("X") -> "X", null/None -> absent, bare identifiers -> strings
        m = re.match(r'ref\(\s*"([^"]*)"\s*\)', s[i:])
        if m:
            return m.group(1), i + len(m.group(0))
        m = re.match(r"[A-Za-z_][A-Za-z0-9_.\-]*", s[i:])
        if m:
            word = m.group(0)
            return (NULL if word in ("null", "None", "nil") else word), i + len(word)
    raise ParseError(f"unexpected character {c!r} in value")


def parse_object_body(s: str, lenient: bool = False) -> Dict[str, Any]:
    """Parse '{ key:value, ... }' (braces included)."""
    s = s.strip()
    if not (s.startswith("{") and s.endswith("}")):
        raise ParseError("object literal must be enclosed in braces")
    body = s[1:-1]
    out: Dict[str, Any] = {}
    i = 0
    while True:
        while i < len(body) and body[i].isspace():
            i += 1
        if i >= len(body):
            break
        m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", body[i:])
        if not m:
            raise ParseError("attribute name expected")
        key = m.group(0)
        i += len(key)
        while i < len(body) and body[i].isspace():
            i += 1
        if i >= len(body) or body[i] not in (":=" if lenient else ":"):
            raise ParseError("':' expected after attribute name")
        val, i = _parse_value(body, i + 1, lenient)
        if key in out:
            raise ParseError(f"duplicate attribute {key}")
        if val is not NULL:
            out[key] = val
        while i < len(body) and body[i].isspace():
            i += 1
        if i < len(body):
            if body[i] != ",":
                raise ParseError("',' expected between attributes")
            i += 1
    return out


def fmt_value(v: Any) -> str:
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(fmt_value(x) for x in v) + "]"
    return str(v)


def fmt_object(etype: str, attrs: Dict[str, Any]) -> str:
    keys = ["id"] + [k for k in attrs if k != "id"]
    return etype + "{ " + ", ".join(f"{k}:{fmt_value(attrs[k])}" for k in keys if k in attrs) + " }"


# ---------------------------------------------------------------- patches
_REF = r'([A-Za-z]+)\("([^"]*)"\)'
RE_HEADER = re.compile(r"^PATCH\s+v([0-9]+)\s*->\s*v([0-9]+)\s*$")
RE_USE = re.compile(r"^USE\s+PROFILE\s+([A-Za-z0-9_.]+@[0-9.]+)\s*$")
RE_ADD = re.compile(r"^(ADD|UPDATE)\s+([A-Za-z]+)\s*(\{.*\})\s*$")
RE_DEP = re.compile(r'^DEPRECATE\s+' + _REF + r'(?:\s+reason:\s*"((?:[^"\\]|\\.)*)")?\s*$')
RE_LINK = re.compile(r"^(LINK|UNLINK)\s+" + _REF + r"\s+([A-Za-z]+)\s+" + _REF + r"\s*$")


def parse_patch(text: str, lenient: bool = False) -> Patch:
    """Parse a patch.  `lenient` additionally accepts null literals (attribute absent),
    unquoted identifiers as string values and Markdown code fences around the patch."""
    lines = [ln.strip() for ln in text.strip().splitlines()]
    if lenient:
        lines = [ln for ln in lines if not ln.startswith("```")]
    lines = [ln[2:].strip() if ln.startswith("- ") else ln for ln in lines]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise ParseError("empty patch")
    m = RE_HEADER.match(lines[0])
    if not m:
        raise ParseError("missing or malformed PATCH header")
    base, target = int(m.group(1)), int(m.group(2))
    ops: List[Op] = []
    for ln in lines[1:]:
        if (m := RE_USE.match(ln)):
            ops.append(Op("USE", profile=m.group(1)))
        elif (m := RE_ADD.match(ln)):
            attrs = parse_object_body(m.group(3), lenient)
            ops.append(Op(m.group(1), etype=m.group(2), attrs=attrs, ident=attrs.get("id")))
        elif (m := RE_DEP.match(ln)):
            reason = m.group(3).replace('\\"', '"') if m.group(3) else None
            ops.append(Op("DEPRECATE", etype=m.group(1), ident=m.group(2), reason=reason))
        elif (m := RE_LINK.match(ln)):
            ops.append(Op(m.group(1), rel=m.group(4), src=(m.group(2), m.group(3)),
                          dst=(m.group(5), m.group(6))))
        else:
            raise ParseError(f"cannot parse operation: {ln[:60]}")
    return Patch(base, target, ops)


def fmt_op(op: Op) -> str:
    if op.kind == "USE":
        return f"USE PROFILE {op.profile}"
    if op.kind in ("ADD", "UPDATE"):
        return f"{op.kind} {fmt_object(op.etype, op.attrs)}"
    if op.kind == "DEPRECATE":
        r = f' reason:{fmt_value(op.reason)}' if op.reason else ""
        return f'DEPRECATE {op.etype}("{op.ident}"){r}'
    return f'{op.kind} {op.src[0]}("{op.src[1]}") {op.rel} {op.dst[0]}("{op.dst[1]}")'


def fmt_patch(p: Patch) -> str:
    return "\n".join([f"PATCH v{p.base} -> v{p.target}"] + [fmt_op(o) for o in p.ops])


# ---------------------------------------------------------------- scenarios
@dataclass
class Turn:
    number: int
    user: str
    patch_text: str


@dataclass
class Probe:
    question: str
    expected: List[str]     # all substrings must occur (case-insensitive)
    after_turn: int


@dataclass
class Scenario:
    name: str
    title: str
    profiles: List[str]
    turns: List[Turn]
    probes: List[Probe]


def parse_scenario(text: str, name: str) -> Scenario:
    title = name
    profiles: List[str] = []
    turns: List[Turn] = []
    probes: List[Probe] = []
    cur_user: Optional[str] = None
    cur_patch: List[str] = []
    cur_no = 0

    def flush():
        nonlocal cur_user, cur_patch
        if cur_user is not None:
            turns.append(Turn(cur_no, cur_user, "\n".join(cur_patch).strip()))
        cur_user, cur_patch = None, []

    for raw in text.splitlines():
        ln = raw.rstrip()
        if ln.startswith("TITLE:"):
            title = ln[6:].strip()
        elif ln.startswith("PROFILES:"):
            profiles = [p.strip() for p in ln[9:].split(",") if p.strip()]
        elif ln.startswith("### TURN"):
            flush()
            cur_no = int(ln.split()[2])
        elif ln.startswith("USER:"):
            cur_user = ln[5:].strip()
        elif ln.startswith("PROBE"):
            # PROBE <after_turn> | question | expected1 ; expected2
            _, rest = ln.split(" ", 1)
            after, q, exp = [x.strip() for x in rest.split(" | ")]
            probes.append(Probe(q, [e.strip() for e in exp.split(" ; ")], int(after)))
        elif cur_user is not None:
            if ln.strip():
                cur_patch.append(ln)
    flush()
    return Scenario(name, title, profiles, turns, probes)
