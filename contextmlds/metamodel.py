"""ContextMLDS M2 meta-model: element types, attributes, lifecycles, relations.

The meta-model is organised in MMLDSI-style modules ("profiles").  A profile
contributes element types, relation signatures and key-consistency rules.
Profiles compose by *extension* (new types / relations) and *refinement*
(tightening attribute multiplicities); see `refine()`.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class Attr:
    name: str
    kind: str                      # 'str' | 'int' | 'enum' | 'ref' | 'reflist' | 'strlist'
    required: bool = False
    enum: Tuple[str, ...] = ()
    targets: Tuple[str, ...] = ()  # admissible target element types for refs
    min_items: int = 0


@dataclass
class ElementType:
    name: str
    prefix: str
    attrs: Dict[str, Attr]
    initial_states: Tuple[str, ...]
    transitions: Dict[str, Tuple[str, ...]]   # state -> admissible next states
    terminal_state: str                       # state set by DEPRECATE
    frozen_in: Tuple[str, ...] = ()           # states in which `frozen_attrs` are immutable
    frozen_attrs: Tuple[str, ...] = ()
    inactive_states: Tuple[str, ...] = ()     # states that must not be depended upon
    keyed: bool = False                       # participates in key-consistency checks

    @property
    def id_pattern(self) -> re.Pattern:
        return re.compile(rf"^{self.prefix}[0-9]+$")


@dataclass
class Relation:
    name: str
    sources: Tuple[str, ...]
    targets: Tuple[str, ...]
    irreflexive: bool = True


@dataclass
class MetaModel:
    types: Dict[str, ElementType] = field(default_factory=dict)
    relations: Dict[str, Relation] = field(default_factory=dict)
    profiles: List[str] = field(default_factory=list)

    def type_of_id(self, ident: str) -> Optional[str]:
        for t in self.types.values():
            if t.id_pattern.match(ident):
                return t.name
        return None

    def copy(self) -> "MetaModel":
        return copy.deepcopy(self)


def _status(enum_values: Tuple[str, ...]) -> Attr:
    # optional in the concrete syntax: ADD without status starts in the type's first initial state
    return Attr("status", "enum", required=False, enum=enum_values)


CONF = ("low", "medium", "high")


def core_profile() -> MetaModel:
    """ctx.core@1.0 -- domain-independent context memory concepts."""
    T: Dict[str, ElementType] = {}
    T["Source"] = ElementType(
        "Source", "S",
        {
            "id": Attr("id", "str", True),
            "kind": Attr("kind", "enum", True,
                         enum=("user_statement", "document", "tool_output", "model_inference")),
            "title": Attr("title", "str", True),
            "ref": Attr("ref", "str"),
            "trust": Attr("trust", "enum", True, enum=CONF),
            "turn": Attr("turn", "int", True),
            "status": _status(("active", "retracted")),
        },
        initial_states=("active",),
        transitions={"active": ("retracted",), "retracted": ()},
        terminal_state="retracted", inactive_states=("retracted",))
    T["Concept"] = ElementType(
        "Concept", "T",
        {
            "id": Attr("id", "str", True),
            "term": Attr("term", "str", True),
            "definition": Attr("definition", "str", True),
            "status": _status(("active", "deprecated")),
        },
        initial_states=("active",),
        transitions={"active": ("deprecated",), "deprecated": ()},
        terminal_state="deprecated", inactive_states=("deprecated",))
    T["Claim"] = ElementType(
        "Claim", "C",
        {
            "id": Attr("id", "str", True),
            "key": Attr("key", "str", True),
            "value": Attr("value", "str", True),
            "text": Attr("text", "str", True),
            "confidence": Attr("confidence", "enum", True, enum=CONF),
            "supportedBy": Attr("supportedBy", "reflist", True, targets=("Source",), min_items=1),
            "status": _status(("active", "contested", "deprecated")),
        },
        initial_states=("active", "contested"),
        transitions={"active": ("contested", "deprecated"),
                     "contested": ("active", "deprecated"),
                     "deprecated": ()},
        terminal_state="deprecated", inactive_states=("deprecated",), keyed=True)
    T["Decision"] = ElementType(
        "Decision", "D",
        {
            "id": Attr("id", "str", True),
            "key": Attr("key", "str", True),
            "value": Attr("value", "str", True),
            "rationale": Attr("rationale", "str", True),
            "alternatives": Attr("alternatives", "strlist"),
            "basedOn": Attr("basedOn", "reflist", True,
                            targets=("Claim", "Constraint", "Source", "Requirement", "Threat"),
                            min_items=1),
            "status": _status(("proposed", "confirmed", "superseded", "rejected")),
        },
        initial_states=("proposed", "confirmed"),
        transitions={"proposed": ("confirmed", "rejected", "superseded"),
                     "confirmed": ("superseded",),
                     "superseded": (), "rejected": ()},
        terminal_state="superseded",
        frozen_in=("confirmed",), frozen_attrs=("key", "value", "rationale"),
        inactive_states=("superseded", "rejected"), keyed=True)
    T["Constraint"] = ElementType(
        "Constraint", "K",
        {
            "id": Attr("id", "str", True),
            "key": Attr("key", "str", True),
            "value": Attr("value", "str", True),
            "text": Attr("text", "str", True),
            "strength": Attr("strength", "enum", True, enum=("hard", "soft")),
            "source": Attr("source", "ref", True, targets=("Source",)),
            "status": _status(("active", "deprecated")),
        },
        initial_states=("active",),
        transitions={"active": ("deprecated",), "deprecated": ()},
        terminal_state="deprecated", inactive_states=("deprecated",), keyed=True)
    T["OpenQuestion"] = ElementType(
        "OpenQuestion", "Q",
        {
            "id": Attr("id", "str", True),
            "text": Attr("text", "str", True),
            "resolvedBy": Attr("resolvedBy", "ref", targets=("Decision", "Claim", "Constraint")),
            "status": _status(("open", "resolved", "dropped")),
        },
        initial_states=("open",),
        transitions={"open": ("resolved", "dropped"), "resolved": (), "dropped": ()},
        terminal_state="dropped", inactive_states=("dropped",))
    T["Goal"] = ElementType(
        "Goal", "G",
        {
            "id": Attr("id", "str", True),
            "text": Attr("text", "str", True),
            "status": _status(("active", "achieved", "dropped")),
        },
        initial_states=("active",),
        transitions={"active": ("achieved", "dropped"), "achieved": (), "dropped": ()},
        terminal_state="dropped", inactive_states=("dropped",))

    R = {
        "supports": Relation("supports", ("Claim", "Source"), ("Claim", "Decision", "Goal", "Requirement")),
        "contradicts": Relation("contradicts", ("Claim",), ("Claim",)),
        "refines": Relation("refines", ("Claim", "Constraint", "Decision", "Requirement"),
                            ("Claim", "Constraint", "Decision", "Requirement")),
        "supersedes": Relation("supersedes", ("Decision", "Claim", "Requirement"),
                               ("Decision", "Claim", "Requirement")),
        "derivedFrom": Relation("derivedFrom", ("Claim", "Requirement"), ("Claim", "Source", "Goal")),
        "addresses": Relation("addresses", ("Decision", "Claim"), ("OpenQuestion", "Goal")),
        "uses": Relation("uses", ("Claim", "Decision", "Constraint", "Requirement"), ("Concept",)),
    }
    return MetaModel(types=T, relations=R, profiles=["ctx.core@1.0"])


def add_req_profile(mm: MetaModel) -> None:
    """ctx.req@1.0 -- requirements engineering extension (conservative extension)."""
    mm.types["Requirement"] = ElementType(
        "Requirement", "REQ",
        {
            "id": Attr("id", "str", True),
            "text": Attr("text", "str", True),
            "priority": Attr("priority", "enum", True, enum=("must", "should", "could")),
            "derivedFrom": Attr("derivedFrom", "reflist", True,
                                targets=("Source", "Claim", "Goal"), min_items=1),
            "status": _status(("proposed", "accepted", "deprecated")),
        },
        initial_states=("proposed", "accepted"),
        transitions={"proposed": ("accepted", "deprecated"),
                     "accepted": ("deprecated",), "deprecated": ()},
        terminal_state="deprecated",
        frozen_in=("accepted",), frozen_attrs=("text",),
        inactive_states=("deprecated",))
    mm.relations["satisfies"] = Relation("satisfies", ("Decision",), ("Requirement",))
    mm.profiles.append("ctx.req@1.0")


def add_sec_profile(mm: MetaModel) -> None:
    """ctx.sec@1.0 -- security analysis extension (TARA-style)."""
    mm.types["Asset"] = ElementType(
        "Asset", "A",
        {
            "id": Attr("id", "str", True),
            "name": Attr("name", "str", True),
            "property": Attr("property", "enum", True,
                             enum=("confidentiality", "integrity", "availability")),
            "status": _status(("active", "deprecated")),
        },
        initial_states=("active",),
        transitions={"active": ("deprecated",), "deprecated": ()},
        terminal_state="deprecated", inactive_states=("deprecated",))
    mm.types["Threat"] = ElementType(
        "Threat", "TH",
        {
            "id": Attr("id", "str", True),
            "text": Attr("text", "str", True),
            "targets": Attr("targets", "reflist", True, targets=("Asset",), min_items=1),
            "feasibility": Attr("feasibility", "enum", True,
                                enum=("very_low", "low", "medium", "high")),
            "basedOn": Attr("basedOn", "reflist", True, targets=("Source", "Claim"), min_items=1),
            "status": _status(("open", "mitigated", "accepted", "deprecated")),
        },
        initial_states=("open",),
        transitions={"open": ("mitigated", "accepted", "deprecated"),
                     "mitigated": ("open", "deprecated"),
                     "accepted": ("open", "deprecated"), "deprecated": ()},
        terminal_state="deprecated", inactive_states=("deprecated",))
    mm.types["Control"] = ElementType(
        "Control", "CT",
        {
            "id": Attr("id", "str", True),
            "text": Attr("text", "str", True),
            "mitigates": Attr("mitigates", "reflist", True, targets=("Threat",), min_items=1),
            "status": _status(("proposed", "implemented", "rejected", "deprecated")),
        },
        initial_states=("proposed",),
        transitions={"proposed": ("implemented", "rejected"),
                     "implemented": ("deprecated",), "rejected": (), "deprecated": ()},
        terminal_state="deprecated", inactive_states=("rejected", "deprecated"))
    mm.profiles.append("ctx.sec@1.0")


PROFILE_LOADERS = {
    "ctx.req@1.0": add_req_profile,
    "ctx.sec@1.0": add_sec_profile,
}


def refine_core_1_1(mm: MetaModel) -> None:
    """ctx.core@1.1 -- a *refinement*: decisions must record >=1 alternative,
    and confirmed decisions must not rest on low-confidence claims only.
    Used in RQ4 to compute migration sets."""
    d = mm.types["Decision"]
    d.attrs["alternatives"] = Attr("alternatives", "strlist", True, min_items=1)
    mm.profiles = [p if not p.startswith("ctx.core@") else "ctx.core@1.1" for p in mm.profiles]
