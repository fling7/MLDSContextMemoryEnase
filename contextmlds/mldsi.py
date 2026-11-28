"""Render the ContextMLDS meta-model as MLDSI rule decks (prompt text).

The rule deck is generated from the same meta-model that the reference
validator uses, so prompt contract and checker cannot drift apart.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from .engine import ADVISORY, CATALOGUE, LEVEL_OF
from .metamodel import MetaModel, core_profile, PROFILE_LOADERS

PROTOCOL = (Path(__file__).resolve().parent.parent / "mldsi" / "protocol.mldsi")


def _attr_line(a) -> str:
    if a.kind == "enum":
        t = "enum{" + ", ".join(a.enum) + "}"
    elif a.kind == "ref":
        t = "ref<" + "|".join(a.targets) + ">"
    elif a.kind == "reflist":
        t = "ref<" + "|".join(a.targets) + f">[{a.min_items}..*]"
    elif a.kind == "strlist":
        t = f"string[{a.min_items}..*]"
    else:
        t = {"str": "string", "int": "int"}[a.kind]
    return f"  {a.name}: {t}{'' if a.required else '?'}"


def render_types(mm: MetaModel, names: List[str]) -> str:
    out = []
    for n in names:
        et = mm.types[n]
        out.append(f"object {n} [id {et.prefix}<n>] {{")
        for a in et.attrs.values():
            if a.name == "id":
                continue
            line = _attr_line(a)
            if a.name == "status":
                line = line.rstrip("?") + f" = {et.initial_states[0]}"
            out.append(line)
        trans = "; ".join(f"{s} -> {', '.join(t)}" for s, t in et.transitions.items() if t)
        out.append(f"  lifecycle: start {'|'.join(et.initial_states)}; {trans}; DEPRECATE sets {et.terminal_state}")
        if et.frozen_attrs:
            out.append(f"  frozen while {'|'.join(et.frozen_in)}: {', '.join(et.frozen_attrs)}")
        out.append("}")
    return "\n".join(out)


def render_relations(mm: MetaModel, names: List[str]) -> str:
    return "\n".join(
        f"relation {r}: {'|'.join(mm.relations[r].sources)} -> {'|'.join(mm.relations[r].targets)}"
        for r in names)


def render_invariants() -> str:
    return "\n".join([f"  {c} {d}" for c, d in CATALOGUE.items()] +
                     ["advisory (non-blocking):"] + [f"  {c} {d}" for c, d in ADVISORY.items()])


def deck(profiles: List[str], with_protocol: bool = True) -> str:
    """Return the rule deck for the given active profiles."""
    mm = core_profile()
    core_types = list(mm.types)
    core_rels = list(mm.relations)
    parts = [f"MLDSI ctx.core@1.0  (ContextMLDS core meta-language)",
             render_types(mm, core_types), render_relations(mm, core_rels),
             "invariants:", render_invariants()]
    for p in profiles:
        if p.startswith("ctx.core@"):
            continue
        before_t, before_r = set(mm.types), set(mm.relations)
        PROFILE_LOADERS[p](mm)
        new_t = [t for t in mm.types if t not in before_t]
        new_r = [r for r in mm.relations if r not in before_r]
        parts.append(f"MLDSI {p}  (extends ctx.core@1.0)")
        parts.append(render_types(mm, new_t))
        if new_r:
            parts.append(render_relations(mm, new_r))
    if with_protocol:
        parts.insert(0, PROTOCOL.read_text().strip())
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    import sys
    print(deck(sys.argv[1:] or []))
