"""Run all deterministic experiments of the paper (RQ1-RQ4).

Usage:  TIKTOKEN_CACHE_DIR=... python3 -m experiments.run_all
Writes JSON results to results/ and LaTeX/pgfplots fragments to results/tex/.
"""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from contextmlds.engine import (CATALOGUE, Violation, apply_patch, new_state, replay,
                                self_check_report, snapshot)
from contextmlds.metamodel import refine_core_1_1
from contextmlds.mldsi import deck
from contextmlds.mutations import OPERATORS
from contextmlds.notation import parse_patch, parse_scenario
from experiments.generator import Gen

RES = ROOT / "results"
TEX = RES / "tex"
RES.mkdir(exist_ok=True)
TEX.mkdir(exist_ok=True)

ENC = {n: tiktoken.get_encoding(n) for n in ("o200k_base", "cl100k_base")}


def tok(s: str, enc: str = "o200k_base") -> int:
    return len(ENC[enc].encode(s))


def load_scenarios():
    out = []
    for f in sorted((ROOT / "scenarios").glob("*.ctx")):
        out.append(parse_scenario(f.read_text(), f.stem))
    return out


# ------------------------------------------------------------------ RQ1
def rq1_characteristics(scs):
    rows = []
    for sc in scs:
        res = replay(sc)
        fp = sum(len(vs) for _, vs in res)
        warn = replay(sc, level=5)
        gold_warnings = [str(v) for _, vs in warn for v in vs if v.code.startswith("W")]
        new_keys = 0
        seen_keys = set()
        for t in sc.turns:
            for o in parse_patch(t.patch_text).ops:
                if o.kind == "ADD" and isinstance(o.attrs.get("key"), str) and o.attrs["key"] not in seen_keys:
                    new_keys += 1
                    seen_keys.add(o.attrs["key"])
        st = res[-1][0]
        ops = Counter()
        for t in sc.turns:
            for o in parse_patch(t.patch_text).ops:
                ops[o.kind if o.kind != "LINK" else f"LINK:{o.rel}"] += 1
        types = Counter(e.etype for e in st.elements.values())
        live = sum(1 for e in st.elements.values() if st.live(e.id))
        rows.append({
            "scenario": sc.name, "title": sc.title, "turns": len(sc.turns), "probes": len(sc.probes),
            "operations": sum(ops.values()), "ops": dict(ops), "elements": len(st.elements),
            "live_elements": live, "links": len(st.links), "types": dict(types),
            "supersessions": ops.get("LINK:supersedes", 0), "contradictions": ops.get("LINK:contradicts", 0),
            "deprecations": ops.get("DEPRECATE", 0), "gold_violations": fp,
            "gold_warnings": gold_warnings, "distinct_keys": new_keys,
            "profiles": st.mm.profiles,
            "user_tokens": sum(tok(t.user) for t in sc.turns),
        })
    return rows


# ------------------------------------------------------------------ RQ2
def rq2_tokens(scs):
    check = tok(self_check_report([]))
    per = {}
    for sc in scs:
        res = replay(sc)
        series = []
        for t, (st, _) in zip(sc.turns, res):
            series.append({
                "turn": t.number, "user": tok(t.user), "patch": tok(t.patch_text),
                "patch_cl100k": tok(t.patch_text, "cl100k_base"),
                "snapshot": tok(snapshot(st)), "snapshot_cl100k": tok(snapshot(st), "cl100k_base"),
                "snapshot_active": tok(snapshot(st, active_only=True))})
        sum_patch = sum(s["patch"] for s in series) + check * len(series)
        sum_snap = sum(s["snapshot"] for s in series) + check * len(series)
        per[sc.name] = {
            "series": series, "check_tokens": check,
            "final_snapshot": series[-1]["snapshot"], "final_snapshot_active": series[-1]["snapshot_active"],
            "mean_patch": statistics.mean(s["patch"] for s in series),
            "median_patch_ratio": statistics.median(s["patch"] / s["snapshot"] for s in series[1:]),
            "final_patch_ratio": series[-1]["patch"] / series[-1]["snapshot"] if series[-1]["patch"] else 0,
            "cum_patch": sum_patch, "cum_snapshot": sum_snap, "saving": 1 - sum_patch / sum_snap,
            "cum_user": sum(s["user"] for s in series),
            "cl100k_vs_o200k_snapshot": series[-1]["snapshot_cl100k"] / series[-1]["snapshot"],
        }
    return per


def rq2_scaling(scs, turns=200, seeds=(1, 2, 3, 4, 5)):
    texts, values = [], []
    for sc in scs:
        st = replay(sc)[-1][0]
        for e in st.elements.values():
            for k in ("text", "rationale", "definition"):
                if k in e.attrs:
                    texts.append(e.attrs[k])
            if "value" in e.attrs:
                values.append(e.attrs["value"])
    check = tok(self_check_report([]))
    runs = []
    for seed in seeds:
        g = Gen(texts, values, seed=seed)
        cum_p = cum_s = 0
        rows = []
        last_ckpt_active = 0
        since_ckpt = 0
        for t, txt, st in g.run(turns):
            p, s = tok(txt), tok(snapshot(st))
            cum_p += p + check
            cum_s += s + check
            since_ckpt += p + check
            if t % 20 == 0:
                last_ckpt_active = tok(snapshot(st, active_only=True))
                since_ckpt = 0
            rows.append({"turn": t, "patch": p, "snapshot": s, "cum_patch": cum_p, "cum_snapshot": cum_s,
                         "ckpt_context": last_ckpt_active + since_ckpt,
                         "elements": len(st.elements)})
        runs.append(rows)
    # aggregate (mean over seeds)
    agg = []
    for i in range(turns):
        agg.append({k: statistics.mean(r[i][k] for r in runs) for k in runs[0][0]})
    return {"turns": turns, "seeds": list(seeds), "mean": agg,
            "final": {k: agg[-1][k] for k in agg[-1]},
            "final_minmax": {k: (min(r[-1][k] for r in runs), max(r[-1][k] for r in runs))
                             for k in ("cum_patch", "cum_snapshot", "snapshot")}}


# ------------------------------------------------------------------ RQ3
def _first_violation(level, start_state, patches):
    st = start_state
    for i, p in enumerate(patches, 1):
        st, vs, _ = apply_patch(st, p, level)
        if vs:
            return i, vs
    return None, []


def rq3_mutation(scs, per_turn=3):
    records = []
    for sc in scs:
        gold = [t.patch_text for t in sc.turns]
        states = [new_state([p for p in sc.profiles if p != "ctx.core@1.0"])]
        for p in gold:
            states.append(apply_patch(states[-1], p, 4)[0])
        for ti, gp in enumerate(gold):
            pre = states[ti]
            parsed = parse_patch(gp)
            gold_w = {str(v) for v in apply_patch(pre, gp, 5)[1]}   # advisory warnings of the gold patch
            for code, (name, fn) in OPERATORS.items():
                seen = set()
                for k in range(per_turn):
                    rng = random.Random(zlib.crc32(f"{sc.name}|{ti}|{code}|{k}".encode()))
                    for txt, sub in fn(parsed, pre, rng):
                        if txt in seen or txt.strip() == gp.strip():
                            continue
                        seen.add(txt)
                        rec = {"scenario": sc.name, "turn": ti + 1, "class": code, "name": name,
                               "subtype": sub, "detected": {}, "latency": {}, "codes": {}}
                        for level in (1, 2, 3, 4, 5):
                            mst, vs, _ = apply_patch(pre, txt, level)
                            if level == 5:      # count only findings that the gold patch does not raise itself
                                vs = [v for v in vs if str(v) not in gold_w]
                                rec["detected"][5] = bool(vs)
                                rec["latency"][5] = 0 if vs else None
                                rec["codes"][5] = sorted({v.code for v in vs})
                                continue
                            if vs:
                                rec["detected"][level] = True
                                rec["latency"][level] = 0
                                rec["codes"][level] = sorted({v.code for v in vs})
                            else:
                                rec["detected"][level] = False
                                lat, lvs = _first_violation(level, mst, gold[ti + 1:])
                                rec["latency"][level] = lat
                                rec["codes"][level] = sorted({v.code for v in lvs})
                        records.append(rec)
    # aggregate
    by = defaultdict(list)
    for r in records:
        by[r["class"]].append(r)
    table = []
    for code in OPERATORS:
        rs = by.get(code, [])
        if not rs:
            continue
        row = {"class": code, "name": OPERATORS[code][0], "n": len(rs)}
        for level in (1, 2, 3, 4, 5):
            row[f"V{level}"] = sum(r["detected"][level] for r in rs) / len(rs)
        row["eventual_V4"] = sum(r["latency"][4] is not None for r in rs) / len(rs)
        lats = [r["latency"][4] for r in rs if r["latency"][4]]
        row["median_delay_V4"] = statistics.median(lats) if lats else None
        row["codes_V4"] = dict(Counter(c for r in rs for c in r["codes"][4]))
        row["subtypes"] = dict(Counter(r["subtype"] for r in rs))
        row["subtype_V4"] = {s: sum(r["detected"][4] for r in rs if r["subtype"] == s) /
                             max(1, sum(1 for r in rs if r["subtype"] == s)) for s in row["subtypes"]}
        table.append(row)
    overall = {f"V{l}": sum(r["detected"][l] for r in records) / len(records) for l in (1, 2, 3, 4, 5)}
    macro = {f"V{l}": statistics.mean(row[f"V{l}"] for row in table) for l in (1, 2, 3, 4, 5)}
    overall["eventual_V4"] = sum(r["latency"][4] is not None for r in records) / len(records)
    return {"n": len(records), "table": table, "overall": overall, "macro": macro}, records


# ------------------------------------------------------------------ RQ4
def rq4_evolution(scs):
    out = {}
    # (a) conservative extension: replay every scenario with all profiles active from the start
    ext = {}
    for sc in scs:
        st = new_state(["ctx.req@1.0", "ctx.sec@1.0"])
        n = 0
        for t in sc.turns:
            st, vs, _ = apply_patch(st, t.patch_text, 4)
            n += len(vs)
        ext[sc.name] = n
    out["extension_violations"] = ext
    # (b) refinement ctx.core@1.1 makes Decision.owner mandatory -> migration set
    from contextmlds.metamodel import Attr
    mig = {}
    for sc in scs:
        st = replay(sc)[-1][0]
        decisions = [e for e in st.elements.values() if e.etype == "Decision"]
        st.mm.types["Decision"].attrs["owner"] = Attr("owner", "str", True)
        missing = [e.id for e in decisions if "owner" not in e.attrs]
        live_missing = [d for d in missing if st.live(d)]
        mig_patch = "\n".join([f"PATCH v{st.version} -> v{st.version + 1}"] +
                              [f'UPDATE Decision{{ id:"{d}", owner:"product-owner" }}' for d in live_missing])
        mst, vs, _ = apply_patch(st, mig_patch, 4)
        # after migration, live decisions satisfy the refined schema
        still = [e.id for e in mst.elements.values() if e.etype == "Decision" and mst.live(e.id)
                 and "owner" not in e.attrs]
        mig[sc.name] = {"decisions": len(decisions), "missing_owner": len(missing),
                        "live_missing": len(live_missing), "migration_patch_tokens": tok(mig_patch),
                        "snapshot_tokens": tok(snapshot(st)), "violations_after": len(vs) + len(still)}
    out["refinement"] = mig
    # (c) rule-deck sizes per profile configuration
    decks = {}
    for name, ps in {"core": [], "core+req": ["ctx.req@1.0"], "core+sec": ["ctx.sec@1.0"],
                     "core+req+sec": ["ctx.req@1.0", "ctx.sec@1.0"]}.items():
        decks[name] = {"with_protocol": tok(deck(ps)), "types_only": tok(deck(ps, False)),
                       "cl100k_with_protocol": tok(deck(ps), "cl100k_base")}
    out["decks"] = decks
    return out


# ------------------------------------------------------------------ main
def main():
    scs = load_scenarios()
    r1 = rq1_characteristics(scs)
    r2 = rq2_tokens(scs)
    r2s = rq2_scaling(scs)
    r3, recs = rq3_mutation(scs)
    r4 = rq4_evolution(scs)
    (RES / "rq1_scenarios.json").write_text(json.dumps(r1, indent=1))
    (RES / "rq2_tokens.json").write_text(json.dumps(r2, indent=1))
    (RES / "rq2_scaling.json").write_text(json.dumps(r2s, indent=1))
    (RES / "rq3_mutation.json").write_text(json.dumps(r3, indent=1))
    (RES / "rq3_mutants.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    (RES / "rq4_evolution.json").write_text(json.dumps(r4, indent=1))
    # pgfplots data
    with open(TEX / "scaling.dat", "w") as f:
        f.write("turn cumpatch cumsnap snap ckpt\n")
        for row in r2s["mean"]:
            if int(row["turn"]) % 5 == 0 or row["turn"] == 1:
                f.write(f'{int(row["turn"])} {row["cum_patch"]/1000:.2f} {row["cum_snapshot"]/1000:.2f} '
                        f'{row["snapshot"]/1000:.3f} {row["ckpt_context"]/1000:.3f}\n')
    for sc in scs:
        with open(TEX / f"tokens_{sc.name}.dat", "w") as f:
            f.write("turn patch snapshot active\n")
            for s in r2[sc.name]["series"]:
                f.write(f'{s["turn"]} {s["patch"]} {s["snapshot"]} {s["snapshot_active"]}\n')
    print(json.dumps({"rq1": [{k: v for k, v in r.items() if k not in ("ops", "types")} for r in r1],
                      "rq2": {k: {kk: vv for kk, vv in v.items() if kk != "series"} for k, v in r2.items()},
                      "rq2_scaling_final": r2s["final"], "rq2_minmax": r2s["final_minmax"],
                      "rq3_overall": r3["overall"], "rq3_macro": r3["macro"], "rq3_n": r3["n"],
                      "rq4": r4}, indent=1))
    for row in r3["table"]:
        print(row["class"], row["name"], row["n"], *(f'{row[f"V{l}"]:.2f}' for l in (1, 2, 3, 4)),
              f'ev={row["eventual_V4"]:.2f}', row["median_delay_V4"], row["subtype_V4"])


if __name__ == "__main__":
    main()
