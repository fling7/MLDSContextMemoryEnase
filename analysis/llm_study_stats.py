"""Statistics of the model-in-the-loop study reported in the paper (Table 6, RQ5).

Usage: python3 -m analysis.llm_study_stats <unpacked v3 study folder>
Reads results/llm_study.jsonl and results/summary.json; recomputes probe accuracy with the
scenario oracles, patch validity, repair success, self-check FAIL recall by violation level,
and exact McNemar tests over paired probe answers."""
import collections, json, math, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from contextmlds.notation import parse_scenario  # noqa: E402

CONDS = ["history", "nl_summary", "adhoc_json", "ctx_inwindow", "ctx_gatekeeper"]
LVL = {"P": 1, "S": 1, "R": 2, "L": 3, "K": 4}


def mcnemar(a, b):
    b01 = sum(1 for k in a if a[k] and not b[k])
    b10 = sum(1 for k in a if b[k] and not a[k])
    n = b01 + b10
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n)
    return b01, b10, p


def main(study: Path):
    sc = {f.stem: parse_scenario(f.read_text(), f.stem) for f in (ROOT / "scenarios").glob("*.ctx")}
    rows = [json.loads(l) for l in open(study / "results" / "llm_study.jsonl")]
    summ = {(c["model"], c["condition"]): c for c in json.load(open(study / "results" / "summary.json"))["conditions"]}
    vec = {}
    for m in sorted({r["model"] for r in rows}):
        print(f"== {m}")
        for c in CONDS:
            rs = [r for r in rows if r["model"] == m and r["condition"] == c]
            v = {}
            for r in rs:
                for pr, rec in zip(sc[r["scenario"]].probes, r["probes"]):
                    v[(r["scenario"], r["seed"], pr.after_turn, pr.question)] = \
                        all(re.search(p, rec["answer"] or "", re.I) for p in pr.expected)
            vec[(m, c)] = v
            line = f"{c:15s} probes {sum(v.values())}/{len(v)} = {sum(v.values()) / len(v):.1%}"
            if c.startswith("ctx"):
                turns = [t for r in rs for t in r["turns"]]
                atts = [a for t in turns for a in t["attempts"]]
                inv = [a for a in atts if not a["valid"]]
                first_inv = [t for t in turns if not t["attempts"][0]["valid"]]
                low = [a for a in inv if max(LVL[x[0]] for x in a["codes"]) <= 2]
                high = [a for a in inv if max(LVL[x[0]] for x in a["codes"]) >= 3]
                rate = lambda xs: f"{sum(not a['self_check_pass'] for a in xs) / len(xs):.0%}" if xs else "n/a"
                line += (f" | valid first {sum(t['attempts'][0]['valid'] for t in turns) / len(turns):.0%}"
                         f" final {sum(t['valid'] for t in turns) / len(turns):.0%}"
                         f" | repair success {sum(t['valid'] for t in first_inv) / len(first_inv) if first_inv else 0:.0%}"
                         f" | FAIL recall all {rate(inv)} V1/V2 {rate(low)} V3/V4 {rate(high)}")
            s = summ[(m, c)]
            line += f" | in {s['total_input_tokens'] / 1e6:.2f}M out {s['total_output_tokens'] / 1e3:.0f}k"
            print(line)
        for c in ["ctx_inwindow", "ctx_gatekeeper"]:
            for b in ["history", "nl_summary", "adhoc_json"]:
                x, y, p = mcnemar(vec[(m, c)], vec[(m, b)])
                print(f"   McNemar {c} vs {b}: ctx-only correct {x}, baseline-only correct {y}, p = {p:.4f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
