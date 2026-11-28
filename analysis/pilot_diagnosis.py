"""Post-hoc diagnosis of the pilot study (gpt-4o-mini, protocol 1.0).

Usage: python3 -m analysis.pilot_diagnosis <unpacked pilot folder>

Both analyses are exact counterfactuals on the logged outputs:
  * ctx_inwindow patches are re-validated with the v3 grammar (the model received no validator
    feedback in this condition, so its outputs do not depend on the validator);
  * all probe answers are re-scored with the corrected oracles (scoring never feeds back).
They diagnose the pilot; they are not results of the revised protocol."""
import collections, glob, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from contextmlds.engine import apply_patch, new_state  # noqa: E402
from contextmlds.notation import parse_scenario  # noqa: E402


def block(t, n):
    m = re.search(rf"<{n}>(.*?)</{n}>", t, re.S)
    return m.group(1).strip() if m else None


def main(pilot: Path):
    sc = {f.stem: parse_scenario(f.read_text(), f.stem) for f in (ROOT / "scenarios").glob("*.ctx")}
    tot = val = agree = fp = 0
    codes = collections.Counter()
    for f in sorted(glob.glob(str(pilot / "logs" / "transcripts" / "*__ctx_inwindow__*.jsonl"))):
        st = new_state(["ctx.req@1.0", "ctx.sec@1.0"])
        for d in (json.loads(l) for l in open(f)):
            if d["kind"] != "turn":
                continue
            r = d["response"] or ""
            st2, vs, _ = apply_patch(st, block(r, "PATCH") or "", 4)
            ok = not vs
            claimed = (block(r, "SELF_CHECK") or "").upper().startswith("PASS")
            tot += 1; val += ok; agree += claimed == ok; fp += claimed and not ok
            codes.update({v.code for v in vs})
            st = st2
    print(f"ctx_inwindow re-validated with v3 grammar: {val}/{tot} = {val / tot:.1%} valid, "
          f"self-check agreement {agree / tot:.1%}, false PASS {fp}; remaining codes {dict(codes.most_common())}")
    rows = [json.loads(l) for l in open(pilot / "results" / "llm_study.jsonl")]
    old, new, n = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        for pr, rec in zip(sc[r["scenario"]].probes, r["probes"]):
            assert pr.question == rec["q"]
            new[r["condition"]] += all(re.search(p, rec["answer"] or "", re.I) for p in pr.expected)
            old[r["condition"]] += rec["correct"]
            n[r["condition"]] += 1
    for c in n:
        print(f"{c:15s} probes: original oracle {old[c]}/{n[c]} = {old[c] / n[c]:.1%}, corrected {new[c]}/{n[c]} = {new[c] / n[c]:.1%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
