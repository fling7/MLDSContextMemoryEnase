"""Model-in-the-loop study harness (pre-specified protocol, Section 6 of the paper).

Runs the scenarios turn by turn against any OpenAI-compatible chat endpoint
(OpenAI, Azure OpenAI, vLLM, Ollama, LM Studio, ...) under five conditions and
records probe accuracy, memory integrity, self-check agreement and token usage.

  history        full conversation, no memory instructions
  nl_summary     running natural-language summary replaces the history
  adhoc_json     running free-form JSON memory replaces the history
  ctx_inwindow   ContextMLDS rule deck; patches stay in the conversation (prompt-only)
  ctx_gatekeeper ContextMLDS + external validator feedback (up to 2 repairs)

Examples
  python3 -m harness.run_llm_study --mock                        # offline pipeline test
  OPENAI_API_KEY=... python3 -m harness.run_llm_study --model gpt-4o-mini --runs 3
  OPENAI_BASE_URL=http://localhost:11434/v1 python3 -m harness.run_llm_study --model llama3.1:8b
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from contextmlds.engine import apply_patch, new_state, snapshot  # noqa: E402
from contextmlds.mldsi import deck  # noqa: E402
from contextmlds.notation import parse_scenario  # noqa: E402

CONDITIONS = ["history", "nl_summary", "adhoc_json", "ctx_inwindow", "ctx_gatekeeper"]

SYS_PLAIN = "You are an assistant helping a software team. Answer concisely."
SYS_SUMMARY = ("You are an assistant helping a software team. After answering, output an updated running "
               "summary of everything relevant so far inside <MEMORY>...</MEMORY>. Answer inside <ANSWER>.")
SYS_JSON = ("You are an assistant helping a software team. After answering, output an updated JSON object "
            "with everything relevant so far inside <MEMORY>...</MEMORY>. Answer inside <ANSWER>.")
PROBE_SUFFIX = "\n\nAnswer in one or two sentences, based on the conversation state."


MAX_TOKENS = int(os.environ.get("CTX_MAX_TOKENS", "4096"))
LAST_FINISH = {"reason": None}


def chat(messages, model, temperature, seed):
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": MAX_TOKENS}
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            u = d.get("usage", {})
            LAST_FINISH["reason"] = d["choices"][0].get("finish_reason")
            return d["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
        except Exception as e:  # pragma: no cover - network
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


class MockModel:
    """Returns gold patches and answers probes from the gold memory (pipeline test only)."""

    def __init__(self, scenario):
        self.sc = scenario
        self.turn = 0
        self.st = new_state([p for p in scenario.profiles if p != "ctx.core@1.0"])

    def __call__(self, messages, *_):
        last = messages[-1]["content"]
        if last.endswith(PROBE_SUFFIX):
            return snapshot(self.st, active_only=True), 0, 0
        t = self.sc.turns[self.turn]
        self.turn += 1
        self.st = apply_patch(self.st, t.patch_text, 4)[0]
        return (f"<PATCH>\n{t.patch_text}\n</PATCH>\n<SELF_CHECK>PASS</SELF_CHECK>\n"
                f"<ANSWER>ok</ANSWER>\n<MEMORY>{snapshot(self.st)}</MEMORY>"), 0, 0


def block(text, name):
    m = re.search(rf"<{name}>(.*?)</{name}>", text, re.S)
    return m.group(1).strip() if m else None


def kv_recall(model_state, gold_state):
    """Omission metric without probes: share of live (key, value) pairs of the gold memory
    that also occur live in the model's memory (exact match after case/space normalisation),
    and the share of gold values that occur under any key."""
    norm = lambda x: " ".join(str(x).lower().split())
    def pairs(st):
        return {(norm(e.attrs["key"]), norm(e.attrs["value"])) for e in st.elements.values()
                if st.mm.types[e.etype].keyed and st.live(e.id) and "key" in e.attrs}
    g, m = pairs(gold_state), pairs(model_state)
    if not g:
        return None, None
    return len(g & m) / len(g), len({v for _, v in g} & {v for _, v in m}) / len({v for _, v in g})


def score(answer, expected):
    return all(re.search(p, answer or "", re.I) for p in expected)


ALL_PROFILES = ["ctx.req@1.0", "ctx.sec@1.0"]


def run(sc, cond, call, log):
    profiles = [p for p in sc.profiles if p != "ctx.core@1.0"]
    ctx = cond.startswith("ctx")
    if ctx:
        profiles = ALL_PROFILES   # validator and rule deck use the same profiles
    sys_prompt = {"history": SYS_PLAIN, "nl_summary": SYS_SUMMARY, "adhoc_json": SYS_JSON}.get(cond)
    if ctx:
        sys_prompt = deck(ALL_PROFILES) + "\nThe memory starts empty at version v0."
    msgs = [{"role": "system", "content": sys_prompt}]
    memory = ""
    st = new_state(profiles)
    gold = new_state(profiles)
    out = {"turns": [], "probes": []}
    resync = ""          # gatekeeper note carried into the next user message after a final rejection
    for t in sc.turns:
        user = resync + t.user
        resync = ""
        if cond in ("nl_summary", "adhoc_json"):
            msgs = [{"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"<MEMORY>{memory}</MEMORY>\n\n{user}"}]
        else:
            msgs.append({"role": "user", "content": user})
        reply, pin, pout = call(msgs)
        rec = {"turn": t.number, "in": pin, "out": pout, "finish": [LAST_FINISH["reason"]]}
        if ctx:
            repairs = 0
            while True:
                patch = block(reply, "PATCH") or ""
                claimed = (block(reply, "SELF_CHECK") or "").upper().startswith("PASS")
                nst, vs, _ = apply_patch(st, patch, 4)
                adv = sorted({v.code for v in apply_patch(st, patch, 5)[1] if v.code.startswith("W")})
                rec.setdefault("attempts", []).append({"valid": not vs, "codes": sorted({v.code for v in vs}),
                                                       "advisory": adv, "self_check_pass": claimed})
                if not vs or cond == "ctx_inwindow" or repairs == 2:
                    break
                repairs += 1
                msgs.append({"role": "assistant", "content": reply})
                msgs.append({"role": "user", "content": "GATEKEEPER: patch rejected:\n" +
                             "\n".join(map(str, vs)) +
                             f"\nThe committed memory is at version v{st.version}. Emit a corrected patch."})
                reply, a, b = call(msgs)
                rec["in"] += a
                rec["out"] += b
                rec["finish"].append(LAST_FINISH["reason"])
            if not vs or cond == "ctx_inwindow":
                st = nst          # in-window variant commits whatever the model produced
            elif cond == "ctx_gatekeeper":
                # resynchronise the model with the committed state (prepended to the next user turn)
                resync = (f"GATEKEEPER: the last patch was rejected and not committed. The committed memory "
                          f"is at version v{st.version}:\n<MEMORY>\n{snapshot(st, active_only=True)}\n</MEMORY>\n\n")
            rec["valid"] = not vs
            gold = apply_patch(gold, t.patch_text, 4)[0]
            rec["kv_recall"], rec["value_recall"] = kv_recall(st, gold)
        else:
            memory = block(reply, "MEMORY") or memory
        if cond not in ("nl_summary", "adhoc_json"):
            msgs.append({"role": "assistant", "content": reply})
        out["turns"].append(rec)
        for pr in [p for p in sc.probes if p.after_turn == t.number]:
            pm = list(msgs) if cond not in ("nl_summary", "adhoc_json") else \
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"<MEMORY>{memory}</MEMORY>"}]
            pm.append({"role": "user", "content": pr.question + PROBE_SUFFIX})
            ans, _, _ = call(pm)
            out["probes"].append({"after": pr.after_turn, "q": pr.question, "answer": ans,
                                  "correct": score(ans, pr.expected)})
    log.write(json.dumps({"scenario": sc.name, "condition": cond, **out}) + "\n")
    log.flush()
    acc = sum(p["correct"] for p in out["probes"]) / max(1, len(out["probes"]))
    integ = None
    if ctx:
        integ = sum(r["valid"] for r in out["turns"]) / len(out["turns"])
    return acc, integ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "llm_study.jsonl"))
    a = ap.parse_args()
    scs = [parse_scenario(f.read_text(), f.stem) for f in sorted((ROOT / "scenarios").glob("*.ctx"))]
    with open(a.out, "w") as log:
        for sc in scs:
            for cond in a.conditions.split(","):
                for run_i in range(1 if a.mock else a.runs):
                    call = MockModel(sc) if a.mock else \
                        (lambda m, _r=run_i: chat(m, a.model, a.temperature, 1000 + _r))
                    acc, integ = run(sc, cond, call, log)
                    print(f"{sc.name:18s} {cond:15s} run={run_i} probe_acc={acc:.2f} integrity={integ}")


if __name__ == "__main__":
    main()
