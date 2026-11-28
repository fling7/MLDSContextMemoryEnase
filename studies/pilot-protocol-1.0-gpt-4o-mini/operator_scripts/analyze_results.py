"""Verify every recorded run by replaying its real responses through the harness."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

from harness import run_llm_study as harness

ROOT = Path(__file__).resolve().parent


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    results = read_jsonl(ROOT / "results/llm_study.jsonl")
    assert len(results) == 45
    expected = {(scenario, condition, run) for scenario in ("s1_architecture", "s2_requirements", "s3_security")
                for condition in harness.CONDITIONS for run in (1, 2, 3)}
    assert {(r["scenario"], r["condition"], r["run"]) for r in results} == expected
    scenarios = {p.stem: harness.parse_scenario(p.read_text(encoding="utf-8"), p.stem)
                 for p in (ROOT / "scenarios").glob("*.ctx")}
    all_calls = {}
    for row in results:
        label = f"{row['scenario']}__{row['condition']}__run{row['run']}"
        calls = read_jsonl(ROOT / "logs/transcripts" / f"{label}.jsonl")
        all_calls[label] = calls
        assert len(calls) == row["api_calls"]
        assert [c["call"] for c in calls] == list(range(1, len(calls) + 1))
        assert all(c["model"] == row["model"] and c["seed"] == row["seed"] for c in calls)
        assert all(c["prompt_tokens"] > 0 and c["completion_tokens"] > 0 for c in calls)
        replay_index = 0

        def replay_call(messages):
            nonlocal replay_index
            call = calls[replay_index]
            replay_index += 1
            is_probe = messages[-1]["content"].endswith(harness.PROBE_SUFFIX)
            assert is_probe == (call["kind"] == "probe")
            return call["response"], call["prompt_tokens"], call["completion_tokens"]

        output = io.StringIO()
        harness.run(scenarios[row["scenario"]], row["condition"], replay_call, output)
        replayed = json.loads(output.getvalue())
        assert replay_index == len(calls)
        assert all(row[key] == value for key, value in replayed.items()), label
        assert len(row["turns"]) == 20
        assert len(row["probes"]) == len(scenarios[row["scenario"]].probes)

    groups = []
    for condition in harness.CONDITIONS:
        rows = [r for r in results if r["condition"] == condition]
        turns = [t for row in rows for t in row["turns"]]
        probes = [p for row in rows for p in row["probes"]]
        attempts = [a for turn in turns for a in turn.get("attempts", [])]
        calls = [c for row in rows for c in all_calls[f"{row['scenario']}__{condition}__run{row['run']}"]]
        summary = {"condition": condition, "runs": len(rows), "turns": len(turns),
                   "probes": len(probes), "correct": sum(p["correct"] for p in probes),
                   "probe_accuracy": sum(p["correct"] for p in probes) / len(probes),
                   "replicate_accuracy": [sum(p["correct"] for row in rows if row["run"] == run for p in row["probes"]) /
                                          sum(len(row["probes"]) for row in rows if row["run"] == run) for run in (1, 2, 3)],
                   "maintenance_prompt_tokens": sum(t["in"] for t in turns),
                   "maintenance_completion_tokens": sum(t["out"] for t in turns),
                   "total_prompt_tokens_including_probes": sum(c["prompt_tokens"] for c in calls),
                   "total_completion_tokens_including_probes": sum(c["completion_tokens"] for c in calls),
                   "maximum_completion_tokens": max(c["completion_tokens"] for c in calls),
                   "responses_with_16384_completion_tokens": sum(c["completion_tokens"] == 16384 for c in calls),
                   "api_calls": len(calls), "repair_calls": sum(c["kind"] == "repair" for c in calls)}
        if attempts:
            valid = sum(t["valid"] for t in turns)
            summary.update(valid_final_patches=valid, final_patch_validity=valid / len(turns),
                           valid_first_attempts=sum(t["attempts"][0]["valid"] for t in turns),
                           total_attempts=len(attempts),
                           self_check_agreement=sum(a["valid"] == a["self_check_pass"] for a in attempts) / len(attempts),
                           self_check_false_pass=sum(a["self_check_pass"] and not a["valid"] for a in attempts),
                           violation_codes=dict(Counter(code for a in attempts for code in a["codes"])))
        groups.append(summary)
    summary = {"model": results[0]["model"], "temperature": results[0]["temperature"],
               "runs": len(results), "turns": sum(len(r["turns"]) for r in results),
               "probes": sum(len(r["probes"]) for r in results), "conditions": groups,
               "validation": {"all_45_runs_replayed_exactly": True, "complete_design": True,
                              "source_harness_sha256": hashlib.sha256(Path(harness.__file__).read_bytes()).hexdigest()},
               "limitations": ["One model, three seeds, three authored scenarios; descriptive pilot only.",
                               "Correctness uses the unchanged regex-based scoring from the replication package.",
                               "Harness turn token counts exclude probe calls; transcript-derived totals include them.",
                               "The original chat() function does not expose finish_reason; possible truncation is not separately labeled.",
                               "Seeds do not guarantee deterministic remote API outputs."]}
    (ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    def percent(value):
        return f"{100 * value:.1f} %".replace(".", ",")

    lines = ["ContextMLDS – Ergebnisse der echten Modellstudie (25.11.2026)", "",
             f"Modell: {summary['model']} über die OpenAI API; Temperatur 0,2.",
             "Drei Szenarien × fünf Bedingungen × drei Seeds (1001–1003).",
             "45 vollständige Durchläufe, 900 Dialogschritte, 390 Prüffragen.",
             "Alle 45 Durchläufe wurden anhand der echten Antwortprotokolle exakt nachgerechnet.", "",
             "Bedingung | Prüffragen korrekt | Trefferquote | Gültige finale Patches | Reparaturaufrufe",
             "----------|-------------------|-------------|-----------------------|-----------------"]
    for group in groups:
        validity = (f"{group['valid_final_patches']}/{group['turns']} ({percent(group['final_patch_validity'])})"
                    if "valid_final_patches" in group else "nicht erhoben")
        lines.append(f"{group['condition']} | {group['correct']}/{group['probes']} | "
                     f"{percent(group['probe_accuracy'])} | {validity} | {group['repair_calls']}")
    lines.extend(["", "Tokenverbrauch einschließlich Prüffragen und Reparaturen:"])
    for group in groups:
        lines.append(f"  {group['condition']}: {group['total_prompt_tokens_including_probes']:,} Eingabe-Token, "
                     f"{group['total_completion_tokens_including_probes']:,} Ausgabe-Token, "
                     f"{group['api_calls']} abgeschlossene API-Aufrufe.")
    lines.extend(["", "Zuverlässigkeit der Selbstprüfung:"])
    for group in groups:
        if "self_check_agreement" in group:
            lines.append(f"  {group['condition']}: Übereinstimmung mit Validator "
                         f"{percent(group['self_check_agreement'])}; "
                         f"{group['self_check_false_pass']} fälschliche PASS-Angaben bei "
                         f"{group['total_attempts']} geprüften Versuchen.")
    long_responses = sum(g["responses_with_16384_completion_tokens"] for g in groups)
    lines.extend(["", f"{long_responses} Antworten erreichten 16.384 Ausgabe-Token; lange Wiederholungen",
                  "traten in Gatekeeper-Reparaturen auf. Sie wurden nicht aus der Auswertung entfernt.",
                  "Die Tokenzahlen beziehen sich auf protokollierte Antworten, nicht auf eine API-Abrechnung.",
                  "", "Einordnung:",
                  "Die Trefferquote verwendet die unveränderten Regex-Prüfmuster des Original-Harness.",
                  "Sie ist keine unabhängige menschliche Bewertung der Antwortqualität. Formale",
                  "Patch-Gültigkeit sagt zudem nichts über Vollständigkeit und Wahrheit des Inhalts aus.",
                  "Die Ergebnisse sind eine deskriptive Pilotstudie mit einem Modell; sie belegen",
                  "keine allgemeine Überlegenheit einer Bedingung.",
                  "", "Die Datei results/llm_study.jsonl enthält die angeforderten Einzelergebnisse.",
                  "Methodik, Wiederaufnahme und Grenzen: STUDIENPROTOKOLL.txt.",
                  "Rohantworten und Anfragen: logs/transcripts/. Aggregation: results/summary.json.",
                  "Es wurde kein lokales Modell installiert. Der API-Schlüssel ist nicht enthalten."])
    (ROOT / "ERGEBNISSE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
