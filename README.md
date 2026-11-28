# ContextMLDS – Replication Package

Artifact for the paper *Meta-Language-Defined Context Memory: Maintaining LLM Conversation State as a
Versioned and Validated Model* (ENASE 2027 submission, double-blind).

It contains the reference implementation, the generated MLDSI rule decks, the three scenarios, the
mutation operators, all experiment and analysis scripts, the model-in-the-loop harness, and all
logged requests and responses of the pilot study and the main study.

## Where to find what the paper reports

| Paper | Artifact |
|---|---|
| Sec. 4.2 Context meta-model, profiles `ctx.core`, `ctx.req`, `ctx.sec` | `contextmlds/metamodel.py` |
| Sec. 4.3 Patch language and semantics (tolerant concrete syntax, status defaults) | `contextmlds/notation.py`, `contextmlds/engine.py` (`apply_patch`) |
| Sec. 4.4 Invariant catalogue (Table 2), advisory check W1 (Sec. 4.7) | `contextmlds/engine.py` (`CATALOGUE`, `ADVISORY`, `_state_checks`, `similar_keys`) |
| Sec. 4.5 Protocol, Listing 1 (rule deck), Listing 2 (patch, SELF_CHECK) | `mldsi/protocol.mldsi`, `contextmlds/mldsi.py` → `python3 -m contextmlds.mldsi ctx.req@1.0 ctx.sec@1.0` |
| Sec. 5.2 Scenarios S1–S3, probes (Table 3) | `scenarios/*.ctx` |
| RQ1 Adequacy (Table 3) | `results/rq1_scenarios.json` |
| RQ2 Token economics (Table 4, Figure 3) | `results/rq2_tokens.json`, `results/rq2_scaling.json`, `experiments/generator.py` |
| RQ3 Mutation analysis F1–F14 (Table 5) | `contextmlds/mutations.py`, `results/rq3_mutation.json`, `results/rq3_mutants.jsonl` |
| RQ4 Schema evolution | `results/rq4_evolution.json` |
| RQ5 Model-in-the-loop study (Table 6, McNemar tests) | `studies/main-protocol-1.1-gpt-4o-mini-gpt-4o/`, `analysis/llm_study_stats.py` |
| RQ5 Pilot and its diagnosis (3 % → 32 % counterfactual, corrected oracles) | `studies/pilot-protocol-1.0-gpt-4o-mini/`, `analysis/pilot_diagnosis.py` |
| Harness (conditions, probes, gatekeeper, metrics) | `harness/run_llm_study.py` |

## Requirements

Python ≥ 3.10 and `tiktoken` (`pip install tiktoken`). The tokenizers `o200k_base` and `cl100k_base`
are downloaded by `tiktoken` on first use. The model-in-the-loop harness needs no further packages.

## Reproduce

```bash
# RQ1–RQ4 (deterministic, < 1 min); writes results/*.json and results/tex/*
python3 -m experiments.run_all
python3 -m experiments.make_tex          # table rows used in the paper

# RQ5: recompute Table 6 and the McNemar tests from the logged study
python3 -m analysis.llm_study_stats studies/main-protocol-1.1-gpt-4o-mini-gpt-4o

# Pilot diagnosis (exact counterfactuals on the logged pilot outputs)
python3 -m analysis.pilot_diagnosis studies/pilot-protocol-1.0-gpt-4o-mini

# Re-run the model-in-the-loop study (needs an OpenAI-compatible endpoint)
python3 -m harness.run_llm_study --mock                                   # offline pipeline test
OPENAI_API_KEY=... python3 -m harness.run_llm_study --model gpt-4o-mini --runs 3
```

The scaling analysis is independent of `PYTHONHASHSEED`.

## Studies

| Folder | Protocol | Models | Runs | Content |
|---|---|---|---|---|
| `studies/pilot-protocol-1.0-gpt-4o-mini/` | 1.0 | gpt-4o-mini | 45 | `results/` (per-run records, summary), `logs/transcripts/` (every request and response), `logs/runs/`, verification logs, `code_as_run/` (protocol-1.0 sources as executed), `operator_scripts/` |
| `studies/main-protocol-1.1-gpt-4o-mini-gpt-4o/` | 1.1 | gpt-4o-mini, gpt-4o | 90 | `results/` (per-run records, summary, pilot comparison, `deterministic_rerun/` on a second platform), `logs/transcripts/`, `logs/runs/`, `logs/status/`, verification logs, `operator_scripts/` |

The main study was executed with the sources in this repository's root folders (`contextmlds/`,
`harness/`, `mldsi/`, `scenarios/`); their hashes are recorded in
`studies/main-protocol-1.1-gpt-4o-mini-gpt-4o/logs/source_verification.json` and
`logs/input_provenance.json`. Settings: OpenAI Chat Completions API, temperature 0.2, seeds 1001–1003,
at most 4,096 output tokens. `STUDIENPROTOKOLL.txt` and `ERGEBNISSE.txt` are the operator's run notes
(in German). For anonymity, local file-system paths in two pilot log files were replaced by
`<USERHOME>` and `<WORKDIR>`; nothing else was changed.

## Contents of the root folders

| Path | Content |
|---|---|
| `contextmlds/` | meta-model, notation, patch engine and invariants, rule-deck generator, mutation operators |
| `mldsi/protocol.mldsi` | in-window maintenance protocol 1.1 (prompt text, incl. worked example) |
| `scenarios/` | three 20-turn sessions: user turns, gold patches, probes |
| `experiments/` | RQ1–RQ4 runner, synthetic trace generator, LaTeX table export |
| `analysis/` | statistics for RQ5 and pilot diagnosis |
| `harness/` | model-in-the-loop harness |
| `results/` | deterministic results of RQ1–RQ4 as reported in the paper |
| `SHA256SUMS.txt` | checksums of all files |
