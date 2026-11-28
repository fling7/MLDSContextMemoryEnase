# ContextMLDS – replication package

Reference implementation and experiments for the paper
*Meta-Language-Defined Context Memory: Maintaining LLM Conversation State as a Versioned and Validated Model*.

## Contents

| Path | Content |
|---|---|
| `contextmlds/metamodel.py` | M2 meta-model: profiles `ctx.core@1.0`, `ctx.req@1.0`, `ctx.sec@1.0` |
| `contextmlds/notation.py` | Parser/printer for patches, snapshots and scenario files |
| `contextmlds/engine.py` | Patch semantics, invariant catalogue (V1–V4), snapshots, SELF_CHECK rendering |
| `contextmlds/mldsi.py` | Generates the MLDSI rule deck (prompt) from the meta-model |
| `contextmlds/mutations.py` | Fault model F1–F14 as mutation operators |
| `mldsi/protocol.mldsi` | In-window maintenance protocol (prompt text) |
| `scenarios/*.ctx` | Three 20-turn sessions (user turns, gold patches, probes) |
| `experiments/run_all.py` | RQ1–RQ4 (deterministic) → `results/*.json` |
| `experiments/generator.py` | Synthetic long-horizon traces (RQ2 scaling) |
| `experiments/make_tex.py` | LaTeX table rows from the results |
| `harness/run_llm_study.py` | Model-in-the-loop study (OpenAI-compatible endpoints) |

## Requirements

Python ≥ 3.10 and `tiktoken`. The tokenizer files `o200k_base` and `cl100k_base`
are downloaded by `tiktoken` on first use (or set `TIKTOKEN_CACHE_DIR` to a directory that contains them).

## Reproduce the paper's results

```bash
pip install tiktoken
python3 -m experiments.run_all      # ~40 s, writes results/
python3 -m experiments.make_tex     # prints the table rows used in the paper
python3 -m contextmlds.mldsi ctx.req@1.0 ctx.sec@1.0   # print the full rule deck
```

## Model-in-the-loop study (not part of the reported results)

```bash
python3 -m harness.run_llm_study --mock                              # offline pipeline test
OPENAI_API_KEY=... python3 -m harness.run_llm_study --model <model> --runs 3
OPENAI_BASE_URL=http://localhost:11434/v1 python3 -m harness.run_llm_study --model <local-model>
```

Results are written to `results/llm_study.jsonl` (per turn: patch validity and violation codes,
self-check verdicts, tokens; per probe: answer and correctness).
