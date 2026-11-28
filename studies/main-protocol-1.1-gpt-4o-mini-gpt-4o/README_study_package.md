# ContextMLDS – replication package

Reference implementation and experiments for the paper
*Meta-Language-Defined Context Memory: Maintaining LLM Conversation State as a Versioned and Validated Model*.

## Contents

| Path | Content |
|---|---|
| `contextmlds/metamodel.py` | M2 meta-model: profiles `ctx.core@1.0`, `ctx.req@1.0`, `ctx.sec@1.0` |
| `contextmlds/notation.py` | Parser/printer for patches, snapshots and scenario files |
| `contextmlds/engine.py` | Patch semantics, invariant catalogue (V1–V4), advisory near-key check W1 (level 5), snapshots, SELF_CHECK rendering |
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
W1 findings, self-check verdicts, tokens, key–value recall against the gold memory;
per probe: answer and correctness).

## Changes in v3 (after the pilot study with gpt-4o-mini)

- Concrete syntax is LLM-tolerant by default: `null` (attribute absent), unquoted enumeration
  values, `ref("X")` wrappers, `=` as separator and Markdown code fences are accepted.
- `status` is optional on ADD and defaults to the type's first initial state (rendered as `= <default>`).
- Protocol 1.1: value conventions, "a patch in every turn", and a worked example from an unrelated domain.
- Harness: validator and rule deck use the same profiles; gatekeeper states the committed version in
  every rejection and resynchronises the model (live snapshot) after a final rejection;
  `max_tokens` (env `CTX_MAX_TOKENS`, default 4096) and `finish_reason` are recorded.
- Probe oracles accept number words (e.g. "three to five"), which the pilot answers used.

## Changes in v2

- `experiments/generator.py`: iteration over links is now sorted, so the scaling analysis no
  longer depends on `PYTHONHASHSEED` (verified with hash seeds 0 and 1).
- Advisory check W1 (near-key warning) added to engine, rule deck and experiments (column V5).
- Harness logs W1 findings and a probe-free omission metric (key–value recall vs. gold).
