"""Run the original harness with real API calls and retain an auditable record.

The original chat(), run(), prompts and scoring are used without modification.
Independent scenario/condition/repetition combinations run in fifteen threads.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback

from harness import run_llm_study as harness

ROOT = Path(__file__).resolve().parent
MODEL = "gpt-4o-mini"
TEMPERATURE = 0.2
RUNS = 3
WORKERS = 15
LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def event(value):
    with LOCK:
        with (ROOT / "logs/progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"utc": now(), **value}) + "\n")


def run_one(scenario, condition, repetition):
    label = f"{scenario.name}__{condition}__run{repetition}"
    seed = 1000 + repetition
    destination = ROOT / "logs/runs" / f"{label}.json"
    if destination.exists():
        record = json.loads(destination.read_text(encoding="utf-8"))
        assert record["model"] == MODEL and record["seed"] == seed
        assert record["temperature"] == TEMPERATURE and len(record["turns"]) == 20
        return record
    started = time.perf_counter()
    event({"event": "run_started", "run_id": label})
    call_index = 0
    transcript_path = ROOT / "logs/transcripts" / f"{label}.jsonl"
    cached = [json.loads(line) for line in transcript_path.read_text(encoding="utf-8").splitlines()
              if line.strip()] if transcript_path.exists() else []
    with transcript_path.open("a", encoding="utf-8") as transcript:
        def call(messages):
            nonlocal call_index
            call_index += 1
            if call_index <= len(cached):
                entry = cached[call_index - 1]
                assert entry["messages"] == messages and entry["model"] == MODEL and entry["seed"] == seed
                return entry["response"], entry["prompt_tokens"], entry["completion_tokens"]
            start = time.perf_counter()
            kind = "probe" if messages[-1]["content"].endswith(harness.PROBE_SUFFIX) else (
                "repair" if messages[-1]["content"].startswith("GATEKEEPER:") else "turn")
            reply, prompt_tokens, completion_tokens = harness.chat(messages, MODEL, TEMPERATURE, seed)
            entry = {"call": call_index, "kind": kind, "utc": now(), "model": MODEL,
                     "temperature": TEMPERATURE, "seed": seed, "messages": messages,
                     "response": reply, "prompt_tokens": prompt_tokens,
                     "completion_tokens": completion_tokens,
                     "seconds": round(time.perf_counter() - start, 3)}
            transcript.write(json.dumps(entry, ensure_ascii=False) + "\n")
            transcript.flush()
            event({"event": "call_completed", "run_id": label, "call": call_index,
                   "kind": kind, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens})
            return reply, prompt_tokens, completion_tokens

        output = io.StringIO()
        accuracy, integrity = harness.run(scenario, condition, call, output)
    record = json.loads(output.getvalue())
    record.update(model=MODEL, run=repetition, seed=seed, temperature=TEMPERATURE,
                  backend="openai", api_calls=call_index, seconds=round(time.perf_counter() - started, 3))
    write_json(destination, record)
    event({"event": "run_completed", "run_id": label, "probe_accuracy": accuracy,
           "integrity": integrity, "api_calls": call_index})
    print(f"{label}: probe_accuracy={accuracy:.3f}, integrity={integrity}, calls={call_index}", flush=True)
    return record


def main():
    assert os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY is required"
    assert os.environ.get("OPENAI_BASE_URL") == "https://api.openai.com/v1"
    for relative in ("results", "logs", "logs/runs", "logs/transcripts"):
        (ROOT / relative).mkdir(parents=True, exist_ok=True)
    scenarios = [harness.parse_scenario(path.read_text(encoding="utf-8"), path.stem)
                 for path in sorted((ROOT / "scenarios").glob("*.ctx"))]
    assert len(scenarios) == 3 and all(len(scenario.turns) == 20 for scenario in scenarios)
    metadata = {"started_utc": now(), "model": MODEL, "base_url": os.environ["OPENAI_BASE_URL"],
                "model_snapshot_observed_in_smoke_test": "gpt-4o-mini-2024-07-18",
                "temperature": TEMPERATURE, "runs_per_condition": RUNS,
                "seeds": [1001, 1002, 1003], "parallel_workers": WORKERS,
                "conditions": harness.CONDITIONS, "scenarios": [s.name for s in scenarios],
                "python": sys.version, "platform": platform.platform(), "mock": False,
                "harness_sha256": hashlib.sha256(Path(harness.__file__).read_bytes()).hexdigest(),
                "protocol_changes": "None; original chat(), run(), prompts and scoring; added logging and parallel orchestration."}
    write_json(ROOT / "logs/execution.json", metadata)
    records, errors = [], []
    tasks = [(scenario, condition, repetition) for scenario in scenarios
             for condition in harness.CONDITIONS for repetition in range(1, RUNS + 1)]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(run_one, *task): task for task in tasks}
        for future in as_completed(futures):
            scenario, condition, repetition = futures[future]
            try:
                records.append(future.result())
            except Exception:
                failure = {"scenario": scenario.name, "condition": condition, "run": repetition,
                           "traceback": traceback.format_exc()}
                errors.append(failure)
                event({"event": "run_failed", **failure})
                print(f"FAILED {scenario.name} {condition} run {repetition}", flush=True)
    records.sort(key=lambda row: (row["scenario"], harness.CONDITIONS.index(row["condition"]), row["run"]))
    destination = ROOT / "results" / ("llm_study.partial.jsonl" if errors else "llm_study.jsonl")
    destination.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    metadata.update(finished_utc=now(), completed_runs=len(records), expected_runs=len(tasks), errors=errors)
    write_json(ROOT / "logs/execution.json", metadata)
    if errors:
        raise SystemExit(f"{len(errors)} runs failed; rerun to retry failed combinations.")
    assert len(records) == 45
    print(f"COMPLETE: {destination}", flush=True)


if __name__ == "__main__":
    main()
