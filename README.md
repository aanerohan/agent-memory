# Memory across coding tasks

Can feedback on one programming problem help an agent solve the next one?

Each task gets one submitted solution. Once the tests finish, a critic reads the attempt and its outcome, then records a reusable lesson. The next task gets a short index of those lessons. The agent can open a specific entry for the code, error trace and suggested fix. Model weights stay fixed.

For example, a failed interval problem might leave a note about inclusive upper bounds. A later task can retrieve that note without receiving the full history of every earlier attempt.

## Run a small comparison

The [experiment](rsi/experiment.py) runs the same ordered tasks twice. The first pass has no memory. The second starts empty and accumulates notes after successes and failures. The score is the difference in the fraction solved, **memory minus baseline**.

Use a disposable, isolated environment. The evaluator executes model-generated Python in a child process with a timeout. That process can access the host environment. Keep unrelated credentials and files out of it.

```bash
# Python 3.11 or 3.12
python -m pip install -r requirements.txt
python -m unittest -v test_memory
```

The test writes and retrieves a lesson locally. For a model run, set `OPENAI_API_KEY` in your environment or supply an OpenAI-compatible endpoint via `--base-url`. Model calls can incur charges.

```bash
python run.py --benchmark humaneval --limit 20 \
  --actor-model gpt-4o --critic-model gpt-4o \
  --memory-dir memory/trial-01 --output-dir results/trial-01
```

Use a fresh memory directory for each run. The alternative benchmark is `--benchmark mbpp` (sanitized split).

## Inspect a run

| File under the chosen output or memory directory | Contents |
| --- | --- |
| `results.json` | Per-task outcome, elapsed time, available entries and aggregate pass rates |
| `index.json` | Short summaries visible to the actor |
| `buckets/*.json` | Full lessons, examples and traces |
| `addressables.jsonl` | Critic decisions to create or update entries |

Start with the tasks whose outcomes changed between passes. Inspect the lessons available before each of those attempts. Task order matters, and a single pass cannot separate the effect of memory from sampling variation. The critic also consumes extra inference compute.

[Task loop](rsi/runner.py) · [Actor](rsi/actor.py) · [Critic](rsi/critic.py) · [Memory store](rsi/memory.py)
