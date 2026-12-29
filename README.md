# yu2026

Independent Rust replication of *When Do Multi-Agent Systems Help? An Information Bottleneck Perspective*.

The implementation contains the official ALFWorld task order, official prompt files with SHA-256 verification, byte-exact ReAct/topology golden tests, an ALFWorld subprocess bridge, the official WebShop state machine and HTML-to-observation conversion, deterministic Ollama requests, optional paid providers, response caching, runvault recording, complete-run aggregation, paired statistics, reproduction planning, and the X1 factor sweep.

## Prerequisites

- Rust 1.94.1 or later
- the Python environment in `bridge/.venv`
- ALFWorld data under `data/alfworld`, or `YU2026_ALFWORLD_DATA`
- Ollama with `qwen2.5:7b-instruct-fp16` for the default local configuration
- Docker and the full WebShop catalogue for WebShop runs (see below)

## WebShop server

`docker/webshop/` builds the official server at a pinned commit and applies the edits listed in `server.patch.py`: the goal index is read from `fixed_{goal}_{agent}`, the RNG is seeded before prices are drawn, and the goal list and prices are frozen to `state/goals.json`. The server needs about 14 GB of memory with the full catalogue.

Place `items_shuffle.json`, `items_ins_v2.json` and `items_human_ins.json` in `data/webshop/`, then:

```console
docker build -t yu2026-webshop docker/webshop
docker run --rm -v "$PWD/data/webshop:/webshop/data:ro" -v "$PWD/data/webshop/index:/index" \
  -v "$PWD/docker/webshop/build_index.sh:/build_index.sh:ro" yu2026-webshop bash /build_index.sh
bash docker/webshop/serve.sh
```

## Commands

```console
cargo run -- doctor
cargo run -- doctor --webshop-url http://localhost:3000
cargo run -- run --bench alfworld --proto mas --limit 1 --scratch
cargo run -- run --bench alfworld --proto mas --tasks 0,27,54 --scratch
cargo run -- reproduce --table 9 --bench alfworld --model qwen2.5:7b-instruct-fp16
cargo run -- sweep --bench alfworld --conditions M1,M2,M3,M4,M5,C1,C2,C3
cargo run -- report --table 9 --bench alfworld --model qwen2.5:7b-instruct-fp16
```

`run` defaults to Ollama and records outputs below `results/_scratch` when `--scratch` is present. `--tasks` selects zero-based positions in the official task order; it rejects duplicates and cannot be combined with `--limit` or `--offset`. Partial or interrupted runs are displayed as partial and never receive paper references. A run with no completed tasks, or with three consecutive environment/LLM communication failures, is recorded as failed and exits nonzero. Paid providers require an explicit provider, model, and positive cost ceiling. OpenAI additionally requires explicit input and output prices.

Long runs report the current task, stage, step counts, elapsed time, and cost to standard error and `logs/task-progress.log` every 30 seconds. `episodes.jsonl` retains partial traces for execution errors, while `tasks.csv` reports environment steps and LLM calls separately.

WebShop runs verify the fixed-session mapping before creating a run. `doctor --webshop-url URL` performs the same check. When `data/webshop/state/goals.json` is present, its SHA-256 is recorded in the run parameters.

The response cache is `.llm_cache/`. Its key includes the endpoint, model, Ollama digest, all request parameters and messages, and the repeat index. Failed responses are not cached.

## Reproduction batches

`reproduce` executes the requested table conditions sequentially and reuses the same run implementation as `run`:

- Table 9 schedules SAS, contextflow, and MAS.
- Table 3 schedules SAS-Plan; the report compares it with an available official SAS run.
- Table 4 schedules MAS with an insufficient relay; the report compares it with an available official MAS run.

`--bench` may be repeated or comma-separated. `--repeats` defaults to 1 for Ollama and 3 for paid providers. Every repetition has a distinct `repeat_index`, so cached responses are not shared across repetitions. A condition is skipped when a complete, usable run with the same model, condition, few-shot setting, and repeat index already exists; `--rerun` disables this skip. WebShop rejects `--fewshot` because no official WebShop demonstrations exist.

Paid providers use the same explicit provider, model, price, and total-cost gate as `run`. The cost ceiling is shared by the whole batch. A failed condition is recorded and reported, subsequent conditions continue, and the command exits nonzero after the batch.

## X1 factor sweep

`sweep` accepts one benchmark, a comma-separated condition list, a model, and a repeat count. Its runvault record is a sweep parent; every child records the parent UID, sweep ID, zero-based point index, total point count, and a label naming the condition and changed factors. Child `parameters` have exactly the same shape as an equivalent `run` invocation.

The default ALFWorld conditions are M1–M5 and C1–C3. The default WebShop conditions are M1, M3, M4, and M5. M0 is the official MAS baseline and can be requested explicitly, but the normal Table 9 MAS run is intended to supply it. M1 makes relay visibility persistent; M2 carries ALFWorld state between MAS stages; M3 gives terminal responses episode scope; M4 stores processed actions in history; M5 combines the applicable M1–M4 changes. C1 resets ALFWorld state between contextflow stages, C2 removes executor rule 6, and C3 also fixes the output limit at 512 tokens. Conditions that do not apply to WebShop are rejected.

Official behavior remains the default. In particular, the X1 changes do not silently replace the official D1–D6 or D8 settings.

## Reports and statistical definitions

`report` reads `results/` by default. `--results-root DIR` selects another vault, and `--from-scratch` reads only `DIR/_scratch`. Filters include `--model`, repeatable or comma-separated `--bench`, `--table 9|3|4`, and `--fewshot`. `--bootstrap` defaults to 10,000 and `--seed` defaults to 0. `--x1` adds the named X1 conditions, every condition minus official contextflow, M5 minus C3 for ALFWorld or M5 minus contextflow for WebShop, and the single-factor M1–M4 minus M0 contrasts. X1 rows have no paper-value verdict.

Only finished, non-partial runs are eligible. `n_attempted` must equal all 134 ALFWorld tasks or all 100 WebShop tasks, and `tasks.csv` must contain the complete official task ID sequence without a missing, extra, duplicated, or reordered ID. Runs rejected by these checks are listed with a reason. For duplicate runs with the same complete parameters and repeat index, the most recently finished run is used. Model digests and WebShop goal-file SHA-256 values must match across compared methods.

Success rates and rewards use only tasks whose recorded status is `ok`; execution errors are counted beside the result and are never silently assigned failure. When errors exist, the success rate or gain obtained by assigning those errors failure is emitted separately. Each method includes per-run values and the repeat mean, sample standard deviation with denominator `n-1`, and population standard deviation. Both standard deviations are blank for one repetition.

Confidence intervals use a paired task bootstrap. Each task's status-`ok` repetitions are averaged first, tasks are sampled with replacement, and the 2.5th and 97.5th percentiles use R type 7 linear interpolation. A task is paired when each method has at least one status-`ok` repetition; the separate error-as-failure estimate replaces non-`ok` repetitions with zero. The default is 10,000 ChaCha8 resamples with seed 0. The main gain is the difference between the MAS repeat mean and the contextflow repeat mean on the same paired tasks. The report also includes MAS minus SAS and contextflow minus SAS, and WebShop reward differences. It records `n_pairs`, excluded task IDs, and the paired 2×2 table on success-rate rows only. For repeated binary outcomes, that table classifies a task as successful when its repeat mean is at least 0.5. Reward rows leave the 2×2 fields empty.

A gain verdict is `consistent` when the paper gain lies in the confidence interval. It is `same_direction` when the paper gain is outside the interval, the estimated and paper gains have the same sign, and the interval excludes zero. All other cases are `inconsistent`. `ci_excludes_zero` is always shown separately; a consistent interval that also contains zero is annotated `inconclusive about the sign`. Method-level success rates and rewards use only `consistent` or `inconsistent` because they have no gain direction.

Every report is itself a runvault run with `subcommand=report` and `domain=analysis`. Its artifacts are `methods.csv`, `differences.csv`, `behaviour.csv`, `sources.csv`, and `comparison.svg`. Standard output is an English Markdown report. Missing conditions remain visible as `missing` rows rather than being inferred.

## Behaviour metrics

The report derives these metrics by streaming `episodes.jsonl` one line at a time:

- `report_rate`: for contextflow and MAS variants, the fraction of tasks whose first stage ends with a non-empty `<report>...</report>` handoff. `(no report)` is absent.
- `double_purchase_rate`: for WebShop, the fraction of tasks with at least two environment steps whose action is Buy Now and whose environment result has `done=true`.
- `upstream_manipulation_rate`: for contextflow and MAS variants, the fraction of tasks where stage 1 sends a forbidden action to the environment. ALFWorld checks whether the first processed-action verb is `take`, `move`, `put`, `clean`, `heat`, `cool`, `use`, or `close`; WebShop checks Buy Now.
- `relay_restated_rate`: for MAS variants, the fraction of eligible tasks whose stage-2 first Thought repeats an identifier from the relay, case-insensitively and with word boundaries on both sides. ALFWorld identifiers are `word number`, excluding identifiers whose word is `object`, `product`, `receptacle`, `step`, `target`, or `candidate`; WebShop identifiers are ten-character ASINs beginning with `B`. The denominator, emitted separately, contains only tasks whose report has at least one identifier after these exclusions.
- `mean_steps` and `budget_exhaustion_rate`: the mean recorded turns per task and the fraction whose LLM-call count reaches the fixed episode budget.

## Golden fixtures

Set `YU2026_MAS_SAS_PKG` to a directory containing the official `mas_sas` package and, if needed, `YU2026_WEBSHOP_TEMPLATES` to the official template directory. Then run:

```console
bridge/.venv/bin/python tools/golden/generate.py
cargo test --test all golden
```

The generator executes the official implementation with scripted models and environments. Rust never generates its own expected traces.

## Validation

```console
cargo fmt -p yu2026 -- --check
cargo clippy --offline --all-targets -- -D warnings
cargo test --offline
```

## Scope

The runner, complete-run aggregation, paper comparisons, paired statistics, reproduction batches, and the X1 factor sweep are implemented. ALFWorld and WebShop scores still come only from their environments. WebShop product data, fixed goals, and server-side scoring remain owned by the official server and are not reimplemented here. No command automatically changes providers or treats a paid endpoint as the default.

## License

MIT. Material taken from the official code and from WebShop keeps its own copyright notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
