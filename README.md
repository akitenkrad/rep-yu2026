# yu2026

Independent Rust replication of *When Do Multi-Agent Systems Help? An Information Bottleneck Perspective*.

The Phase 0–1 implementation contains the official ALFWorld task order, official prompt files with SHA-256 verification, byte-exact ReAct/topology golden tests, an ALFWorld subprocess bridge, the official WebShop state machine and HTML-to-observation conversion, deterministic Ollama requests, optional paid providers, response caching, and runvault recording.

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
```

`run` defaults to Ollama and records outputs below `results/_scratch` when `--scratch` is present. `--tasks` selects zero-based positions in the official task order; it rejects duplicates and cannot be combined with `--limit` or `--offset`. Partial or interrupted runs are displayed as partial and never receive paper references. A run with no completed tasks, or with three consecutive environment/LLM communication failures, is recorded as failed and exits nonzero. Paid providers require an explicit provider, model, and positive cost ceiling. OpenAI additionally requires explicit input and output prices.

Long runs report the current task, stage, step counts, elapsed time, and cost to standard error and `logs/task-progress.log` every 30 seconds. `episodes.jsonl` retains partial traces for execution errors, while `tasks.csv` reports environment steps and LLM calls separately.

WebShop runs verify the fixed-session mapping before creating a run. `doctor --webshop-url URL` performs the same check. When `data/webshop/state/goals.json` is present, its SHA-256 is recorded in the run parameters.

The response cache is `.llm_cache/`. Its key includes the endpoint, model, Ollama digest, all request parameters and messages, and the repeat index. Failed responses are not cached.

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
cargo clippy --all-targets -- -D warnings
cargo test
```

## Scope

`sweep`, `reproduce`, and `report` are reserved by the CLI but intentionally stop with a Phase boundary message until the aggregation phases are implemented. WebShop product data, fixed goals, and server-side scoring remain owned by the official server and are not reimplemented here.

## License

MIT. Material taken from the official code and from WebShop keeps its own copyright notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
