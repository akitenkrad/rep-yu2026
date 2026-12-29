use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use clap::{ArgAction, Args, Parser, Subcommand};
use runvault::{Lineage, Origin, Run, RunOptions};
use yu2026::config::{
    Benchmark, Condition, EnvBetween, ExecutorRule6, FewshotInjection, HistoryAction,
    MaxTokensPolicy, PromptSet, Protocol, RelayVisibility, TerminalScope, default_sweep_labels,
    sweep_condition,
};
use yu2026::env::alfworld::AlfworldBridge;
use yu2026::env::webshop::{WebshopEnv, sha256_file, verify_fixed_tasks};
use yu2026::env::{Env, Observation};
use yu2026::llm::anthropic::{AnthropicClient, Effort};
use yu2026::llm::cache::CachedClient;
use yu2026::llm::ollama::OllamaClient;
use yu2026::llm::openai::OpenAiClient;
use yu2026::llm::{ChatClient, ChatRequest, LlmError, Provider, Reply, validate_paid_gate};
use yu2026::metrics::read_runs;
use yu2026::progress::ProgressReporter;
use yu2026::prompts::{OfficialConfig, few_shots, verify_official_files};
use yu2026::record::{FinalMetrics, Recorder, RunControl, RunParameters, reference_for};
use yu2026::report::{ReportOptions, generate_report};
use yu2026::runner::{ReproducePlanOptions, reproduction_plan};
use yu2026::tasks::{
    Task, TaskId, communication_failure_streak, effective_partial, load, select_positions,
};
use yu2026::topology::run_episode_with_progress;

const DEFAULT_MODEL: &str = "qwen2.5:7b-instruct-fp16";

#[derive(Parser)]
#[command(
    name = "yu2026",
    version,
    about = "Independent MAS-SAS replication runner"
)]
struct Cli {
    #[arg(
        long,
        global = true,
        help = "Write runvault output below results/_scratch"
    )]
    scratch: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Doctor(DoctorArgs),
    Run(RunArgs),
    Sweep(SweepArgs),
    Reproduce(ReproduceArgs),
    Report(ReportArgs),
}

#[derive(Args)]
struct DoctorArgs {
    #[arg(long, default_value = "http://localhost:11434")]
    ollama_url: String,
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    webshop_url: Option<String>,
}

#[derive(Debug, Clone, Args)]
struct RunArgs {
    #[arg(long)]
    bench: Benchmark,
    #[arg(long)]
    proto: Protocol,
    #[arg(long)]
    fewshot: bool,
    #[arg(long)]
    model: Option<String>,
    #[arg(long, value_enum, default_value = "ollama")]
    provider: Provider,
    #[arg(long)]
    prompt_set: Option<PromptSet>,
    #[arg(long)]
    limit: Option<usize>,
    #[arg(long, default_value_t = 0)]
    offset: usize,
    #[arg(long, value_delimiter = ',', conflicts_with_all = ["limit", "offset"])]
    tasks: Option<Vec<usize>>,
    #[arg(long, default_value_t = 0)]
    repeat_index: usize,
    #[arg(long)]
    max_cost_usd: Option<f64>,
    #[arg(long, default_value = "http://localhost:3000")]
    webshop_url: String,
    #[arg(long, default_value = "http://localhost:11434")]
    ollama_url: String,
    #[arg(long)]
    price_in: Option<f64>,
    #[arg(long)]
    price_out: Option<f64>,
    #[arg(long, default_value_t = 16_000)]
    anthropic_max_tokens: usize,
    #[arg(long, value_enum, default_value = "low")]
    effort: Effort,
    #[arg(long)]
    relay_visibility: Option<RelayVisibility>,
    #[arg(long)]
    env_between: Option<EnvBetween>,
    #[arg(long)]
    terminal_scope: Option<TerminalScope>,
    #[arg(long)]
    history_action: Option<HistoryAction>,
    #[arg(long)]
    max_tokens: Option<MaxTokensPolicy>,
    #[arg(long)]
    executor_rule6: Option<ExecutorRule6>,
    #[arg(long)]
    fewshot_injection: Option<FewshotInjection>,
}

#[derive(Args)]
struct SweepArgs {
    #[arg(long)]
    bench: Benchmark,
    #[arg(long)]
    model: Option<String>,
    #[arg(long, value_delimiter = ',')]
    conditions: Vec<String>,
    #[arg(long, default_value_t = 1)]
    repeats: usize,
}
#[derive(Args)]
struct ReproduceArgs {
    #[arg(long, default_value_t = 9)]
    table: usize,
    #[arg(long, value_delimiter = ',')]
    bench: Vec<Benchmark>,
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    fewshot: bool,
    #[arg(long)]
    repeats: Option<usize>,
    #[arg(long, value_enum, default_value = "ollama")]
    provider: Provider,
    #[arg(long)]
    rerun: bool,
    #[arg(long)]
    max_cost_usd: Option<f64>,
    #[arg(long, default_value = "http://localhost:3000")]
    webshop_url: String,
    #[arg(long, default_value = "http://localhost:11434")]
    ollama_url: String,
    #[arg(long)]
    price_in: Option<f64>,
    #[arg(long)]
    price_out: Option<f64>,
    #[arg(long, default_value_t = 16_000)]
    anthropic_max_tokens: usize,
    #[arg(long, value_enum, default_value = "low")]
    effort: Effort,
}
#[derive(Args)]
struct ReportArgs {
    #[arg(long)]
    results_root: Option<PathBuf>,
    #[arg(long)]
    from_scratch: bool,
    #[arg(long)]
    model: Option<String>,
    #[arg(long, value_delimiter = ',', action = ArgAction::Append)]
    bench: Vec<Benchmark>,
    #[arg(long, default_value_t = 9)]
    table: usize,
    #[arg(long)]
    fewshot: bool,
    #[arg(long, default_value_t = 10_000)]
    bootstrap: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long)]
    x1: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Doctor(args) => doctor(args).await,
        Command::Run(args) => execute_run(args, cli.scratch, &RunControl::default())
            .await
            .map(|_| ()),
        Command::Sweep(args) => sweep(args, cli.scratch).await,
        Command::Reproduce(args) => reproduce(args, cli.scratch).await,
        Command::Report(args) => report(args, cli.scratch),
    }
}

async fn doctor(args: DoctorArgs) -> anyhow::Result<()> {
    println!(
        "official_prompts={} alfworld_tasks={} webshop_tasks={}",
        verify_official_files()?,
        load(Benchmark::Alfworld)?.len(),
        load(Benchmark::Webshop)?.len()
    );
    if let Some(url) = args.webshop_url {
        let check = verify_fixed_tasks(&url).await?;
        println!(
            "webshop_task_fixing=ok fixed_5_0_equals_fixed_5_1={} fixed_6_0_differs={}",
            check.same_goal_matches, check.next_goal_differs
        );
    }
    if let Some(model) = args.model {
        let client = OllamaClient::connect(&args.ollama_url, &model).await?;
        println!(
            "ollama_model={} digest={} num_ctx=32768",
            client.model(),
            client.digest()
        );
    }
    Ok(())
}

fn report(args: ReportArgs, scratch: bool) -> anyhow::Result<()> {
    let outcome = generate_report(&ReportOptions {
        results_root: args.results_root.unwrap_or_else(default_results_root),
        from_scratch: args.from_scratch,
        model: args.model,
        benches: args.bench,
        table: args.table,
        fewshot: args.fewshot,
        bootstrap: args.bootstrap,
        seed: args.seed,
        x1: args.x1,
        scratch,
    })?;
    print!("{}", outcome.markdown);
    eprintln!("report run: {}", outcome.run_directory.display());
    Ok(())
}

async fn reproduce(args: ReproduceArgs, scratch: bool) -> anyhow::Result<()> {
    validate_paid_gate(
        args.provider,
        args.model.as_deref(),
        args.max_cost_usd,
        args.price_in,
        args.price_out,
    )?;
    let model = args
        .model
        .clone()
        .unwrap_or_else(|| DEFAULT_MODEL.to_owned());
    let results_root = default_results_root();
    let scan = read_runs(&results_root, scratch)?;
    let plan = reproduction_plan(
        &ReproducePlanOptions {
            table: args.table,
            benches: args.bench.clone(),
            model: model.clone(),
            provider: args.provider,
            fewshot: args.fewshot,
            repeats: args.repeats,
        },
        &scan.runs,
    )?;
    let mut failures = Vec::new();
    let mut remaining_cost = args.max_cost_usd;
    for point in plan.points {
        if point.skip && !args.rerun {
            println!(
                "skip bench={} protocol={} repeat_index={} existing_run_uid={}",
                point.benchmark.as_str(),
                point.protocol.config_stem(),
                point.repeat_index,
                point.existing_run_uid.as_deref().unwrap_or("unknown")
            );
            continue;
        }
        let run_args = RunArgs {
            bench: point.benchmark,
            proto: point.protocol,
            fewshot: args.fewshot,
            model: Some(model.clone()),
            provider: args.provider,
            prompt_set: None,
            limit: None,
            offset: 0,
            tasks: None,
            repeat_index: point.repeat_index,
            max_cost_usd: remaining_cost,
            webshop_url: args.webshop_url.clone(),
            ollama_url: args.ollama_url.clone(),
            price_in: args.price_in,
            price_out: args.price_out,
            anthropic_max_tokens: args.anthropic_max_tokens,
            effort: args.effort,
            relay_visibility: None,
            env_between: None,
            terminal_scope: None,
            history_action: None,
            max_tokens: None,
            executor_rule6: None,
            fewshot_injection: None,
        };
        match execute_run(run_args, scratch, &RunControl::default()).await {
            Ok(cost) => {
                if let Some(remaining) = &mut remaining_cost {
                    *remaining = (*remaining - cost).max(0.0);
                }
            }
            Err(error) => {
                if let (Some(remaining), Some(failure)) = (
                    &mut remaining_cost,
                    error.downcast_ref::<RunExecutionFailure>(),
                ) {
                    *remaining = (*remaining - failure.cost_usd).max(0.0);
                }
                eprintln!(
                    "condition failed: bench={} protocol={} repeat_index={}: {error:#}",
                    point.benchmark.as_str(),
                    point.protocol.config_stem(),
                    point.repeat_index
                );
                failures.push(format!(
                    "{}/{}/{}",
                    point.benchmark.as_str(),
                    point.protocol.config_stem(),
                    point.repeat_index
                ));
            }
        }
    }
    anyhow::ensure!(
        failures.is_empty(),
        "{} reproduce conditions failed: {}",
        failures.len(),
        failures.join(", ")
    );
    Ok(())
}

async fn sweep(args: SweepArgs, scratch: bool) -> anyhow::Result<()> {
    anyhow::ensure!(args.repeats > 0, "--repeats must be positive");
    let labels = if args.conditions.is_empty() {
        default_sweep_labels(args.bench)
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    } else {
        args.conditions
    };
    let points = labels
        .iter()
        .map(|label| sweep_condition(args.bench, label))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let model = args.model.unwrap_or_else(|| DEFAULT_MODEL.to_owned());
    let parent_parameters = serde_json::json!({
        "benchmark": args.bench,
        "conditions": labels,
        "model": model,
        "repeats": args.repeats,
    });
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let has_head = std::process::Command::new("git")
        .args(["rev-parse", "--verify", "HEAD"])
        .current_dir(root)
        .output()
        .is_ok_and(|output| output.status.success());
    let parent_options = RunOptions::new("yu2026", "sweep")
        .repo_id("rep-yu2026")
        .domain("nlp")
        .repo_root(root)
        .parameters(&parent_parameters)?
        .sweep_parent()
        .scratch(scratch);
    let parent = Run::start(if has_head {
        parent_options
    } else {
        parent_options.origin(Origin::External)
    })?;
    println!("sweep parent: {}", parent.dir().display());
    let sweep_id = parent
        .sweep_id()
        .context("runvault did not assign a sweep_id")?
        .to_owned();
    let parent_run_uid = parent.run_uid().to_owned();
    let total = points.len() * args.repeats;
    let mut failures = Vec::new();
    for (point_index, point) in points.into_iter().enumerate() {
        for repeat_index in 0..args.repeats {
            let index = point_index * args.repeats + repeat_index;
            let factors = &point.condition.factors;
            let label = sweep_label(&point);
            let run_args = RunArgs {
                bench: args.bench,
                proto: point.condition.protocol,
                fewshot: false,
                model: Some(model.clone()),
                provider: Provider::Ollama,
                prompt_set: None,
                limit: None,
                offset: 0,
                tasks: None,
                repeat_index,
                max_cost_usd: None,
                webshop_url: "http://localhost:3000".to_owned(),
                ollama_url: "http://localhost:11434".to_owned(),
                price_in: None,
                price_out: None,
                anthropic_max_tokens: 16_000,
                effort: Effort::Low,
                relay_visibility: Some(factors.relay_visibility),
                env_between: Some(factors.env_between),
                terminal_scope: Some(factors.terminal_scope),
                history_action: Some(factors.history_action),
                max_tokens: Some(factors.max_tokens),
                executor_rule6: Some(factors.executor_rule6),
                fewshot_injection: Some(factors.fewshot_injection),
            };
            let control = RunControl {
                lineage: Some(Lineage {
                    sweep_id: Some(sweep_id.clone()),
                    parent_run_uid: Some(parent_run_uid.clone()),
                    ..Lineage::default()
                }),
                sweep_point: Some((index as u64, total as u64)),
                label: Some(label),
            };
            if let Err(error) = execute_run(run_args, scratch, &control).await {
                eprintln!(
                    "sweep point failed: condition={} repeat_index={repeat_index}: {error:#}",
                    point.label
                );
                failures.push(format!("{}:{repeat_index}", point.label));
            }
        }
    }
    if failures.is_empty() {
        parent.finish()?;
        Ok(())
    } else {
        parent.fail(
            "execution",
            format!(
                "{} sweep points failed: {}",
                failures.len(),
                failures.join(", ")
            ),
        )?;
        anyhow::bail!(
            "{} sweep points failed: {}",
            failures.len(),
            failures.join(", ")
        )
    }
}

fn sweep_label(point: &yu2026::config::SweepCondition) -> String {
    let factors = serde_json::to_value(&point.condition.factors).unwrap_or_default();
    let changes = point
        .changed_factors
        .iter()
        .map(|name| {
            let value = factors
                .get(*name)
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown");
            format!("{name}={value}")
        })
        .collect::<Vec<_>>()
        .join(", ");
    if changes.is_empty() {
        point.label.clone()
    } else {
        format!("{}: {changes}", point.label)
    }
}

fn default_results_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("results")
}

fn make_condition(args: &RunArgs) -> Condition {
    let mut value = Condition::official(args.bench, args.proto);
    if let Some(v) = args.relay_visibility {
        value.factors.relay_visibility = v;
    }
    if let Some(v) = args.env_between {
        value.factors.env_between = v;
    }
    if let Some(v) = args.terminal_scope {
        value.factors.terminal_scope = v;
    }
    if let Some(v) = args.history_action {
        value.factors.history_action = v;
    }
    if let Some(v) = args.max_tokens {
        value.factors.max_tokens = v;
    }
    if let Some(v) = args.executor_rule6 {
        value.factors.executor_rule6 = v;
    }
    if let Some(v) = args.fewshot_injection {
        value.factors.fewshot_injection = v;
    }
    value
}

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
struct RunExecutionFailure {
    message: String,
    cost_usd: f64,
}

async fn execute_run(args: RunArgs, scratch: bool, control: &RunControl) -> anyhow::Result<f64> {
    validate_paid_gate(
        args.provider,
        args.model.as_deref(),
        args.max_cost_usd,
        args.price_in,
        args.price_out,
    )?;
    let model = args
        .model
        .clone()
        .unwrap_or_else(|| DEFAULT_MODEL.to_owned());
    let prompt_set = args
        .prompt_set
        .or_else(|| PromptSet::infer(&model))
        .context("--prompt-set is required when the model has no official prompt mapping")?;
    let condition = make_condition(&args);
    let mut config = OfficialConfig::load(prompt_set, args.bench, args.proto, args.fewshot)?;
    if condition.factors.max_tokens == MaxTokensPolicy::Fixed512 {
        config.max_tokens = 512;
    }
    let all_tasks = load(args.bench)?;
    let positions = select_positions(
        all_tasks.len(),
        args.tasks.as_deref(),
        args.limit,
        args.offset,
    )?;
    let selected_partial = positions.len() != all_tasks.len();
    let goals_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/webshop/state/goals.json");
    let webshop_goals_sha256 = if args.bench == Benchmark::Webshop {
        if goals_path.is_file() {
            Some(sha256_file(&goals_path)?)
        } else {
            eprintln!(
                "warning: WebShop goals file is missing at {}; webshop_goals_sha256 will be null",
                goals_path.display()
            );
            None
        }
    } else {
        None
    };
    if args.bench == Benchmark::Webshop {
        let check = verify_fixed_tasks(&args.webshop_url).await?;
        eprintln!(
            "webshop task fixing verified: fixed_5_0==fixed_5_1 {}, fixed_5_0!=fixed_6_0 {}",
            check.same_goal_matches, check.next_goal_differs
        );
    }
    let (inner, digest, endpoint) = connect_client(&args, &model).await?;
    let provider_options = match args.provider {
        Provider::Ollama => serde_json::json!({
            "temperature": 0.0, "seed": 0, "num_ctx": 32768,
            "truncate": false, "shift": false, "keep_alive": "30m",
        }),
        Provider::Openai => serde_json::json!({"temperature": 0.0}),
        Provider::Anthropic => serde_json::json!({
            "anthropic_max_tokens": args.anthropic_max_tokens,
            "effort": format!("{:?}", args.effort).to_ascii_lowercase(),
            "temperature": null, "top_p": null, "top_k": null,
        }),
    };
    let mut client = CachedClient::new_with_provider_options(
        inner,
        args.provider,
        &model,
        digest.clone(),
        endpoint,
        provider_options,
    );
    let effort = format!("{:?}", args.effort).to_ascii_lowercase();
    let parameters = RunParameters {
        condition: &condition,
        prompt_set,
        fewshot: args.fewshot,
        model: &model,
        model_digest: digest.as_deref(),
        provider: args.provider.as_str(),
        repeat_index: args.repeat_index,
        partial: selected_partial,
        selected_positions: &positions,
        webshop_goals_sha256: webshop_goals_sha256.as_deref(),
        anthropic_max_tokens: args.anthropic_max_tokens,
        effort: &effort,
        price_in: args.price_in,
        price_out: args.price_out,
    };
    let mut recorder = Recorder::start_with_control(&parameters, scratch, control)?;
    println!("{}", recorder.dir().display());
    let mut runvault_progress = recorder.stage(positions.len());
    let task_progress = ProgressReporter::start(recorder.dir(), positions.len())?;
    let mut successes = 0usize;
    let mut rewards = 0.0;
    let mut completed = 0usize;
    let mut attempted = 0usize;
    let mut errors = 0usize;
    let mut consecutive_communication_errors = 0usize;
    let mut failure_reason: Option<String> = None;
    let data_root = std::env::var_os("YU2026_ALFWORLD_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/alfworld"));
    for &position in &positions {
        if args
            .max_cost_usd
            .is_some_and(|limit| client.cost_usd() >= limit)
        {
            eprintln!("cost limit reached; no new task was started");
            break;
        }
        let task = &all_tasks[position];
        let id = task_id(task);
        task_progress.begin_task(attempted, &id, client.cost_usd());
        attempted += 1;
        let mut environment = match make_env(task, &args, &data_root).await {
            Ok(env) => env,
            Err(error) => {
                errors += 1;
                recorder.record_error(&id, &error.to_string())?;
                consecutive_communication_errors =
                    communication_failure_streak(consecutive_communication_errors, true);
                task_progress.complete_task(attempted, client.cost_usd());
                runvault_progress.tick();
                if consecutive_communication_errors >= 3 {
                    let reason = format!(
                        "aborting after three consecutive environment/LLM communication errors; last task {id}: {error}"
                    );
                    eprintln!("{reason}");
                    failure_reason = Some(reason);
                    break;
                }
                continue;
            }
        };
        let shots = if args.fewshot {
            few_shots(&task.kind)?
        } else {
            String::new()
        };
        let cost_before_episode = client.cost_usd();
        match run_episode_with_progress(
            &condition,
            &config,
            &shots,
            args.repeat_index,
            &mut client,
            &mut environment,
            |episode_progress| {
                task_progress.update(
                    episode_progress.stage,
                    episode_progress.step,
                    episode_progress.n_env_steps,
                    episode_progress.n_llm_calls,
                    cost_before_episode + episode_progress.cost_usd,
                );
            },
        )
        .await
        {
            Ok(episode) if episode.error.is_none() => {
                completed += 1;
                successes += usize::from(episode.success);
                rewards += episode.reward;
                recorder.record_episode(&id, &episode)?;
                consecutive_communication_errors =
                    communication_failure_streak(consecutive_communication_errors, false);
            }
            Ok(episode) => {
                errors += 1;
                let communication_error = episode
                    .error
                    .as_deref()
                    .is_some_and(|error| error.starts_with("LLM transport failed:"));
                recorder.record_execution_error(&id, &episode)?;
                consecutive_communication_errors = communication_failure_streak(
                    consecutive_communication_errors,
                    communication_error,
                );
            }
            Err(error) => {
                errors += 1;
                recorder.record_error(&id, &error.to_string())?;
                consecutive_communication_errors = communication_failure_streak(
                    consecutive_communication_errors,
                    matches!(error, LlmError::Transport(_)),
                );
            }
        }
        environment.close().await;
        task_progress.complete_task(attempted, client.cost_usd());
        runvault_progress.tick();
        if consecutive_communication_errors >= 3 {
            let reason = format!(
                "aborting after three consecutive environment/LLM communication errors; last task {id}"
            );
            eprintln!("{reason}");
            failure_reason = Some(reason);
            break;
        }
    }
    runvault_progress.close();
    task_progress.stop().await;
    let success_rate = (completed > 0).then_some(successes as f64 / completed as f64);
    let mean_reward = (completed > 0).then_some(rewards / completed as f64);
    let partial = effective_partial(selected_partial, attempted, positions.len());
    let reference = reference_for(
        &model,
        prompt_set,
        args.bench,
        args.proto,
        args.fewshot,
        partial,
        args.provider == Provider::Anthropic,
    )?;
    let metrics = FinalMetrics {
        success_rate,
        mean_reward,
        n_errors: errors,
        n_ctx_overflow: client.n_ctx_overflow(),
        n_truncated: client.n_truncated(),
        n_completed: completed,
        n_attempted: attempted,
        tokens_in: client.tokens_in(),
        tokens_out: client.tokens_out(),
        n_cache_hits: client.cache_hits(),
        cost_usd: client.cost_usd(),
    };
    if completed == 0 && failure_reason.is_none() {
        let reason = "no tasks completed".to_owned();
        eprintln!("run failed: {reason}");
        failure_reason = Some(reason);
    }
    if let Some(reason) = failure_reason {
        let cost_usd = client.cost_usd();
        let directory = recorder.fail(metrics, "execution", &reason)?;
        return Err(RunExecutionFailure {
            message: format!(
                "run failed at {}: partial={partial}: {reason}",
                directory.display()
            ),
            cost_usd,
        }
        .into());
    }
    let directory = recorder.finish(metrics, reference)?;
    println!(
        "finished={} partial={partial} success_rate={} mean_reward={} errors={errors} cost_usd={:.6}",
        directory.display(),
        success_rate.map_or_else(|| "null".to_owned(), |value| format!("{value:.6}")),
        mean_reward.map_or_else(|| "null".to_owned(), |value| format!("{value:.6}")),
        client.cost_usd()
    );
    Ok(client.cost_usd())
}

fn task_id(task: &Task) -> String {
    match task.id {
        TaskId::Alfworld(i) => format!("alfworld-{i}"),
        TaskId::Webshop(i) => format!("webshop-{i}"),
    }
}

async fn make_env(task: &Task, args: &RunArgs, data: &Path) -> anyhow::Result<LiveEnv> {
    match task.id {
        TaskId::Alfworld(_) => Ok(LiveEnv::Alfworld(
            AlfworldBridge::start(task, data, Duration::from_secs(30)).await?,
        )),
        TaskId::Webshop(goal) => Ok(LiveEnv::Webshop(WebshopEnv::new(
            &args.webshop_url,
            goal,
            0,
        ))),
    }
}

enum LiveEnv {
    Alfworld(AlfworldBridge),
    Webshop(WebshopEnv),
}
impl LiveEnv {
    async fn close(self) {
        if let Self::Alfworld(env) = self {
            let _ = env.close().await;
        }
    }
}
impl Env for LiveEnv {
    async fn reset(&mut self) -> anyhow::Result<(String, String)> {
        match self {
            Self::Alfworld(e) => e.reset().await,
            Self::Webshop(e) => e.reset().await,
        }
    }
    async fn step(&mut self, action: &str) -> anyhow::Result<Observation> {
        match self {
            Self::Alfworld(e) => e.step(action).await,
            Self::Webshop(e) => e.step(action).await,
        }
    }
    fn feedback(&self) -> (f64, bool, String) {
        match self {
            Self::Alfworld(e) => e.feedback(),
            Self::Webshop(e) => e.feedback(),
        }
    }
}

enum AnyClient {
    Ollama(OllamaClient),
    Openai(OpenAiClient),
    Anthropic(AnthropicClient),
}
impl ChatClient for AnyClient {
    async fn chat(&mut self, request: ChatRequest) -> Result<Reply, LlmError> {
        match self {
            Self::Ollama(c) => ChatClient::chat(c, request).await,
            Self::Openai(c) => ChatClient::chat(c, request).await,
            Self::Anthropic(c) => ChatClient::chat(c, request).await,
        }
    }
}

async fn connect_client(
    args: &RunArgs,
    model: &str,
) -> anyhow::Result<(AnyClient, Option<String>, String)> {
    match args.provider {
        Provider::Ollama => {
            let client = OllamaClient::connect(&args.ollama_url, model).await?;
            let digest = Some(client.digest().to_owned());
            let endpoint = client.endpoint();
            Ok((AnyClient::Ollama(client), digest, endpoint))
        }
        Provider::Openai => {
            let client = OpenAiClient::from_env(
                model,
                args.price_in.context("--price-in is required")?,
                args.price_out.context("--price-out is required")?,
            )?;
            let endpoint = client.endpoint().to_owned();
            Ok((AnyClient::Openai(client), None, endpoint))
        }
        Provider::Anthropic => Ok((
            AnyClient::Anthropic(AnthropicClient::from_env(
                model,
                args.anthropic_max_tokens,
                args.effort,
            )?),
            None,
            "https://api.anthropic.com/v1/messages".to_owned(),
        )),
    }
}
