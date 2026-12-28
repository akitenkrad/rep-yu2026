use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::Context;
use clap::{Args, Parser, Subcommand};
use yu2026::config::{
    Benchmark, Condition, EnvBetween, ExecutorRule6, FewshotInjection, HistoryAction,
    MaxTokensPolicy, PromptSet, Protocol, RelayVisibility, TerminalScope,
};
use yu2026::env::alfworld::AlfworldBridge;
use yu2026::env::webshop::{WebshopEnv, sha256_file, verify_fixed_tasks};
use yu2026::env::{Env, Observation};
use yu2026::llm::anthropic::{AnthropicClient, Effort};
use yu2026::llm::cache::CachedClient;
use yu2026::llm::ollama::OllamaClient;
use yu2026::llm::openai::OpenAiClient;
use yu2026::llm::{ChatClient, ChatRequest, LlmError, Provider, Reply, validate_paid_gate};
use yu2026::progress::ProgressReporter;
use yu2026::prompts::{OfficialConfig, few_shots, verify_official_files};
use yu2026::record::{FinalMetrics, Recorder, RunParameters, reference_for};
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
}
#[derive(Args)]
struct ReproduceArgs {
    #[arg(long, default_value_t = 9)]
    table: usize,
    #[arg(long, value_delimiter = ',')]
    bench: Vec<Benchmark>,
    #[arg(long)]
    model: Option<String>,
}
#[derive(Args)]
struct ReportArgs {
    #[arg(long, default_value_t = 9)]
    table: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Doctor(args) => doctor(args).await,
        Command::Run(args) => run(args, cli.scratch).await,
        Command::Sweep(args) => anyhow::bail!(
            "sweep belongs to Phase 3; use run for one Phase 1 condition (bench={}, model={})",
            args.bench.as_str(),
            args.model.as_deref().unwrap_or(DEFAULT_MODEL)
        ),
        Command::Reproduce(args) => anyhow::bail!(
            "table {} reproduction belongs to Phase 2 or later ({} benchmarks, model={})",
            args.table,
            args.bench.len(),
            args.model.as_deref().unwrap_or(DEFAULT_MODEL)
        ),
        Command::Report(args) => anyhow::bail!(
            "table {} reporting requires completed Phase 2 runs",
            args.table
        ),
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

async fn run(args: RunArgs, scratch: bool) -> anyhow::Result<()> {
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
    let mut recorder = Recorder::start(&parameters, scratch)?;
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
        let directory = recorder.fail(metrics, "execution", &reason)?;
        anyhow::bail!(
            "run failed at {}: partial={partial}: {reason}",
            directory.display()
        );
    }
    let directory = recorder.finish(metrics, reference)?;
    println!(
        "finished={} partial={partial} success_rate={} mean_reward={} errors={errors} cost_usd={:.6}",
        directory.display(),
        success_rate.map_or_else(|| "null".to_owned(), |value| format!("{value:.6}")),
        mean_reward.map_or_else(|| "null".to_owned(), |value| format!("{value:.6}")),
        client.cost_usd()
    );
    Ok(())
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
